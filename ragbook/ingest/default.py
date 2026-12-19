"""Default parser: PDF headings from type size/weight, numbering and bookmarks; Markdown headings. OCR for scanned PDF pages."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import re
import sys

import pymupdf

from ..chunking import ATX, CHAPTER, NUMBER, Item, clean, join
from . import ocr


def markdown(text):
    body = []
    fence = None
    rows = text.splitlines()
    i = 0
    while i < len(rows):
        line = rows[i]
        i += 1
        marker = re.match(r'^\s{0,3}(`{3,}|~{3,})', line)
        if marker:
            value = marker[1]
            if fence is None:
                fence = value
            elif value.startswith(fence):
                fence = None
            body.append(line)
            continue
        if fence:
            body.append(line)
            continue
        hit = ATX.match(line)
        setext = re.fullmatch(r'\s{0,3}(=+|-+)\s*', rows[i]) if i < len(rows) and line.strip() else None
        if hit or setext:
            if body:
                yield Item(clean(' '.join(body)), None)
                body.clear()
            if hit:
                yield Item(clean(hit[2]), None, len(hit[1]))
            else:
                yield Item(clean(line), None, 1 if setext[1][0] == '=' else 2)
                i += 1
        elif line.strip():
            body.append(line)
        elif body:
            yield Item(clean(' '.join(body)), None)
            body.clear()
    if body:
        yield Item(clean(' '.join(body)), None)


@dataclass(frozen=True)
class Row:
    block: int
    page: int
    y: float
    size: float
    bold: float
    text: str
    prefix: str
    tail: str


def _line(spans):
    text = ''
    last = None
    for span in spans:
        value = span['text']
        if (last is not None and span['bbox'][0] - last > span['size'] * .14
                and text and value and not (text[-1].isspace() or value[0].isspace())):
            text += ' '
        text += value
        last = span['bbox'][2]
    return clean(text)


def _key(s):
    return ''.join(c for c in s.casefold() if c.isalnum())


def _ranges(pages):
    out, start = [], None
    for i, n in enumerate(pages):
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f'{start}-{prev}' if prev != start else str(start))
            start = prev = n
    if start is not None:
        out.append(f'{start}-{prev}' if prev != start else str(start))
    return ', '.join(out)


def pdf_items(path, password=None):
    """Return (items, ocr_pages) for a PDF. Pages without a text layer are OCR'd when Tesseract is available."""
    weights = Counter()
    rows = []
    margin = defaultdict(set)
    bookmarks = defaultdict(list)
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass and (not password or not pdf.authenticate(password)):
            raise ValueError('PDF is password protected; unlock it locally before indexing.')
        for level, title, page in pdf.get_toc():
            if page >= 1:
                bookmarks[page].append((level, clean(title)))
        ocr_ok, ocr_note = ocr.status()
        scanned, skipped = [], []
        for page in pdf:
            p = page.number + 1
            flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
            if ocr.has_text_layer(page):
                data = page.get_text('dict', sort=True, flags=flags)
            elif ocr_ok:
                # No usable text layer: OCR this page only. Rows keep the physical page number p.
                tp = ocr.textpage(page)
                data = page.get_text('dict', sort=True, flags=flags, textpage=tp)
                ocr.refine(page, data)
                scanned.append(p)
            else:
                skipped.append(p)
                continue
            for block_id, block in enumerate(data['blocks']):
                for line in block.get('lines', []):
                    spans = [s for s in line['spans'] if s['text']]
                    total = sum(len(s['text'].strip()) for s in spans)
                    if not total:
                        continue
                    y = line['bbox'][1] / page.rect.height
                    text = _line(spans)
                    if y < .14 or y > .86:
                        margin[_key(text)].add(p)
                    is_bold = lambda s: bool(s['flags'] & 16) or 'bold' in s['font'].lower()
                    end = 0
                    for s in spans:
                        if s['text'].strip() and not is_bold(s):
                            break
                        end += 1
                    size = round(max(s['size'] for s in spans if s['text'].strip()), 1)
                    bold = sum(len(s['text'].strip()) for s in spans if is_bold(s)) / total
                    rows.append(Row(block_id, p, y, size, bold, text, _line(spans[:end]), _line(spans[end:])))
                    for s in spans:
                        weights[round(s['size'], 1)] += len(s['text'].strip())
    if skipped:
        print(f'Notice: skipped {len(skipped)} page(s) with no text layer (PDF pages {_ranges(skipped)}). {ocr_note}',
              file=sys.stderr)
    if scanned:
        print(f'Notice: OCR used on {len(scanned)} page(s) with no text layer (PDF pages {_ranges(scanned)}). '
              'OCR text can contain recognition errors.', file=sys.stderr)
    if sum(weights.values()) < 40:
        raise ValueError('No usable text layer' + (f'. {ocr_note}' if not ocr_ok else ' and OCR found no text.')
                         + (' Run OCR locally and index the searchable PDF.' if not ocr_ok else ''))
    base = weights.most_common(1)[0][0]

    def running(row):
        edge = row.y < .14 or row.y > .86
        return edge and (len(margin[_key(row.text)]) >= 2 or row.text.isdecimal()
                         or (row.y < .14 and row.size <= base + .3 and row.bold < .3
                             and len(row.text) >= 5 and row.text.isupper()))

    rows = [r for r in rows if not running(r)]
    merged = []
    for row in rows:
        if (merged and (row.page, row.block) == (merged[-1].page, merged[-1].block)
                and abs(row.y - merged[-1].y) < .0018 and merged[-1].text.isdecimal()
                and row.size == merged[-1].size):
            a = merged.pop()
            row = Row(row.block, row.page, a.y, row.size, min(a.bold, row.bold),
                      a.text + ' ' + row.text, '', '')
        merged.append(row)
    rows = merged
    start_chapter = next((j for j, row in enumerate(rows) if CHAPTER.match(row.text) and row.size >= 1.13*base), None)
    toc_start = next((j for j, row in enumerate(rows) if row.text.casefold() in {'contents', 'table of contents'}), None)
    if toc_start is not None and start_chapter is not None and toc_start < start_chapter:
        # Unambiguous front-matter ToC is not answer evidence. Keep it out of the index.
        rows = rows[start_chapter:]
    numbered = sum(bool(NUMBER.match(r.text) and r.size >= 1.13*base) for r in rows) >= 3
    font_sizes = sorted({r.size for r in rows if r.size >= 1.13*base and len(r.text) <= 135}, reverse=True)
    out = []
    paragraph: list[Row] = []
    chapter_seen = False
    active_sizes: list[tuple[int, float]] = []

    def flush():
        if paragraph:
            out.append(Item(join([r.text for r in paragraph]), paragraph[0].page))
            paragraph.clear()

    def heading(text, p, level, size):
        flush()
        while active_sizes and active_sizes[-1][0] >= level:
            active_sizes.pop()
        active_sizes.append((level, size))
        out.append(Item(text, p, level))

    i = 0
    while i < len(rows):
        r = rows[i]
        i += 1
        hit = CHAPTER.match(r.text)
        num = NUMBER.match(r.text)
        continuation = []
        if hit and len(r.text) <= 135 and (r.size >= 1.13*base or r.bold >= .7 or r.text.isupper()):
            chapter_seen = True
            if not r.text[hit.end():].strip() and i < len(rows):
                while i < len(rows) and len(continuation) < 3:
                    n = rows[i]
                    if n.page != r.page or n.y - (continuation[-1].y if continuation else r.y) > .078 or n.size < 1.13*base or NUMBER.match(n.text):
                        break
                    continuation.append(n)
                    i += 1
            title = join([r.text, *[n.text for n in continuation]])
            if continuation:
                for level, name in bookmarks[r.page]:
                    if level == 1 and _key(title).endswith(_key(name)):
                        title = 'Chapter ' + name if r.text.lower().startswith('chapter ') else title
                        break
            heading(title, r.page, 1, r.size)
        elif num and len(r.text) <= 170 and (r.bold >= .7 or r.size >= 1.13*base
                                          or ('.' in num[1] and r.block != (paragraph[-1].block if paragraph else -1))):
            while i < len(rows) and len(continuation) < 3:
                n = rows[i]
                if (n.page != r.page or n.block != r.block or n.bold < .7 or NUMBER.match(n.text)
                        or n.size != r.size):
                    break
                continuation.append(n)
                i += 1
            title = join([r.text, *[n.text for n in continuation]])
            level = len(num[1].split('.')) + int(chapter_seen)
            for l, name in bookmarks[r.page]:
                if _key(name) == _key(title):
                    title, level = name, l
                    break
            heading(title, r.page, level, r.size)
        elif r.prefix and r.tail and 2 <= len(r.prefix) <= 60 and r.prefix.endswith(('.', ':')) and r.size <= base * 1.12 and (not paragraph or paragraph[-1].block != r.block):
            heading(r.prefix, r.page, 2 if chapter_seen else 1, r.size)
            paragraph.append(Row(r.block, r.page, r.y, r.size, 0, r.tail, '', ''))
        elif (len(r.text) <= 125 and len(r.text.split()) <= 18 and
              (r.size >= 1.13*base or (r.bold >= .85 and len(r.text) >= 4 and (not numbered or r.page == 1)))
              and not re.search(r'\.{3,}', r.text)):
            if r.size >= 1.13*base:
                # Cluster close type sizes to prevent measurement noise from adding a level.
                groups = []
                for size in font_sizes:
                    if not groups or groups[-1] - size > .75:
                        groups.append(size)
                rank = next((j for j, size in enumerate(groups) if abs(size-r.size) <= .75), 0)
                level = min(rank + 1, 4)
                if chapter_seen:
                    stronger = [depth for depth, size in active_sizes if depth >= 2 and size > r.size + .75]
                    level = min(6, stronger[-1] + 1) if stronger else 2
            else:
                level = 2 if chapter_seen else min(4, len(font_sizes) + 1)
            title = r.text
            if r.page == 1 and not out and r.size >= 1.3*base:
                # A wrapped document title is one heading, not sibling sections.
                wrapped = [r.text]
                while i < len(rows):
                    nxt = rows[i]
                    if nxt.page != r.page or nxt.block != r.block or nxt.size != r.size or NUMBER.match(nxt.text):
                        break
                    wrapped.append(nxt.text)
                    i += 1
                title = join(wrapped)
            for l, name in bookmarks[r.page]:
                if _key(name) == _key(title):
                    title, level = name, l
                    break
            heading(title, r.page, level, r.size)
        else:
            if paragraph and (paragraph[-1].page, paragraph[-1].block) != (r.page, r.block):
                flush()
            paragraph.append(r)
    flush()
    return out, scanned
