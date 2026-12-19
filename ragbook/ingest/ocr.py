"""Optional local OCR (Tesseract, CPU) for PDF pages that have no text layer."""
import os
from pathlib import Path
import re
import shutil
import statistics

import pymupdf

DPI = 300
MIN_CHARS = 20  # letters/digits on a page below this = no usable text layer
INSTALL = 'sudo apt install -y tesseract-ocr tesseract-ocr-eng'
KEYWORDS = {'abstract', 'introduction', 'conclusion', 'conclusions', 'references', 'acknowledgments',
            'acknowledgements', 'keywords', 'related work', 'discussion', 'results', 'appendix',
            'bibliography', 'preface', 'summary', 'methodology', 'methods'}
NUM = re.compile(r'^(?:\d+(?:\.\d+)*[.)]?|[IVX]+\.)\s+\S')


def language():
    return os.environ.get('RAG_OCR_LANG', 'eng') or 'eng'


def status(lang=None):
    """Return (ok, message). OCR needs Tesseract language data; the `tesseract` program is installed with it."""
    lang = lang or language()
    if not re.fullmatch(r'[A-Za-z0-9_]+(\+[A-Za-z0-9_]+)*', lang):
        return False, f'Invalid RAG_OCR_LANG "{lang}". Use names like eng or eng+ara.'
    try:
        data = Path(pymupdf.get_tessdata())
    except Exception:
        return False, f'Tesseract is not installed. Install it with: {INSTALL}'
    missing = [x for x in lang.split('+') if not (data/f'{x}.traineddata').is_file()]
    if missing:
        pkg = ' '.join(f'tesseract-ocr-{m}' for m in missing)
        return False, (f'Tesseract language data missing for: {", ".join(missing)} (looked in {data}). '
                       f'Install it with: sudo apt install -y {pkg}')
    exe = shutil.which('tesseract')
    return True, f'Tesseract language data "{lang}" found in {data}' + (f'; {exe}' if exe else '')


def has_text_layer(page):
    text = page.get_text('text')
    return sum(c.isalnum() for c in text) >= MIN_CHARS


def textpage(page, lang=None):
    # Keep the TextPage's page alive for the caller: PyMuPDF holds only a weak reference.
    return page.get_textpage_ocr(language=lang or language(), dpi=DPI, full=True)


def _letters(text):
    s = ''.join(text.split())
    return sum(c.isalpha() for c in s) / len(s) if s else 0


def _merge_fragments(data):
    """Tesseract returns a numbered heading as two pieces ("3.2." and its title) and a body
    line as several word groups. Join pieces that sit on the same baseline in one block."""
    for block in data['blocks']:
        lines = sorted(block.get('lines', []), key=lambda l: (l['bbox'][1], l['bbox'][0]))
        out = []
        for line in lines:
            prev = out[-1] if out else None
            h = line['bbox'][3] - line['bbox'][1]
            if prev and abs(line['bbox'][1] - prev['bbox'][1]) <= .35 * max(h, 1) and line['bbox'][0] >= prev['bbox'][0]:
                if prev['spans'] and not prev['spans'][-1]['text'].endswith(' '):
                    prev['spans'][-1]['text'] += ' '
                prev['spans'].extend(line['spans'])
                prev['bbox'] = (prev['bbox'][0], min(prev['bbox'][1], line['bbox'][1]),
                                max(prev['bbox'][2], line['bbox'][2]), max(prev['bbox'][3], line['bbox'][3]))
            else:
                out.append(line)
        block['lines'] = out
    # A wrapped title is several big lines at the top of the page: make it one block, one size.
    big = [(b, l) for b in data['blocks'] for l in b.get('lines', [])
           if l['spans'] and l['bbox'][1] < .3 * 842 and _letters(''.join(s['text'] for s in l['spans'])) >= .7]
    if big:
        sizes = sorted(s['size'] for _, l in big for s in l['spans'][:1])
        median = sizes[len(sizes)//2]
        title = [(b, l) for b, l in big if l['spans'][0]['size'] >= 1.3 * median]
        keep = title[:1]
        for (b, l) in title[1:]:
            step = l['bbox'][1] - keep[-1][1]['bbox'][1]
            first = (keep[1][1]['bbox'][1] - keep[0][1]['bbox'][1]) if len(keep) > 1 else step
            if step > 1.3 * first:
                break
            keep.append((b, l))
        title = keep
        if len(title) > 1:
            first = title[0][0]
            size = max(l['spans'][0]['size'] for _, l in title)
            for b, l in title[1:]:
                if b is not first:
                    b['lines'].remove(l)
                    first['lines'].append(l)
            for _, l in title:
                for s in l['spans']:
                    s['size'] = size
            first['lines'].sort(key=lambda l: l['bbox'][1])


def refine(page, data):
    """OCR has no font weight and noisy type sizes. Replace them with layout cues so the
    unchanged heading rules in chunking.py see the same kind of signals as in a text PDF."""
    height = page.rect.height
    _merge_fragments(data)
    lines = []
    for block in data['blocks']:
        for line in block.get('lines', []):
            spans = [s for s in line['spans'] if s['text'].strip()]
            if spans:
                lines.append((line, spans, ''.join(s['text'] for s in line['spans']).strip()))
    if not lines:
        return
    lines.sort(key=lambda x: x[0]['bbox'][1])
    sizes = [s['size'] for _, spans, t in lines if _letters(t) >= .7 for s in spans[:1]]
    body = statistics.median(sizes) if sizes else 10
    for line, spans, text in lines:
        m = re.match(r'^(\S{1,2})\s+(\d+(?:\.\d+)*[.)]?\s+\S)', text)
        if m and not m[1][0].isdigit():
            first = spans[0]['text']
            if first.strip() == m[1]:
                line['spans'].remove(spans[0])  # a speck from the page edge in front of a section number
            elif first.lstrip().startswith(m[1]):
                spans[0]['text'] = first.lstrip()[len(m[1]):].lstrip()
    lines = [(l, [s for s in l['spans'] if s['text'].strip()], ''.join(s['text'] for s in l['spans']).strip())
             for l, _, _ in lines]
    for block in data['blocks']:  # chart axes, equation fragments and similar debris are not text
        block['lines'] = [l for l in block.get('lines', []) if _letters(''.join(s['text'] for s in l['spans'])) >= .25]
    lines = [(l, [s for s in l['spans'] if s['text'].strip()], ''.join(s['text'] for s in l['spans']).strip())
             for l, _, _ in lines if _letters(''.join(s['text'] for s in l['spans'])) >= .25]
    for i, (line, spans, text) in enumerate(lines):
        words = text.split()
        clean = re.sub(r'[\s\d:]+$', '', text.casefold())
        word_like = _letters(text) >= .7 and 1 <= len(words) <= 12 and not text.endswith((',', ';', '.')) or NUM.match(text) and not text.endswith(('.', ',', ';'))
        heading = bool(word_like and _letters(text) >= .6 and (
            clean in KEYWORDS
            or (NUM.match(text) and text.split(None, 1)[1][0].isupper() and len(words) <= 10)
            ))
        title = spans[0]['size'] >= 1.3 * body and line['bbox'][1] < .3 * height and _letters(text) >= .7
        for s in spans:
            if heading:
                s['flags'] |= 16
            else:
                s['flags'] &= ~16
            if not title:
                s['size'] = body  # jittery OCR heights, equations and figure debris must not look like big type
