"""Structure-aware chunking: Items (heading or paragraph, with page) become a section tree of Documents.

One stored chunk per heading. Page-tagged paragraphs are evidence, not chunks."""
import re
import unicodedata
from dataclasses import dataclass, field
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document

SCHEMA = 'section-v2'
CHAPTER = re.compile(r'^(?:chapter|part|book|unit)\s+([ivxlcdm]+|\d+)\b(?:\s*[:.\-–]\s*|\s*)', re.I)
NUMBER = re.compile(r'^(\d+(?:\.\d+)*)(?:[.)])?\s+(?=\D)')
ATX = re.compile(r'^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$')
WS = re.compile(r'\s+')


def clean(text: str) -> str:
    return WS.sub(' ', unicodedata.normalize('NFKC', text).replace('\u00ad', '')).strip()


def join(lines):
    out = ''
    for line in lines:
        line = clean(line)
        if not line:
            continue
        out = out[:-1] + line if re.search(r'\w-$', out) and line[0].islower() else (out + ' ' + line).strip()
    return out


@dataclass(frozen=True)
class Item:
    text: str
    page: int | None
    level: int | None = None


@dataclass
class Section:
    id: str
    parent: str | None
    level: int
    path: list[str]
    header_page: int | None
    parts: list[dict] = field(default_factory=list)


def assemble(items, source, fingerprint):
    stack: list[Section] = []
    sections: list[Section] = []
    for item in items:
        if not item.text:
            continue
        if item.level is not None or not stack:
            level = item.level if item.level is not None else 0
            while stack and stack[-1].level >= level:
                stack.pop()
            title = item.text if item.level is not None else 'Preamble'
            parent = stack[-1] if stack else None
            # Preamble body is independent of real chapter hierarchy.
            if parent and parent.level == 0:
                parent = None
                stack.clear()
            path = (parent.path if parent else []) + [title]
            section = Section(str(uuid5(NAMESPACE_URL, f'{SCHEMA}/{fingerprint}/{len(sections)}')),
                              parent.id if parent else None, level, path,
                              item.page if item.level is not None else None)
            stack.append(section)
            sections.append(section)
        if item.level is None:
            stack[-1].parts.append({'page': item.page, 'text': item.text})
    return [Document(id=s.id, page_content='\n\n'.join([s.path[-1], *[p['text'] for p in s.parts]]),
                     metadata={'source': source, 'fingerprint': fingerprint, 'parent_id': s.parent,
                               'breadcrumb': s.path, 'level': s.level, 'heading_page': s.header_page,
                               'pages': sorted({p for p in [s.header_page, *[part['page'] for part in s.parts]]
                                                if p is not None}), 'paragraphs': s.parts}) for s in sections]
