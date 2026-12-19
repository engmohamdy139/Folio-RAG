"""Ingest: parsers turn a file into Items (headings and page-tagged paragraphs); chunking builds the section tree.

A parser is any object with ``name``, ``available()``, ``install_hint`` and ``parse(path) -> Parsed``.
Add a parser by writing one and listing it in PARSERS.
"""
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document

from ..chunking import Item, assemble
from . import default, docling


@dataclass
class Parsed:
    """Parser output: ordered Items plus the 1-based PDF pages that were read by OCR."""
    items: list[Item]
    ocr_pages: list[int] = field(default_factory=list)


class Parser(Protocol):
    name: str
    install_hint: str

    def available(self) -> bool: ...
    def parse(self, path: Path) -> Parsed: ...


class DefaultParser:
    name, install_hint = 'default', ''

    def available(self):
        return True

    def parse(self, path):
        if path.suffix.lower() == '.pdf':
            return Parsed(*default.pdf_items(path))
        if path.suffix.lower() in {'.md', '.markdown'}:
            return Parsed(list(default.markdown(path.read_text(encoding='utf-8-sig'))))
        raise ValueError('Use a searchable or scanned PDF, or a UTF-8 Markdown file.')


class DoclingParser:
    name, install_hint = 'docling', docling.INSTALL

    def available(self):
        return docling.available()

    def parse(self, path):
        if path.suffix.lower() != '.pdf':
            raise ValueError('The Docling parser handles PDF files; use the default parser for Markdown.')
        return Parsed(docling.items(path))


PARSERS: dict[str, Parser] = {p.name: p for p in (DefaultParser(), DoclingParser())}


def load(path, parser='default') -> list[Document]:
    """Parse a file with the named parser and return its section Documents."""
    path = Path(path)
    if parser not in PARSERS:
        raise ValueError(f'Parser must be one of: {", ".join(PARSERS)}.')
    chosen = PARSERS[parser]
    if not chosen.available():
        raise ValueError(f'The {parser} parser is not installed. Install it with: {chosen.install_hint}')
    fingerprint = sha256(path.read_bytes()).hexdigest()
    parsed = chosen.parse(path)
    docs = assemble(parsed.items, path.name, fingerprint)
    if not docs:
        raise ValueError('The document is empty.')
    scanned = set(parsed.ocr_pages)
    for d in docs:
        pages = sorted(scanned & set(d.metadata['pages']))
        if pages:
            d.metadata['ocr_pages'] = pages  # pages of this section read by OCR, not from a text layer
    return docs
