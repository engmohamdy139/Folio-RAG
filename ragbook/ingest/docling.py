"""Optional parser: Docling layout analysis + HybridChunker. Imported only when selected.

Docling is not in requirements.txt. Install it with: pip install -r requirements-docling.txt
"""
import importlib.util

from ..chunking import Item

INSTALL = 'pip install -r requirements-docling.txt'


def available():
    return importlib.util.find_spec('docling') is not None


def items(path):
    if not available():
        raise ValueError(f'Docling is not installed. Install it with: {INSTALL}')
    from docling.document_converter import DocumentConverter
    from docling.chunking import HybridChunker
    document = DocumentConverter().convert(str(path)).document
    out, current = [], []
    for chunk in HybridChunker().chunk(dl_doc=document):
        headings = list(getattr(chunk.meta, 'headings', None) or [])
        page = next((p.page_no for it in chunk.meta.doc_items for p in it.prov), None)
        # Emit headings that differ from the previous chunk's path, then the chunk text as body.
        common = 0
        while common < min(len(current), len(headings)) and current[common] == headings[common]:
            common += 1
        for depth, title in enumerate(headings[common:], common + 1):
            out.append(Item(title, page, depth))
        current = headings
        if chunk.text.strip():
            out.append(Item(chunk.text.strip(), page))
    return out
