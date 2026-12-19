from pathlib import Path

import pymupdf
import pytest

from ragbook.ingest import ocr
from ragbook.ingest import load

PAPER = Path(__file__).parents[2]/'fixture/cmis-2023-paper15.pdf'
needs_ocr = pytest.mark.skipif(not ocr.status()[0], reason='Tesseract not installed')


def make(path, scanned, text_pages=()):
    """Copy paper pages: pages in `scanned` become image-only, pages in `text_pages` keep their text layer."""
    with pymupdf.open(PAPER) as src, pymupdf.open() as out:
        for n in sorted([*scanned, *text_pages]):
            page = src[n-1]
            if n in scanned:
                img = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY).tobytes('jpeg', jpg_quality=70)
                new = out.new_page(width=page.rect.width, height=page.rect.height)
                new.insert_image(new.rect, stream=img)
            else:
                out.insert_pdf(src, from_page=n-1, to_page=n-1)
        out.save(path)


def test_text_layer_detection(tmp_path):
    make(tmp_path/'m.pdf', {2}, {3})
    with pymupdf.open(tmp_path/'m.pdf') as d:
        assert not ocr.has_text_layer(d[0])
        assert ocr.has_text_layer(d[1])


@needs_ocr
def test_scanned_pages_keep_pages_and_sections(tmp_path, monkeypatch):
    # Output file pages: 1=text, 2-4=scanned (paper 4-6), 5=text. Only file pages 2-4 may be OCR'd.
    make(tmp_path/'m.pdf', {4, 5, 6}, {3, 7})
    calls = []
    real = ocr.textpage
    monkeypatch.setattr(ocr, 'textpage', lambda page, lang=None: calls.append(page.number + 1) or real(page, lang))
    docs = load(tmp_path/'m.pdf')
    assert calls == [2, 3, 4]
    quantum = next(d for d in docs if d.metadata['breadcrumb'][-1].startswith('3.2.1'))
    # Paper page 4 is file page 2 and paper page 5 is file page 3: citations use the physical page in this PDF.
    assert quantum.metadata['pages'] == [2, 3]
    assert quantum.metadata['ocr_pages'] == [2, 3]
    assert [b.split('.')[0] for b in quantum.metadata['breadcrumb']] == ['3', '3', '3']
    assert any('Pauli' in p['text'] and p['page'] == 3 for p in quantum.metadata['paragraphs'])
    assert all('ocr_pages' not in d.metadata or not set(d.metadata['ocr_pages']) & {1, 5} for d in docs)


def test_missing_tesseract_keeps_text_pages(tmp_path, monkeypatch, capsys):
    make(tmp_path/'m.pdf', {4}, {5, 6})
    monkeypatch.setattr(ocr, 'status', lambda lang=None: (False, f'Tesseract is not installed. Install it with: {ocr.INSTALL}'))
    monkeypatch.setattr(ocr, 'textpage', lambda *a, **k: pytest.fail('OCR must not run when unavailable'))
    docs = load(tmp_path/'m.pdf')
    assert docs and all(set(d.metadata['pages']) <= {2, 3} for d in docs)
    err = capsys.readouterr().err
    assert 'skipped 1 page(s)' in err and 'sudo apt install -y tesseract-ocr' in err


def test_missing_tesseract_all_scanned_says_what_to_install(tmp_path, monkeypatch):
    make(tmp_path/'s.pdf', {4, 5})
    monkeypatch.setattr(ocr, 'status', lambda lang=None: (False, f'Tesseract is not installed. Install it with: {ocr.INSTALL}'))
    with pytest.raises(ValueError, match='sudo apt install -y tesseract-ocr'):
        load(tmp_path/'s.pdf')


def test_bad_language_is_reported(monkeypatch):
    monkeypatch.setenv('RAG_OCR_LANG', 'xx_nope')
    ok, note = ocr.status()
    assert not ok and 'tesseract-ocr-xx_nope' in note
