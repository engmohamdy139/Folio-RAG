import json
import sys

import pytest

from ragbook import cli
from ragbook.ingest import ocr


def run(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, 'argv', ['ragbook', *argv])
    code = cli.main()
    return code, capsys.readouterr()


def test_sections_command_prints_tree(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, 'sections', 'fixture/cmis-2023-paper15.pdf')
    assert code == 0 and len(json.loads(out.out)) == 14


def test_sections_docling_missing_prints_install(monkeypatch, capsys):
    from ragbook.ingest import docling
    monkeypatch.setattr(docling, 'available', lambda: False)
    code, out = run(monkeypatch, capsys, 'sections', 'fixture/cmis-2023-paper15.pdf', '--parser', 'docling')
    assert code == 1 and 'requirements-docling.txt' in out.err


def test_check_reports_ocr_line_when_missing(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(ocr, 'status', lambda lang=None: (False, 'Tesseract is not installed. Install it with: ' + ocr.INSTALL))
    code, out = run(monkeypatch, capsys, 'check', '--db', str(tmp_path/'none'))
    assert 'WARN OCR (optional)' in out.out and 'sudo apt install -y tesseract-ocr' in out.out


def test_check_reports_ocr_line_when_present(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(ocr, 'status', lambda lang=None: (True, 'ok'))
    _, out = run(monkeypatch, capsys, 'check', '--db', str(tmp_path/'none'))
    assert 'PASS OCR (optional)' in out.out
