from pathlib import Path

import pymupdf
import pytest

from ragbook.ingest import load


def test_markdown_hierarchy_and_body(tmp_path):
    p = tmp_path/'book.md'
    p.write_text('Opening body.\n\n# Chapter One\n\nIntroduction here.\n\n## Section A\n\nSection text.\n\n### Detail\n\nDetails here.\n\n```md\n# Not a new section\n```\n\n# Chapter Two\n\nNext chapter.')
    preamble, chapter, section, detail, next_chapter = load(p)
    assert preamble.metadata['breadcrumb'] == ['Preamble']
    assert section.metadata['parent_id'] == chapter.id
    assert detail.metadata['parent_id'] == section.id
    assert detail.metadata['breadcrumb'] == ['Chapter One', 'Section A', 'Detail']
    assert 'Not a new section' in detail.page_content
    assert 'Details here' not in section.page_content
    assert chapter.metadata['parent_id'] is next_chapter.metadata['parent_id'] is None
    assert detail.metadata['pages'] == []
    assert [d.id for d in load(p)] == [d.id for d in load(p)]


def test_setext(tmp_path):
    p = tmp_path/'x.md'
    p.write_text('One\n===\n\nBody of chapter.\n\nTwo\n---\n\nBody of section.')
    assert load(p)[1].metadata['breadcrumb'] == ['One', 'Two']


def test_font_weight_size_and_numbered_pdf(tmp_path):
    path = tmp_path/'x.pdf'
    with pymupdf.open() as doc:
        p = doc.new_page()
        p.insert_text((72, 140), 'Chapter I. Rules', fontname='hebo', fontsize=24)
        p.insert_text((72, 177), 'The first chapter starts with this paragraph of sample text.', fontsize=10)
        p.insert_text((72, 230), '1. The category', fontname='hebo', fontsize=17)
        p.insert_text((72, 255), 'This description stays in the category as its own body.', fontsize=10)
        p.insert_text((72, 290), '1.1. The nested rule', fontname='hebo', fontsize=14)
        p.insert_text((72, 320), 'This passage belongs to the smaller nested section.', fontsize=10)
        p = doc.new_page()
        p.insert_text((72, 150), 'This paragraph continues the section on the second physical PDF page.', fontsize=10)
        doc.save(path)
    chapter, category, rule = load(path)
    assert rule.metadata['breadcrumb'] == ['Chapter I. Rules', '1. The category', '1.1. The nested rule']
    assert rule.metadata['parent_id'] == category.id
    assert category.metadata['parent_id'] == chapter.id
    assert rule.metadata['pages'] == [1, 2]
    assert category.metadata['pages'] == [1]
    assert 'second physical' in rule.page_content


def test_image_only_pdf_fails_clearly(tmp_path):
    path = tmp_path/'empty.pdf'
    with pymupdf.open() as d:
        d.new_page()
        d.save(path)
    with pytest.raises(ValueError, match='OCR'):
        load(path)


def test_real_pdf_hierarchy_matches_paper():
    paper = Path(__file__).parents[2]/'fixture/cmis-2023-paper15.pdf'
    docs = load(paper)
    assert len(docs) == 14
    quantum = next(d for d in docs if d.metadata['breadcrumb'][-1].startswith('3.2.1.'))
    parent = next(d for d in docs if d.id == quantum.metadata['parent_id'])
    assert parent.metadata['breadcrumb'][-1].startswith('3.2.')
    assert [x.split(' ')[0] for x in quantum.metadata['breadcrumb']] == ['3.', '3.2.', '3.2.1.']
    assert quantum.metadata['pages'] == [4, 5]
    assert any(p['page'] == 4 and 'Nine qubits total' in p['text'] for p in quantum.metadata['paragraphs'])
    exp = next(d for d in docs if d.metadata['breadcrumb'][-1].startswith('4.'))
    assert exp.metadata['pages'] == [6, 7, 8, 9]
    assert '200 training samples' in exp.page_content
    assert '98.65%' in exp.page_content
    assert not any(d.metadata['breadcrumb'][-1].startswith('Table ') for d in docs)
