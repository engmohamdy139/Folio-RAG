from langchain_core.documents import Document

from ragbook.retrieval.search import SparseRetriever
from ragbook.store import COLLECTION, open_qdrant, populate
import pytest


class Embed:
    dimension = 384
    def embed_documents(self, texts):
        return [[1.0] + [0.0] * 383 for _ in texts]
    def embed_section(self, doc):
        return [1.0] + [0.0] * 383


def doc(i, text):
    return Document(id=f'00000000-0000-0000-0000-00000000000{i}', page_content=text,
                    metadata={'source': 's', 'fingerprint': 'f', 'parent_id': None, 'breadcrumb': [f'H{i}'], 'level': 1,
                              'heading_page': i, 'pages': [i], 'paragraphs': [{'page': i, 'text': text}]})


def test_populate_reopen_and_refuse_overwrite(tmp_path):
    with open_qdrant(tmp_path/'q', create=True) as c:
        populate(c, COLLECTION, [doc(1, 'alpha beta'), doc(2, 'gamma delta')], Embed())
        with pytest.raises(ValueError, match='already exists'):
            populate(c, COLLECTION, [doc(3, 'x')], Embed())
    with open_qdrant(tmp_path/'q') as c:
        assert c.count(COLLECTION, exact=True).count == 2


def test_open_missing_index_says_what_to_do(tmp_path):
    with pytest.raises(ValueError, match='Run the index command'):
        open_qdrant(tmp_path/'none').__enter__()


def test_bm25_prefers_keyword_match(tmp_path):
    with open_qdrant(tmp_path/'q', create=True) as c:
        populate(c, COLLECTION, [doc(1, 'quantum circuits are simple'), doc(2, 'bananas and apples are fruit')], Embed())
        hits = SparseRetriever.from_qdrant(c).invoke('apples fruit', k=2)
    assert hits[0].metadata['breadcrumb'] == ['H2']
