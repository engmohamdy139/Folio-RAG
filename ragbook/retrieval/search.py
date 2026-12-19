"""Dense and sparse retrievers and reciprocal rank fusion."""
from collections import defaultdict
import re
import unicodedata

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from ..store import COLLECTION, as_doc, scroll_all

def tokens(s):
    return re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', s).casefold())


def label(doc):
    m = doc.metadata
    return {'chunk_id': doc.id, 'source': m['source'], 'breadcrumb': m['breadcrumb'],
            'pages': m['pages'], 'parent_id': m['parent_id'],
            **({'ocr_pages': m['ocr_pages']} if m.get('ocr_pages') else {})}


class DenseRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    client: QdrantClient
    embedder: object
    collection: str = COLLECTION

    def _get_relevant_documents(self, query, *, run_manager, k=10):
        hits = self.client.query_points(self.collection, query=self.embedder.embed_query(query),
                                        limit=k, with_payload=True).points
        return [as_doc(hit) for hit in hits]


class SparseRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    docs: list[Document]
    bm25: BM25Okapi
    postings: dict[str, set[int]]

    @classmethod
    def from_qdrant(cls, client, collection=COLLECTION):
        docs = scroll_all(client, collection)
        corpus = [tokens(d.page_content) for d in docs]
        if not docs or not any(corpus):
            raise ValueError('Qdrant index has no searchable text.')
        postings = defaultdict(set)
        for i, row in enumerate(corpus):
            for term in set(row):
                postings[term].add(i)
        return cls(docs=docs, bm25=BM25Okapi(corpus), postings=dict(postings))

    def _get_relevant_documents(self, query, *, run_manager, k=10):
        terms = list(dict.fromkeys(tokens(query)))
        candidates = set().union(*(self.postings.get(t, set()) for t in terms))
        scores = self.bm25.get_scores(terms)
        return [self.docs[i] for i in sorted(candidates, key=lambda i: (-scores[i], self.docs[i].id))[:k]]


def rrf(*lists, k=60):
    if k <= 0:
        raise ValueError('RRF k must be positive.')
    scores, docs = defaultdict(float), {}
    for ranking in lists:
        seen = set()
        for rank, doc in enumerate(ranking, 1):
            if doc.id in seen:
                continue
            seen.add(doc.id)
            docs.setdefault(doc.id, doc)
            scores[doc.id] += 1/(k+rank)
    return [docs[i] for i in sorted(scores, key=lambda i: (-scores[i], i))]
