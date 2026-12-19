"""Retrieval-only check on the 20 questions: no Ollama. Section hit@1/hit@3 for RRF order and reranked order."""
import json
import sys
from pathlib import Path

from ragbook.retrieval.encoders import BGE, CrossEncoder
from ragbook.retrieval.search import DenseRetriever, SparseRetriever, rrf
from ragbook.store import open_qdrant


def hit(doc, gold):
    return doc.metadata['breadcrumb'][-1].startswith(tuple(gold['sections'])) and bool(set(doc.metadata['pages']) & set(gold['pages']))


def main(db, models='.models'):
    qs = json.loads((Path(__file__).parent / 'questions.json').read_text())
    embed, rank = BGE(Path(models)), CrossEncoder(Path(models))
    totals = {'rrf': [0, 0], 'reranked': [0, 0]}
    with open_qdrant(db) as c:
        dense, sparse = DenseRetriever(client=c, embedder=embed), SparseRetriever.from_qdrant(c)
        for g in qs:
            fused = rrf(dense.invoke(g['question'], k=8), sparse.invoke(g['question'], k=8))[:8]
            reranked = [d for d, _ in rank.rank(g['question'], fused)]
            for name, order in (('rrf', fused), ('reranked', reranked)):
                totals[name][0] += hit(order[0], g)
                totals[name][1] += any(hit(d, g) for d in order[:3])
    print(json.dumps({'questions': len(qs), **{k: {'hit@1': v[0], 'hit@3': v[1]} for k, v in totals.items()}}))


if __name__ == '__main__':
    main(sys.argv[1])
