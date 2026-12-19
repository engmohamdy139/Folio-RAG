"""Paired fixed-k experiment, same generator and evidence selection in both arms."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter

from qdrant_client import models as qm

from ragbook.llm.ollama import Ollama
from ragbook.graph import build_graph, query
from ragbook.retrieval.encoders import BGE, CrossEncoder
from ragbook.retrieval.search import DenseRetriever, SparseRetriever
from ragbook.store import COLLECTION, open_qdrant

PAPER_SHA = "82f9f2e2da39af7c0e296d9a5f514eed11ba108d9a028aac5cc9299617d135a5"


def correct_section(row, gold):
    return any(row['breadcrumb'][-1].startswith(prefix) for prefix in gold['sections']) and bool(set(row['pages']) & set(gold['pages']))


def grade(result, gold):
    return any(correct_section(c, gold) and c['quote_page'] in gold['pages'] and all(re.search(rx, c['quote'], re.I) for rx in gold['match'])
               for c in result['citations'])


def summary(rows):
    return {mode: {'hit_at_1': sum(row[mode]['hit_at_1'] for row in rows),
                   'hit_at_3': sum(row[mode]['hit_at_3'] for row in rows),
                   'rubric_correct': sum(row[mode]['rubric_correct'] for row in rows),
                   'answered': sum(row[mode]['status'] == 'answered' for row in rows),
                   'median_query_ms': round(median(row[mode]['query_ms'] for row in rows)),
                   'median_rerank_ms': round(median(row[mode]['rerank_ms'] for row in rows))}
            for mode in ('rrf', 'reranked')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--ollama', default='http://127.0.0.1:11434')
    p.add_argument('--model', default='qwen2.5:1.5b')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int, default=20)
    a = p.parse_args()
    if not 0 <= a.start < a.stop <= 20:
        p.error("Use 0 <= --start < --stop <= 20.")
    rows = []
    ollama = Ollama(a.ollama, a.model)
    assert a.model in ollama.tags(), 'Pull the selected local model before evaluation.'
    with open_qdrant(a.db) as c:
        paper = qm.Filter(must=[qm.FieldCondition(key='fingerprint', match=qm.MatchValue(value=PAPER_SHA))])
        if c.count(COLLECTION, count_filter=paper, exact=True).count != 14 or c.count(COLLECTION, exact=True).count != 14:
            raise ValueError('Benchmark expects the 14-section CMIS paper index. Run the paper index step first.')
        graph = build_graph(DenseRetriever(client=c, embedder=BGE(a.models)), SparseRetriever.from_qdrant(c), CrossEncoder(a.models), ollama)
        for n, gold in enumerate(json.loads(Path(__file__).with_name('questions.json').read_text())[a.start:a.stop], a.start):
            row = {k: gold[k] for k in ['id', 'question', 'gold']}
            arms = [('rrf', False), ('reranked', True)]
            if n % 2:
                arms.reverse()
            for mode, rerank in arms:
                t = perf_counter()
                try:
                    result = query(graph, gold['question'], rerank=rerank, debug=True)
                except Exception as e:
                    raise RuntimeError(f'Failure evaluating {gold["id"]} / {mode}') from e
                assert result['status'] != 'model_unavailable', result['answer']
                ranked = result['trace']['ranked']
                row[mode] = {k: result[k] for k in ['status','answer','citations','rerank_ms','attempts']}
                row[mode].update(hit_at_1=any(correct_section(d, gold) for d in ranked[:1]),
                                 hit_at_3=any(correct_section(d, gold) for d in ranked[:3]),
                                 top3=[d['breadcrumb'] for d in ranked[:3]], rubric_correct=grade(result, gold),
                                 query_ms=round((perf_counter()-t)*1000))
            rows.append(row)
            print(gold['id'], [(m, row[m]['hit_at_1'], row[m]['rubric_correct']) for m in ['rrf','reranked']], flush=True)
            a.out.write_text(json.dumps({'paper_sha256': PAPER_SHA, 'model': a.model, 'count': len(rows), 'summary': summary(rows), 'rows': rows}, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
