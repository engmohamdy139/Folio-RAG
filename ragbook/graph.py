from time import perf_counter
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from langsmith import tracing_context

from .core.errors import ModelUnavailable
from .llm.verify import Evidence, evidence_for, verify
from .retrieval.search import rrf, label


class State(TypedDict, total=False):
    question: str
    rerank: bool
    route: str
    dense: list[Document]
    sparse: list[Document]
    fused: list[Document]
    ranked: list[Document]
    rerank_ms: float
    evidence: list[Evidence]
    generation: str
    attempts: int
    error: str
    verdict: str
    result: dict


def build_graph(dense, sparse, ranker, ollama, *, k=8, context_k=3):
    graph = StateGraph(State)

    def route(s):
        q = ' '.join(str(s.get('question', '')).split())
        return {'question': q, 'route': 'invalid' if not q or not any(c.isalnum() for c in q) or len(q) > 700 else 'retrieve'}

    def fuse(s):
        return {'fused': rrf(s['dense'], s['sparse'])[:k]}

    def rerank(s):
        started = perf_counter()
        order = [d for d, _ in ranker.rank(s['question'], s['fused'])] if s.get('rerank', True) else s['fused']
        return {'ranked': order, 'rerank_ms': (perf_counter() - started)*1000}

    def generate(s):
        docs = s['ranked'][:context_k]
        evidence = s.get('evidence') if s.get('attempts') else evidence_for(s['question'], docs, getattr(ranker, 'score_pairs', None))
        attempt = s.get('attempts', 0) + 1
        if not evidence:
            return {'attempts': attempt, 'generation': '{"id":0}', 'evidence': []}
        try:
            return {'attempts': attempt, 'generation': ollama.select(s['question'], evidence, retry=attempt > 1),
                    'evidence': evidence}
        except ModelUnavailable as e:
            return {'attempts': attempt, 'error': str(e), 'evidence': evidence, 'generation': ''}

    def verify_answer(s):
        verdict, citation = ('model_unavailable', None) if s.get('error') else verify(s['generation'], s['evidence'], s['ranked'][:context_k])
        if citation:
            result = {'status': 'answered', 'answer': citation['quote'], 'citations': [citation]}
        elif s.get('error'):
            result = {'status': 'model_unavailable', 'answer': s['error'], 'citations': []}
        else:
            result = {'status': 'insufficient_evidence', 'answer': 'I could not find a verified answer in the retrieved passages.', 'citations': []}
        return {'verdict': verdict, 'result': result}

    def invalid(_):
        return {'result': {'status': 'invalid_question', 'answer': 'Enter a question (1–700 characters).', 'citations': []}}

    graph.add_node('route_question', route)
    graph.add_node('retrieve_dense', lambda s: {'dense': dense.invoke(s['question'], k=k)})
    graph.add_node('retrieve_bm25', lambda s: {'sparse': sparse.invoke(s['question'], k=k)})
    graph.add_node('rrf', fuse)
    graph.add_node('cross_encoder', rerank)
    graph.add_node('generate', generate)
    graph.add_node('verify', verify_answer)
    graph.add_node('invalid', invalid)
    graph.add_edge(START, 'route_question')
    graph.add_conditional_edges('route_question', lambda s: ['invalid'] if s['route'] == 'invalid' else ['retrieve_dense', 'retrieve_bm25'],
                                ['invalid', 'retrieve_dense', 'retrieve_bm25'])
    graph.add_edge(['retrieve_dense', 'retrieve_bm25'], 'rrf')
    graph.add_edge('rrf', 'cross_encoder')
    graph.add_edge('cross_encoder', 'generate')
    graph.add_edge('generate', 'verify')
    graph.add_conditional_edges('verify', lambda s: 'generate' if s['verdict'] == 'invalid' and s['attempts'] < 2 else END,
                                ['generate', END])
    graph.add_edge('invalid', END)
    return graph.compile()


def query(graph, question, rerank=True, debug=False):
    with tracing_context(enabled=False):
        state = graph.invoke({'question': question, 'rerank': rerank})
    result = state['result']
    if debug:
        result = {**result, 'trace': {k: [label(d) for d in state.get(k, [])] for k in ['dense','sparse','fused','ranked']},
                  'rerank_ms': state.get('rerank_ms', 0), 'attempts': state.get('attempts', 0)}
    return result
