import os
from pathlib import Path

import pytest

from ragbook.llm.ollama import Ollama
from ragbook.ingest import load
from ragbook.graph import build_graph, query
from ragbook.retrieval.encoders import BGE, CrossEncoder
from ragbook.retrieval.search import DenseRetriever, SparseRetriever
from ragbook.store import COLLECTION, build_index, open_qdrant


@pytest.mark.integration
def test_real_pdf_local_onnx_qdrant_langgraph(tmp_path):
    models = Path(os.environ.get('RAG_MODELS', '.models'))
    if not (models/'embed/model_quantized.onnx').is_file():
        pytest.skip('Run python -m ragbook fetch-models before the real-model integration test.')
    doc = Path(__file__).parents[1]/'fixture/cmis-2023-paper15.pdf'
    e, r = BGE(models), CrossEncoder(models)
    target = tmp_path/'paper'
    build_index(target, load(doc), e)
    with open_qdrant(target) as c:
        assert c.count(COLLECTION, exact=True).count == 14
        dense = DenseRetriever(client=c, embedder=e)
        sparse = SparseRetriever.from_qdrant(c)
        ollama_url = os.environ.get('RAG_TEST_OLLAMA_URL')

        class EvidenceFixture:
            def select(self, q, evidence, retry=False):
                # Only this component is stubbed in the offline variant.
                index = next(i for i, ev in enumerate(evidence, 1) if 'pauli-z' in ev.text.lower())
                return '{"id":%d}' % index

        ollama = Ollama(ollama_url, 'qwen2.5:1.5b') if ollama_url else EvidenceFixture()
        result = query(build_graph(dense, sparse, r, ollama), 'Which operator measures each qubit on the computational basis?', debug=True)
        assert result['status'] == 'answered'
        assert result['trace']['dense'] and result['trace']['sparse']
        assert result['rerank_ms'] > 0
        assert 'pauli-z' in result['answer'].lower()
        assert result['citations'][0]['quote_page'] == 5
        assert result['citations'][0]['breadcrumb'][-1] == '3.2.1. Quantum part'
