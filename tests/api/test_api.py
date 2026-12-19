"""API tests through FastAPI's TestClient. Ollama is replaced by a deterministic selector; models, Qdrant and PDFs are real."""
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from ragbook import pipeline
from ragbook.api.app import app
from ragbook.ingest import docling, ocr

PAPER = Path(__file__).parents[2]/'fixture/cmis-2023-paper15.pdf'
MODELS = Path('.models')
needs_models = pytest.mark.skipif(not (MODELS/'embed/model_quantized.onnx').is_file(), reason='run: python -m ragbook fetch-models')


class FakeOllama:
    """Picks the passage that mentions pauli-z; stands in for the LLM only."""
    def __init__(self, up=True):
        self.up = up

    def tags(self):
        if not self.up:
            from ragbook.core.errors import ModelUnavailable
            raise ModelUnavailable('Ollama not reachable at http://127.0.0.1:11434. Start it with `ollama serve`.')
        return ['qwen2.5:1.5b']

    def select(self, q, evidence, retry=False):
        return '{"id":%d}' % next(i for i, e in enumerate(evidence, 1) if 'pauli-z' in e.text.lower())


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv('RAG_DB', str(tmp_path/'cmis.qdrant'))
    monkeypatch.setenv('RAG_MODELS', str(MODELS))
    monkeypatch.setattr(pipeline, 'ollama_for', lambda a: FakeOllama())
    return TestClient(app)


def test_ui_is_served(client):
    r = client.get('/')
    assert r.status_code == 200 and 'Structure RAG' in r.text


def test_non_loopback_host_rejected(client):
    assert client.get('/health', headers={'host': 'evil.example'}).status_code == 403


def test_health_reports_every_piece(client):
    body = client.get('/health').json()
    assert set(body['checks']) == {'qdrant', 'models', 'ollama', 'ocr', 'docling'}
    assert all('ok' in v and 'detail' in v for v in body['checks'].values())
    assert body['checks']['docling']['ok'] == docling.available()
    if not docling.available():
        assert 'requirements-docling.txt' in body['checks']['docling']['fix']


def test_options_show_unavailable_parser_with_install_hint(client, monkeypatch):
    monkeypatch.setattr(docling, 'available', lambda: False)
    o = client.get('/options').json()
    ids = {p['id']: p for p in o['parsers']}
    assert ids['default']['available'] is True
    assert ids['docling']['available'] is False and 'pip install' in ids['docling']['install_hint']


def test_options_report_ollama_down(client, monkeypatch):
    monkeypatch.setattr(pipeline, 'ollama_for', lambda a: FakeOllama(up=False))
    o = client.get('/options').json()
    assert o['ask']['available'] is False and 'ollama serve' in o['ask']['install_hint']


def test_options_report_ocr_missing(client, monkeypatch):
    monkeypatch.setattr(ocr, 'status', lambda lang=None: (False, 'Tesseract is not installed.'))
    o = client.get('/options').json()
    assert 'apt install' in o['parsers'][0]['notes']


def test_index_rejects_non_pdf(client):
    r = client.post('/index', data={'name': 'x'}, files={'file': ('a.pdf', b'hello', 'application/pdf')})
    assert r.status_code == 422 and r.json()['fix']


def test_index_requires_exactly_one_source(client):
    assert client.post('/index', data={'name': 'x'}).status_code == 422


def test_index_rejects_bad_name_and_parser(client):
    assert client.post('/index', data={'name': '../x', 'bundled': 'true'}).status_code == 422
    assert client.post('/index', data={'name': 'x', 'bundled': 'true', 'parser': 'nope'}).status_code == 422


def test_index_docling_not_installed_is_409_with_fix(client, monkeypatch):
    monkeypatch.setattr(docling, 'available', lambda: False)
    r = client.post('/index', data={'name': 'x', 'bundled': 'true', 'parser': 'docling'})
    assert r.status_code == 409 and 'requirements-docling.txt' in r.json()['fix']


def test_ask_unknown_index_is_404(client):
    r = client.post('/ask', json={'question': 'anything', 'index': 'nope'})
    assert r.status_code == 404 and 'GET /indexes' in r.json()['fix']


def test_ask_validates_question(client):
    assert client.post('/ask', json={'question': '', 'index': 'x'}).status_code == 422
    assert client.post('/ask', json={'question': 'x'*701, 'index': 'x'}).status_code == 422


@needs_models
def test_upload_index_ask_end_to_end(client):
    """Upload the paper, index it, ask: answer, correct PDF page and section path."""
    with PAPER.open('rb') as f:
        r = client.post('/index', data={'name': 'paper'}, files={'file': ('paper.pdf', f, 'application/pdf')})
    assert r.status_code == 200 and r.json()['sections'] == 14
    assert client.get('/indexes').json()[0]['name'] == 'paper'
    assert client.post('/index', data={'name': 'paper', 'bundled': 'true'}).status_code == 409
    assert client.post('/index', data={'name': 'paper', 'bundled': 'true', 'replace': 'true'}).status_code == 200
    r = client.post('/ask', json={'question': 'Which operator measures each qubit on the computational basis?', 'index': 'paper'})
    body = r.json()
    assert r.status_code == 200 and body['status'] == 'answered'
    c = body['citations'][0]
    assert c['quote_page'] == 5 and c['breadcrumb'][-1].startswith('3.2.1') and 'pauli-z' in c['quote'].lower()
    assert body['candidates'] and body['timings']['total_ms'] > 0
    no_rerank = client.post('/ask', json={'question': 'Which operator measures each qubit on the computational basis?',
                                          'index': 'paper', 'rerank': False}).json()
    assert no_rerank['timings']['rerank_ms'] == 0 or no_rerank['status'] == 'answered'


@needs_models
def test_ask_with_ollama_down_is_503_with_fix(client, monkeypatch):
    client.post('/index', data={'name': 'paper', 'bundled': 'true'})
    monkeypatch.setattr(pipeline, 'ollama_for', lambda a: FakeOllama(up=False))
    r = client.post('/ask', json={'question': 'What is measured?', 'index': 'paper'})
    assert r.status_code == 503 and 'ollama serve' in r.json()['fix']
