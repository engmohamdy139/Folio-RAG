import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import warnings

# Never let ambient LangSmith credentials turn local graph execution into tracing traffic.
for key in ('LANGSMITH_TRACING', 'LANGSMITH_TRACING_V2', 'LANGCHAIN_TRACING', 'LANGCHAIN_TRACING_V2'):
    os.environ[key] = 'false'

from qdrant_client import QdrantClient, models as qm
from .core.config import env_file
from .ingest import ocr, load
from .llm.ollama import Ollama, loopback
from .pipeline import ask as run_ask, index_file
from .retrieval.encoders import BGE, CrossEncoder, fetch_models
from .retrieval.search import label
from .store import COLLECTION, storage, check_collection


def parser():
    e = env_file()
    os.environ['RAG_OCR_LANG'] = e('RAG_OCR_LANG', 'eng')  # .env is not exported, so hand it to ragbook.ocr
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--db', type=Path, default=e('RAG_DB', '.data/cmis-paper.qdrant'))
    common.add_argument('--models', type=Path, default=e('RAG_MODELS', '.models'))
    common.add_argument('--qdrant-url', default=e('RAG_QDRANT_URL', ''))
    common.add_argument('--collection', default=e('RAG_COLLECTION', COLLECTION))
    common.add_argument('--ollama-url', default=e('RAG_OLLAMA_URL', 'http://127.0.0.1:11434'))
    common.add_argument('--model', default=e('RAG_OLLAMA_MODEL', 'qwen2.5:1.5b'))
    common.add_argument('--ollama-timeout', type=float, default=e('RAG_OLLAMA_TIMEOUT', '60'))
    common.add_argument('--threads', type=int, default=e('RAG_CPU_THREADS', '2'))
    p = argparse.ArgumentParser(description='CPU-only hierarchy-aware paper and book RAG')
    subs = p.add_subparsers(dest='command', required=True)
    subs.add_parser('fetch-models', parents=[common], help='Download and verify pinned ONNX model files')
    s = subs.add_parser('sections', help='Show extracted headings / parent ID / PDF pages without models')
    s.add_argument('file', type=Path)
    s.add_argument('--parser', choices=['default', 'docling'], default='default', help='Docling is optional: pip install -r requirements-docling.txt')
    s = subs.add_parser('index', parents=[common], help='Create a new index. Existing indexes are never overwritten.')
    s.add_argument('file', type=Path)
    s.add_argument('--parser', choices=['default', 'docling'], default='default')
    s = subs.add_parser('ask', parents=[common], help='Ask a question with breadcrumb and page citations')
    s.add_argument('question')
    s.add_argument('--no-rerank', action='store_true', help='Skip section reranking, keep passage scorer constant')
    s.add_argument('--debug', action='store_true', help='Print retrieved section paths and ranking latency')
    s = subs.add_parser('check', parents=[common], help='Check local setup and print fixes')
    s.add_argument('--expect', type=Path, help='Also verify index content matches this exact file')
    s = subs.add_parser('serve', help='Start the local API and browser UI (loopback only)')
    s.add_argument('--port', type=int, default=8000)
    subs.add_parser('settings', parents=[common], help='Report non-secret runtime settings as JSON')
    return p


def check(a, ollama):
    failures = 0
    def step(name, fn, fix):
        nonlocal failures
        try:
            print(f'PASS {name}: {fn()}')
        except Exception as exc:
            failures += 1
            msg = ' '.join(str(exc).split())[:220]
            print(f'FAIL {name}: {msg} | Fix: {fix}')

    def backend():
        if a.qdrant_url:
            with storage(a, check_index=False) as (c, _):
                return f'{a.qdrant_url}, {len(c.get_collections().collections)} collection(s)'
        with closing(QdrantClient(':memory:')) as c:
            c.get_collections()
        return 'embedded Qdrant engine available (no server needed)'

    def index():
        with storage(a) as (c, n):
            count = check_collection(c, n)
            if a.expect:
                expected = sha256(a.expect.read_bytes()).hexdigest()
                f = qm.Filter(must=[qm.FieldCondition(
                    key='fingerprint', match=qm.MatchValue(value=expected))])
                if c.count(n, count_filter=f, exact=True).count != count:
                    raise ValueError('Indexed file does not match --expect. Use a separate index for this document.')
            return f'{count} sections in {n if a.qdrant_url else a.db}'

    def vector():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            d = BGE(a.models).embed_query('health check')
        if len(d) != 384:
            raise ValueError('Expected a 384-dimensional vector.')
        return 'loaded and produced a 384-dimensional vector'

    def cross():
        v = CrossEncoder(a.models).score_pairs('Can the model rank a passage?', ['A passage for checking ranking.'])
        if len(v) != 1:
            raise ValueError('Expected one score.')
        return 'loaded and scored one question/passage pair'

    tags = []
    def ping():
        tags.extend(ollama.tags())
        return a.ollama_url

    def model():
        if a.model not in tags:
            raise ValueError(f'{a.model} not in local tags (or Ollama is down).')
        return a.model

    ok, note = ocr.status()
    # Optional: without OCR, text-layer PDFs and Markdown still work; only scanned pages are skipped.
    print(f'{"PASS" if ok else "WARN"} OCR (optional): {note}' + ('' if ok else
          ' | Scanned pages are skipped until it is installed; text pages still work.'))
    step('Qdrant', backend, 'Start the loopback Qdrant server from the README, or clear RAG_QDRANT_URL for embedded.')
    step('Ollama', ping, 'Start `ollama serve` and confirm RAG_OLLAMA_URL.')
    step('Ollama model', model, f'Run `ollama pull {a.model}` with Ollama running.')
    step('Embedding model', vector, 'Run `python -m ragbook fetch-models` with the same settings.')
    step('Cross-encoder', cross, 'Run `python -m ragbook fetch-models` with the same settings.')
    step('Index', index, 'Run `python -m ragbook index fixture/cmis-2023-paper15.pdf` or select its existing index.')
    return 1 if failures else 0


def main():
    try:
        a = parser().parse_args()
        if a.command == 'sections':
            print(json.dumps([label(d) for d in load(a.file, a.parser)], indent=2, ensure_ascii=False))
            return 0
        if a.command == 'settings':
            Ollama(a.ollama_url, a.model)  # validate before Quickstart hands a tag to the CLI
            print(json.dumps({'ollama_url': loopback(a.ollama_url), 'model': a.model, 'db': str(a.db),
                              'qdrant_url': loopback(a.qdrant_url) if a.qdrant_url else ''}))
            return 0
        if a.command == 'serve':
            import uvicorn
            from .api.app import app
            print(f'UI: http://127.0.0.1:{a.port}/   API docs: http://127.0.0.1:{a.port}/docs')
            uvicorn.run(app, host='127.0.0.1', port=a.port, log_level='warning')
            return 0
        if a.command == 'fetch-models':
            fetch_models(a.models)
            print(f'Verified model files in {a.models.resolve()}')
            return 0
        if not 1 <= a.threads <= 64 or not 1 <= a.ollama_timeout <= 600:
            raise ValueError('Use 1–64 CPU threads and a 1–600 second Ollama timeout.')
        ollama = Ollama(a.ollama_url, a.model, a.ollama_timeout, a.threads)
        if a.command == 'check':
            return check(a, ollama)
        if a.command == 'index':
            docs = index_file(a, a.file, a.parser)
            dest = a.qdrant_url + ' / ' + a.collection if a.qdrant_url else str(a.db)
            print(f'Indexed {len(docs)} structural sections into Qdrant: {dest}')
            return 0
        result = run_ask(a, a.question, rerank=not a.no_rerank)
        if not a.debug:
            result = {k: v for k, v in result.items() if k in ('status', 'answer', 'citations')}
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result['status'] == 'answered' else 3 if result['status'] == 'insufficient_evidence' else 1
    except Exception as e:
        print('Error: ' + ' '.join(str(e).split())[:600], file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
