"""The one pipeline behind CLI, API and UI: index, ask, health, options."""
from contextlib import closing
from pathlib import Path
import shutil
import time

from qdrant_client import QdrantClient

from .graph import build_graph, query
from .ingest import PARSERS, load
from .ingest import ocr
from .llm.ollama import Ollama
from .retrieval.encoders import BGE, CrossEncoder
from .retrieval.search import DenseRetriever, SparseRetriever
from .store import build_index, populate, storage

ROOT = Path(__file__).resolve().parents[1]
BUNDLED = ROOT / 'fixture/cmis-2023-paper15.pdf'


def ollama_for(a):
    return Ollama(a.ollama_url, a.model, a.ollama_timeout, a.threads)


def ask(a, question, rerank=True):
    """Retrieve, rerank, select and verify. Returns the verified result plus candidates and timings."""
    started = time.perf_counter()
    ollama = ollama_for(a)
    if a.model not in ollama.tags():
        raise ValueError(f'Ollama model not installed. Run `ollama pull {a.model}`.')
    with storage(a) as (c, n):
        graph = build_graph(DenseRetriever(client=c, embedder=BGE(a.models), collection=n),
                            SparseRetriever.from_qdrant(c, n), CrossEncoder(a.models), ollama)
        result = query(graph, question, rerank=rerank, debug=True)
    result['timings'] = {'rerank_ms': round(result.get('rerank_ms', 0)), 'total_ms': round((time.perf_counter() - started) * 1000)}
    return result


def index_file(a, path, parser='default', replace=False):
    """Parse and index one file at a.db (embedded) or a.qdrant_url/a.collection (server)."""
    docs = load(path, parser)
    embed = BGE(a.models)
    if a.qdrant_url:
        with storage(a, check_index=False) as (c, n):
            populate(c, n, docs, embed)
        return docs
    db = Path(a.db)
    if replace and db.exists():
        staged = db.with_name(db.name + '.new')
        shutil.rmtree(staged, ignore_errors=True)
        build_index(staged, docs, embed)
        shutil.rmtree(db)
        staged.rename(db)
    else:
        build_index(db, docs, embed)
    return docs


def health(a):
    """Each item: {ok, detail, fix?}. Never raises."""
    out = {}

    def probe(name, fn, fix):
        try:
            out[name] = {'ok': True, 'detail': fn()}
        except Exception as exc:
            out[name] = {'ok': False, 'detail': ' '.join(str(exc).split())[:200], 'fix': fix}

    def qdrant():
        with closing(QdrantClient(':memory:')) as c:
            c.get_collections()
        return 'embedded Qdrant engine available'

    def models():
        BGE(a.models), CrossEncoder(a.models)
        return f'embedding and ranking models in {a.models}'

    def ollama():
        tags = ollama_for(a).tags()
        if a.model not in tags:
            raise ValueError(f'{a.model} is not installed')
        return f'{a.ollama_url} with {a.model}'

    probe('qdrant', qdrant, 'pip install -r requirements.txt')
    probe('models', models, 'python -m ragbook fetch-models')
    probe('ollama', ollama, f'OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve   (then: ollama pull {a.model})')
    ok, note = ocr.status()
    out['ocr'] = {'ok': ok, 'detail': note, **({} if ok else {'fix': ocr.INSTALL})}
    dok = PARSERS['docling'].available()
    out['docling'] = {'ok': dok, 'detail': 'docling importable' if dok else 'docling is not installed (optional)',
                      **({} if dok else {'fix': 'pip install -r requirements-docling.txt'})}
    return out


def options(a):
    h = health(a)
    return {'parsers': [
        {'id': 'default', 'label': 'Default (headings from fonts, numbering, bookmarks; OCR for scanned pages)',
         'available': True, 'notes': 'OCR for scans ' + ('on' if h['ocr']['ok'] else 'off: ' + h['ocr']['fix'])},
        {'id': 'docling', 'label': 'Docling layout + hybrid chunking (optional, heavier)', 'available': h['docling']['ok'],
         **({} if h['docling']['ok'] else {'install_hint': h['docling']['fix']})}],
        'chunking': [{'id': 'structure', 'label': 'One chunk per heading (default parser) / Docling hybrid chunks grouped by heading',
                      'available': True}],
        'rerank': {'available': h['models']['ok'], **({} if h['models']['ok'] else {'install_hint': h['models']['fix']})},
        'ask': {'available': h['ollama']['ok'] and h['models']['ok'],
                **({} if h['ollama']['ok'] else {'install_hint': h['ollama']['fix']})},
        'bundled_document': BUNDLED.name}
