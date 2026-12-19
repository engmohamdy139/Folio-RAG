"""Local FastAPI pipeline. It calls ragbook.service, the same code the CLI uses."""
from contextlib import redirect_stderr
from dataclasses import replace
import io
import json
import re
from pathlib import Path
import shutil
import threading
import time
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from .schemas import AskRequest, AskResponse, Health, IndexInfo

from .. import pipeline
from ..core.config import Settings
from ..core.errors import ModelUnavailable
from ..ingest import ocr

MAX_UPLOAD = 50 * 1024 * 1024
NAME = re.compile(r'[A-Za-z0-9_-]{1,60}')
LOCK = threading.Lock()  # embedded Qdrant allows one opener at a time
app = FastAPI(title='Structure RAG', version='1.0',
              description='Local, CPU-only structure-aware RAG. Loopback only, no authentication.')


def fail(status, error, fix=None):
    raise HTTPException(status, {'error': error, **({'fix': fix} if fix else {})})


@app.exception_handler(HTTPException)
async def http_error(_, exc):
    body = exc.detail if isinstance(exc.detail, dict) else {'error': str(exc.detail)}
    return JSONResponse(body, status_code=exc.status_code)


@app.exception_handler(Exception)
async def any_error(_, exc):
    return JSONResponse({'error': ' '.join(str(exc).split())[:400] or exc.__class__.__name__,
                         'fix': 'Check the server terminal for details.'}, status_code=500)


@app.middleware('http')
async def loopback_only(request: Request, call_next):
    host = (request.headers.get('host') or '').rsplit(':', 1)[0].strip('[]')
    if host not in ('127.0.0.1', 'localhost', '::1', 'testserver'):
        return JSONResponse({'error': 'Only loopback access is allowed.'}, status_code=403)
    return await call_next(request)


def settings():
    return Settings.from_env()


def index_root(a):
    return Path(a.db).parent / 'indexes'


def index_dir(a, name):
    if not NAME.fullmatch(name):
        fail(422, 'Index name must be 1-60 letters, digits, "-" or "_".')
    return index_root(a) / name


@app.get('/health', response_model=Health)
def health():
    checks = pipeline.health(settings())
    return {'ok': all(v['ok'] for k, v in checks.items() if k not in ('docling', 'ocr')), 'checks': checks}


@app.get('/options')
def options():
    return pipeline.options(settings())


@app.get('/indexes', response_model=list[IndexInfo])
def indexes():
    a = settings()
    out = []
    for meta in sorted(index_root(a).glob('*/meta.json')):
        out.append(json.loads(meta.read_text()))
    return out


@app.post('/index', response_model=IndexInfo)
def build_index(file: UploadFile | None = File(None), bundled: bool = Form(False), name: str = Form(...),
                parser: Literal['default', 'docling'] = Form('default'),
                chunking: Literal['structure'] = Form('structure'), replace: bool = Form(False)):
    a = settings()
    target = index_dir(a, name)
    if parser == 'docling' and not pipeline.options(a)['parsers'][1]['available']:
        fail(409, 'The Docling parser is not installed.', 'pip install -r requirements-docling.txt')
    if (target / 'index.qdrant').exists() and not replace:
        fail(409, f'Index "{name}" already exists.', 'Send replace=true to rebuild it, or choose another name.')
    if bundled == (file is not None):
        fail(422, 'Send exactly one of: a PDF file, or bundled=true.')
    if not pipeline.health(a)['models']['ok']:
        fail(503, 'Retrieval models are missing.', 'python -m ragbook fetch-models')
    target.mkdir(parents=True, exist_ok=True)
    pdf = target / 'source.pdf'
    if bundled:
        shutil.copyfile(pipeline.BUNDLED, pdf)
    else:
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            fail(413, 'PDF is larger than 50 MB.', 'Split the PDF or index a smaller file.')
        if not data.startswith(b'%PDF'):
            fail(422, 'That file is not a PDF.', 'Upload a .pdf file.')
        pdf.write_bytes(data)
    notices = io.StringIO()
    started = time.perf_counter()
    try:
        with LOCK, redirect_stderr(notices):
            docs = pipeline.index_file(replace_db(a, target), pdf, parser, replace=True)
    except ValueError as e:
        if not (target / 'index.qdrant').exists():
            shutil.rmtree(target, ignore_errors=True)
        fail(422, str(e), 'Use a text or scanned PDF; for scans install OCR: ' + ocr.INSTALL)
    info = {'name': name, 'source': file.filename if file else pipeline.BUNDLED.name, 'parser': parser,
            'chunking': chunking, 'sections': len(docs),
            'ocr_pages': sorted({p for d in docs for p in d.metadata.get('ocr_pages', [])}),
            'seconds': round(time.perf_counter() - started, 1)}
    (target / 'meta.json').write_text(json.dumps(info))
    return info


def replace_db(a, target):
    return replace(a, db=target / 'index.qdrant', qdrant_url='')


@app.post('/ask', response_model=AskResponse)
def ask(req: AskRequest):
    a = settings()
    target = index_dir(a, req.index)
    if req.index == 'bundled' and not (target / 'index.qdrant').exists():
        fail(404, 'The bundled paper is not indexed yet.', 'POST /index with name=bundled and bundled=true, or use the UI button.')
    if not (target / 'index.qdrant').exists():
        fail(404, f'No index named "{req.index}".', 'GET /indexes lists them; POST /index creates one.')
    try:
        with LOCK:
            result = pipeline.ask(replace_db(a, target), req.question, rerank=req.rerank)
    except ModelUnavailable as e:
        fail(503, str(e), 'Start Ollama: OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve')
    except ValueError as e:
        fail(409 if 'Ollama model' in str(e) else 422, str(e), f'ollama pull {a.model}' if 'Ollama model' in str(e) else None)
    if result['status'] == 'model_unavailable':
        fail(503, result['answer'], 'Start or restart Ollama, then check `bash check.sh`.')
    return {'status': result['status'], 'answer': result['answer'], 'citations': result['citations'],
            'candidates': [{'breadcrumb': c['breadcrumb'], 'pages': c['pages']} for c in result['trace']['ranked']],
            'timings': result['timings'], 'attempts': result.get('attempts', 0)}


@app.get('/', response_class=HTMLResponse)
def ui():
    return (Path(__file__).parents[1] / 'ui/index.html').read_text(encoding='utf-8')
