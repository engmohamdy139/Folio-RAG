"""Settings: .env / environment loading shared by CLI, API and UI."""
from dataclasses import dataclass
import os
from pathlib import Path
import re


def env_file():
    path = Path('.env')
    rows = {}
    if path.is_file():
        for i, row in enumerate(path.read_text().splitlines(), 1):
            row = row.strip()
            if not row or row.startswith('#'):
                continue
            key, sep, value = row.partition('=')
            key = key.strip()
            if not sep or not re.fullmatch(r'RAG_[A-Z_]+', key):
                raise ValueError(f'.env line {i}: use RAG_KEY=value (no shell expansion).')
            rows[key] = value.strip().strip('\"\'')
    return lambda k, default: os.environ.get(k, rows.get(k, default))



@dataclass
class Settings:
    db: Path
    models: Path
    qdrant_url: str
    collection: str
    ollama_url: str
    model: str
    ollama_timeout: float
    threads: int

    @classmethod
    def from_env(cls) -> 'Settings':
        """Read RAG_* variables from the environment or .env."""
        e = env_file()
        os.environ['RAG_OCR_LANG'] = e('RAG_OCR_LANG', 'eng')
        return cls(Path(e('RAG_DB', '.data/cmis-paper.qdrant')), Path(e('RAG_MODELS', '.models')),
                   e('RAG_QDRANT_URL', ''), e('RAG_COLLECTION', 'book_sections'), e('RAG_OLLAMA_URL', 'http://127.0.0.1:11434'),
                   e('RAG_OLLAMA_MODEL', 'qwen2.5:1.5b'), float(e('RAG_OLLAMA_TIMEOUT', '60')), int(e('RAG_CPU_THREADS', '2')))


