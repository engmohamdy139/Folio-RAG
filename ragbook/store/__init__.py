"""Qdrant access: embedded or server, index build/open, schema check."""
import os
from contextlib import closing, contextmanager
from pathlib import Path
import tempfile

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models
import re

from ..chunking import SCHEMA
from ..llm.ollama import loopback
from ..retrieval.encoders import SPECS

COLLECTION = 'book_sections'


def as_doc(point) -> Document:
    """Rebuild a section Document from a stored Qdrant point."""
    payload = dict(point.payload)
    text = payload.pop('text')
    return Document(id=str(point.id), page_content=text, metadata=payload)


def populate(client, collection, docs, embedder):
    if client.collection_exists(collection):
        raise ValueError(f'Collection {collection} already exists. Choose a different collection name.')
    client.create_collection(collection, vectors_config=models.VectorParams(size=embedder.dimension,
                             distance=models.Distance.COSINE), metadata={'schema': SCHEMA, 'embedding': SPECS['embed'][1]})
    try:
        for start in range(0, len(docs), 16):
            batch = docs[start:start+16]
            client.upsert(collection, points=[models.PointStruct(id=d.id, vector=embedder.embed_section(d),
                payload={'text': d.page_content, **d.metadata}) for d in batch], wait=True)
        if client.count(collection, exact=True).count != len(docs):
            raise RuntimeError('Qdrant count did not match parsed chunks.')
    except Exception:
        client.delete_collection(collection)  # this command created it; never remove existing user data
        raise


def build_index(destination, docs, embedder):
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError('Index path already exists; choose a new path to rebuild without overwriting.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rag-build-', dir=destination.parent) as temp:
        staged = Path(temp) / 'qdrant'
        with open_qdrant(staged, create=True) as client:
            populate(client, COLLECTION, docs, embedder)
        if destination.exists():
            raise ValueError('Index path was created by another process; use a new path.')
        os.rename(staged, destination)


class open_qdrant:
    def __init__(self, path, create=False):
        self.path, self.create = Path(path), create

    def __enter__(self):
        if not self.create and not self.path.is_dir():
            raise ValueError('Index not found. Run the index command first.')
        self.client = QdrantClient(path=str(self.path))
        if not self.create:
            try:
                meta = self.client.get_collection(COLLECTION).config.metadata or {}
                if meta != {'schema': SCHEMA, 'embedding': SPECS['embed'][1]}:
                    raise ValueError('Index schema or embedding model changed; rebuild into a new path.')
            except Exception:
                self.client.close()
                raise
        return self.client

    def __exit__(self, *_):
        self.client.close()


def scroll_all(client, collection=COLLECTION):
    out = []
    cursor = None
    while True:
        points, cursor = client.scroll(collection, limit=256, offset=cursor, with_payload=True)
        out.extend(as_doc(point) for point in points)
        if cursor is None:
            return out




def collection_name(a):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', a.collection):
        raise ValueError('Choose an alphanumeric collection name; underscore and hyphen are also allowed.')
    return a.collection if a.qdrant_url else COLLECTION


@contextmanager
def storage(a, *, check_index=True):
    """Yield (client, collection) for the configured Qdrant (server URL or embedded path)."""
    name = collection_name(a)
    if a.qdrant_url:
        url = loopback(a.qdrant_url)
        with closing(QdrantClient(url=url, timeout=5, prefer_grpc=False, trust_env=False)) as c:
            if check_index:
                check_collection(c, name)
            yield c, name
    else:
        with open_qdrant(a.db) as c:
            yield c, name


def check_collection(c, name):
    info = c.get_collection(name)
    if info.config.metadata != {'schema': SCHEMA, 'embedding': SPECS['embed'][1]}:
        raise ValueError('Index schema or embedding mismatch; build a new index.')
    n = c.count(name, exact=True).count
    if not n:
        raise ValueError('Index has no stored sections.')
    return n




