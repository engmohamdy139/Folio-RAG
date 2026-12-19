"""ONNX encoders: BGE embeddings and MiniLM cross-encoder reranking. Pinned public weights; serving reads local files only."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from langchain_core.embeddings import Embeddings
from tokenizers import Tokenizer

TOKENIZER_SHA = 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'
SPECS = {
    'embed': ('bge-small-en-v1.5', 'ea104dacec62c0de699686887e3f920caeb4f3e3',
              '6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4'),
    'rank': ('ms-marco-MiniLM-L-6-v2', 'a09144355adeed5f58c8ed011d209bf8ee5a1fec',
             'e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe'),
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def files(kind):
    return [('tokenizer.json', TOKENIZER_SHA), ('onnx/model_quantized.onnx', SPECS[kind][2])]


def fetch_models(root: Path):
    for kind, (repo, revision, _) in SPECS.items():
        for remote, checksum in files(kind):
            dest = root / kind / Path(remote).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and digest(dest) == checksum:
                continue
            url = f'https://huggingface.co/Xenova/{repo}/resolve/{revision}/{remote}'
            tmp = dest.with_name(dest.name + '.part')
            try:
                with urlopen(url, timeout=60) as r, tmp.open('wb') as f:
                    received = 0
                    while block := r.read(1024*1024):
                        received += len(block)
                        if received > 70_000_000:
                            raise ValueError('Model download unexpectedly large.')
                        f.write(block)
                if digest(tmp) != checksum:
                    raise ValueError(f'Checksum mismatch: {kind}/{dest.name}')
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)


class Encoder:
    def __init__(self, root, kind, threads=2):
        for remote, checksum in files(kind):
            file = root / kind / Path(remote).name
            if not file.is_file() or digest(file) != checksum:
                raise ValueError(f'Missing or invalid {file}. Run: python -m ragbook fetch-models --models {root}')
        self.tok = Tokenizer.from_file(str(root/kind/'tokenizer.json'))
        self.tok.enable_truncation(max_length=512, strategy='only_second' if kind == 'rank' else 'longest_first')
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root/kind/'model_quantized.onnx'), sess_options=opts,
                                            providers=['CPUExecutionProvider'])

    def infer(self, inputs, batch=8):
        for i in range(0, len(inputs), batch):
            tokens = self.tok.encode_batch(inputs[i:i+batch])
            arrays = {k: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
                      for k, attr in [('input_ids','ids'), ('attention_mask','attention_mask'),
                                      ('token_type_ids','type_ids')]}
            yield self.session.run(None, {x.name: arrays[x.name] for x in self.session.get_inputs()})[0]


def sections_for_models(doc, max_words=210):
    # Scan windows for model token limits only. Stored chunks/citations remain structural.
    title = ' > '.join(doc.metadata['breadcrumb'])
    words = [p['text'] for p in doc.metadata['paragraphs']]
    windows = []
    carry = []
    for part in words:
        current = part.split()
        if carry and len(carry) + len(current) > max_words:
            windows.append(title + '\n' + ' '.join(carry))
            carry = []
        while len(current) > max_words:
            windows.append(title + '\n' + ' '.join(current[:max_words]))
            current = current[max_words-25:]
        carry.extend(current)
    if carry or not windows:
        windows.append(title + '\n' + ' '.join(carry))
    return windows


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


class BGE(Embeddings):
    dimension = 384
    def __init__(self, root):
        self.encoder = Encoder(root, 'embed')

    def embed_documents(self, texts):
        if not texts:
            return []
        return unit(np.vstack([out[:, 0, :] for out in self.encoder.infer(texts)])).tolist()

    def embed_query(self, text):
        return self.embed_documents(['Represent this sentence for searching relevant passages: ' + text])[0]

    def embed_section(self, doc):
        return unit(np.mean(self.embed_documents(sections_for_models(doc)), axis=0)).tolist()


class CrossEncoder:
    def __init__(self, root):
        self.encoder = Encoder(root, 'rank')

    def score_pairs(self, query, passages):
        short_query = ' '.join(query.split()[:100])
        qids = self.encoder.tok.encode(short_query, add_special_tokens=False).ids[:100]
        short_query = self.encoder.tok.decode(qids, skip_special_tokens=False)
        pairs = [(short_query, passage) for passage in passages]
        return np.concatenate([x.reshape(-1) for x in self.encoder.infer(pairs)]) if pairs else []

    def rank(self, query, docs):
        passages = []
        counts = []
        for d in docs:
            views = sections_for_models(d)
            counts.append(len(views))
            passages.extend(views)
        results = self.score_pairs(query, passages)
        offset = 0
        scores = []
        for count in counts:
            scores.append(float(max(results[offset:offset+count])))
            offset += count
        return sorted(zip(docs, scores), key=lambda kv: -kv[1])
