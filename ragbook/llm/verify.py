"""Evidence selection and the fail-closed quote verifier."""
from collections import Counter
from dataclasses import dataclass
from math import log
import json
import re

from ..retrieval.search import tokens, label

from .ollama import STOP


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    page: int | None
    text: str


def termset(text):
    def base(w):
        return w[:-3] if len(w) >= 7 and w.endswith('ing') else w[:-1] if len(w) >= 5 and w.endswith('s') else w
    return {base(w) for w in tokens(text) if w not in STOP and len(w) > 1}


def evidence_for(query, docs, score_pairs=None):
    q = termset(query)
    by_doc = []
    for doc in docs:
        m = doc.metadata
        parts = m['paragraphs']
        candidates = []
        for p in parts:
            # Do not quote isolated table cells/equation fragments as answers. For long prose,
            # take full sentences when possible. The original chunk remains intact.
            text = p['text']
            if len(tokens(text)) < 5 or re.match(r'^(?:figure|table)\s+\d+', text, re.I):
                continue
            seq = re.split(r'(?<=[.!?])\s+(?=[A-Z“])', text)
            for j, s in enumerate(seq):
                span = s
                if len(span.split()) < 13 and j+1 < len(seq) and len((span+' '+seq[j+1]).split()) <= 48:
                    span += ' ' + seq[j+1]
                if len(span.split()) < 5:
                    continue
                if len(span.split()) > 52:
                    words = list(re.finditer(r'\S+', span))
                    for start in range(0, len(words), 32):
                        tail = min(start+48, len(words))
                        if tail-start >= 5:
                            candidates.append((Evidence(doc.id, p['page'], span[words[start].start():words[tail-1].end()]), j))
                else:
                    candidates.append((Evidence(doc.id, p['page'], span), j))
        by_doc.append(candidates)
    counts = Counter(t for pool in by_doc for e, _ in pool for t in termset(e.text) & q)

    def relevance(e):
        hits = termset(e.text) & q
        return sum(1/(1+log(1+counts[t])) for t in sorted(hits)) / max(len(e.text.split())/27, 1)**.35

    candidates = []
    for pool in by_doc:
        ranked = sorted(pool, key=lambda pair: (-relevance(pair[0]), pair[1]))
        added = []
        for e, _ in ranked:
            if not any(e.text in a.text or a.text in e.text for a in added):
                added.append(e)
            if len(added) == 22:
                break
        candidates.extend(added)
    if not candidates:
        return []
    if score_pairs is None:
        return sorted(candidates, key=lambda e: -relevance(e))[:4]
    headings = {d.id: d.metadata['breadcrumb'][-1] for d in docs}
    scores = score_pairs(query, [headings[e.doc_id] + ': ' + e.text for e in candidates])
    semantic = sorted(range(len(candidates)), key=lambda i: -scores[i])
    lexical = sorted(range(len(candidates)), key=lambda i: -relevance(candidates[i]))
    ranks = {i: k for k, i in enumerate(lexical, 1)}
    merged = sorted(enumerate(semantic, 1), key=lambda item: -(2/(10+item[0]) + 1/(10+ranks[item[1]])))
    # The logit floor catches some off-topic questions, but is not entailment.
    return [candidates[i] for _, i in merged[:5] if scores[i] >= -8.0]


def verify(raw, evidence, docs):
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or set(parsed) != {'id'} or type(parsed['id']) is not int:
            return 'invalid', None
        i = parsed['id']
    except (ValueError, TypeError):
        return 'invalid', None
    if i == 0:
        return 'insufficient', None
    if not 1 <= i <= len(evidence):
        return 'invalid', None
    selected = evidence[i-1]
    doc = next((d for d in docs if d.id == selected.doc_id), None)
    if doc is None:
        return 'invalid', None
    m = doc.metadata
    valid = (selected.page == m['heading_page'] and selected.text in m['breadcrumb'][-1]) or any(
        selected.page == p['page'] and selected.text in p['text'] for p in m['paragraphs'])
    if not valid:
        return 'invalid', None
    return 'supported', {**label(doc), 'quote_page': selected.page, 'quote': selected.text}
