from langchain_core.documents import Document
import pytest

from ragbook.core.errors import ModelUnavailable
from ragbook.llm.ollama import Ollama, loopback
from ragbook.llm.verify import Evidence, verify
from ragbook.graph import build_graph, query


def fixture():
    passage = 'A documented test answer is seven tokens.'
    return Document(id='test-id', page_content=passage, metadata={'source':'fixture.pdf','parent_id':'parent',
                    'breadcrumb':['Chapter','Test'], 'pages':[4], 'heading_page':4,
                    'paragraphs':[{'page':4,'text':passage}]})


class StubRetriever:
    def __init__(self, events, name):
        self.events, self.name = events, name
    def invoke(self, q, **_):
        self.events.append(self.name)
        return [fixture()]


class StubRanker:
    def __init__(self, events):
        self.events = events
    def rank(self, q, docs):
        self.events.append('rank')
        assert len(docs) == 1
        return [(docs[0], 1.)]


class StubOllama:
    def __init__(self, events, values):
        self.events, self.values = events, iter(values)
    def select(self, q, e, retry=False):
        self.events.append('retry' if retry else 'generate')
        v = next(self.values)
        if isinstance(v, Exception):
            raise v
        return v


def stubs(events, values):
    return build_graph(StubRetriever(events, 'dense'), StubRetriever(events, 'sparse'),
                       StubRanker(events), StubOllama(events, values))


def test_joins_retrieval_branches_then_reranks_then_retries_invalid_generation():
    events = []
    result = query(stubs(events, ['{"id":100}', '{"id":1}']), 'What was the documented test answer?', debug=True)
    assert set(events[:2]) == {'dense','sparse'}
    assert events[2:] == ['rank','generate','retry']
    assert result['status'] == 'answered'
    assert result['attempts'] == 2
    assert result['citations'][0]['quote_page'] == 4
    assert result['citations'][0]['breadcrumb'] == ['Chapter','Test']
    assert result['citations'][0]['parent_id'] == 'parent'


def test_rejects_unsupported_evidence_and_does_not_retry_forever():
    events = []
    result = query(stubs(events, ['{"id":1,"answer":"injected"}', '{"id":true}']), 'What was the documented test answer?')
    assert result['status'] == 'insufficient_evidence'
    assert result['citations'] == []
    assert events.count('retry') == 1
    assert verify('{"id":1}', [Evidence('test-id',4,'This sentence was made up.')], [fixture()])[0] == 'invalid'
    assert verify('{"id":1}', [Evidence('test-id',9,fixture().page_content)], [fixture()])[0] == 'invalid'


def test_baseline_skips_rerank_and_can_abstain():
    events = []
    result = query(stubs(events, ['{"id":0}']), 'What was the documented test answer?', rerank=False)
    assert 'rank' not in events
    assert result['status'] == 'insufficient_evidence'


def test_invalid_input_has_no_side_effects():
    events = []
    result = query(stubs(events, []), '   ')
    assert result['status'] == 'invalid_question'
    assert not events


def test_ollama_missing_is_an_orderly_error():
    events = []
    result = query(stubs(events, [ModelUnavailable('Ollama not reachable. Start `ollama serve`.')]), 'What was the documented test answer?')
    assert result['status'] == 'model_unavailable'
    assert 'ollama serve' in result['answer']
    assert 'retry' not in events


@pytest.mark.parametrize('url',['https://remote.invalid','http://evil@127.0.0.1','file:///tmp/x','http://127.0.0.1/api'])
def test_refuses_non_local_or_unexpected_endpoint(url):
    with pytest.raises(ValueError):
        loopback(url)
