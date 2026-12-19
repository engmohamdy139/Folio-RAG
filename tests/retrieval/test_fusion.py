from langchain_core.documents import Document
import pytest

from ragbook.retrieval.search import rrf


def doc(id):
    return Document(id=id, page_content=id)


def test_rrf_rewards_both_sources_deduplicates_and_handles_empty():
    a,b,c = map(doc,'abc')
    assert [x.id for x in rrf([a,b,b],[c,b])] == ['b','a','c']
    assert rrf([],[]) == []
    assert rrf([a,b],[b,a]) == [a,b]


def test_rrf_honors_rank():
    a,b,c = map(doc,'abc')
    assert rrf([a,c], [b,c], k=1) == [c,a,b]
    with pytest.raises(ValueError):
        rrf([a], k=0)
