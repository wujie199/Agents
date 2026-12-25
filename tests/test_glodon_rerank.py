"""云端 rerank 解析与失败回退。"""

from knowledge.rag.components.rerank.fallback import FallbackReranker
from knowledge.rag.components.rerank.glodon import parse_glodon_rerank_response


def test_parse_ranked_items_without_score():
    payload = {
        "code": "200",
        "data": [
            {"index": 1, "text": "相关"},
            {"index": 0, "text": "无关"},
        ],
    }
    out = parse_glodon_rerank_response(payload, ["无关", "相关"], top_n=2)
    assert [item["index"] for item in out] == [1, 0]
    assert out[0]["score"] > out[1]["score"]
    assert out[1]["score"] > 0.4


def test_parse_items_with_score():
    payload = {
        "data": [
            {"index": 0, "score": 0.12},
            {"index": 1, "score": 0.91},
        ]
    }
    out = parse_glodon_rerank_response(payload, ["a", "b"], top_n=1)
    assert out == [{"index": 1, "score": 0.91}]


class _Boom:
    def rerank(self, query, documents, top_n=5):
        raise RuntimeError("cloud down")


class _Local:
    def rerank(self, query, documents, top_n=5):
        return [{"index": 0, "score": 0.88}]


def test_fallback_reranker_switches_immediately():
    port = FallbackReranker(_Boom(), lambda: _Local())
    out = port.rerank("q", ["doc"], top_n=1)
    assert out == [{"index": 0, "score": 0.88}]
