import json

from armor import chunk, generate, reranker_service, retrieve, service
from fastapi.testclient import TestClient

from ragbench.generation import ChatResult

TABLES = {"t:X_2008:0": [["In millions", "2008", "2007"], ["Revenue", "$ 4,273", "6,392"]]}


class FakeRetriever:
    def rank(self, query, filing=None):
        return retrieve.Ranking(
            [0], [0], [0], [0], [3.5], {"dense": 0.01, "bm25": 0.01, "rerank": 0.1, "total": 0.12}
        )


class FakeLLM:
    def __init__(self, steps):
        self.content = json.dumps({"status": "answer", "steps": steps})

    def chat(self, messages, tools=None, schema=None):
        return ChatResult(
            {"role": "assistant", "content": self.content},
            10,
            5,
            0.2,
            {"input_tokens": 10, "output_tokens": 5},
        )

    def take_totals(self):
        return {"input_tokens": 10, "output_tokens": 5}


def client(monkeypatch, steps, tmp_path):
    monkeypatch.setattr(generate, "tables_of", lambda tag: TABLES)
    monkeypatch.setattr(generate, "paragraphs_of", lambda tag: {})
    monkeypatch.setattr(service, "REQUEST_LOG", tmp_path / "requests.jsonl")
    chunks = [
        chunk.Chunk(
            "a",
            "X/2008",
            3,
            "",
            "table",
            "Revenue | 2008: $ 4,273 | 2007: 6,392",
            ["t:X_2008:0:1"],
            "t:X_2008:0",
        )
    ]
    service.STATE.update(chunks=chunks, retriever=FakeRetriever(), llm=FakeLLM(steps), box=None)
    return TestClient(service.app)


def test_ask_serves_sourced_answer_with_cells(monkeypatch, tmp_path):
    steps = [{"op": "subtract", "arg1": "4273", "arg1_chunk": 1, "arg2": "6392", "arg2_chunk": 1}]
    with client(monkeypatch, steps, tmp_path) as c:
        body = c.post("/ask", json={"question": "change?", "company": "X"}).json()
        assert body["status"] == "answer" and body["value"] == -2119
        src = body["sources"][0]
        assert src["element"] == "t:X_2008:0:1:1" and src["row"] == "Revenue"
        assert src["column"] == "2008" and src["page"] == 3
        metrics = c.get("/metrics").text
        assert 'armor_guardrail_outcome_total{outcome="answer"} 1.0' in metrics
        assert "armor_grounding_violations_total 0.0" in metrics
    assert (tmp_path / "requests.jsonl").read_text().count("\n") == 1


def test_ask_refuses_unsourced_number(monkeypatch, tmp_path):
    steps = [{"op": "subtract", "arg1": "9999", "arg1_chunk": 1, "arg2": "6392", "arg2_chunk": 1}]
    with client(monkeypatch, steps, tmp_path) as c:
        body = c.post("/ask", json={"question": "change?"}).json()
        assert body["status"] == "unsourced_refusal" and body["value"] is None
        assert body["sources"] == []
        assert c.post("/ask", json={"question": " "}).status_code == 422


def test_reranker_service(monkeypatch):
    class Fake:
        def predict(self, pairs, batch_size=32, show_progress_bar=False):
            return [len(p) for _, p in pairs]

    monkeypatch.setitem(reranker_service.MODEL, "m", Fake())
    c = TestClient(reranker_service.app)
    assert c.post("/rerank", json={"pairs": [["q", "ab"], ["q", "abcd"]]}).json()["scores"] == [
        2.0,
        4.0,
    ]
