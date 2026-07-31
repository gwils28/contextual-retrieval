"""AnthropicChat with a fake client: no network, no API key."""

import json

import pytest

from ragbench import agent as A
from ragbench import claude as C
from ragbench import generation as G


class FakeResponse:
    def __init__(self, raw):
        self.raw = raw

    def to_dict(self):
        return self.raw


class FakeClient:
    """Returns queued responses and records the requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **params):
        self.requests.append(json.loads(json.dumps(params)))
        return FakeResponse(self.responses.pop(0))


def response(blocks, stop="end_turn", **usage):
    base = {"input_tokens": 100, "output_tokens": 20, "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0}
    base.update(usage)
    return {"content": blocks, "stop_reason": stop, "usage": base}


def test_strict_schema_closes_every_object():
    schema = C.strict_schema(G.ANSWER_SCHEMA)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["steps"]["items"]["additionalProperties"] is False
    assert "additionalProperties" not in G.ANSWER_SCHEMA  # original untouched


def test_answer_call_uses_structured_output_and_no_cache():
    answer = '{"status": "insufficient_context", "steps": []}'
    client = FakeClient([response([{"type": "thinking", "thinking": "", "signature": "s"},
                                   {"type": "text", "text": answer}])])
    llm = C.AnthropicChat(client=client, effort="low", log=[])
    result = llm.chat(G.answer_messages("Q?", ["chunk"]), schema=G.ANSWER_SCHEMA)
    req = client.requests[0]
    assert req["system"] == G.SYSTEM_PROMPT
    assert req["messages"][0]["role"] == "user"
    assert req["output_config"]["effort"] == "low"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert "cache_control" not in req and "temperature" not in req
    assert G.parse_answer(result.message["content"]).status == "insufficient_context"
    assert (result.prompt_tokens, result.completion_tokens) == (100, 20)
    assert len(llm.log) == 1
    totals = llm.take_totals()
    assert totals["calls"] == 1 and totals["input_tokens"] == 100 and totals["output_tokens"] == 20
    assert llm.take_totals() == {}


def test_tool_loop_round_trip_keeps_thinking_and_matches_ids():
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "tu_1", "name": "keyword_search", "input": {"query": "revenue"}},
        {"type": "tool_use", "id": "tu_2", "name": "chunk_read", "input": {"chunk_id": "c3"}},
    ]
    client = FakeClient([response(blocks, stop="tool_use"),
                         response([{"type": "text", "text": "DONE"}])])
    llm = C.AnthropicChat(client=client)
    msgs = [{"role": "system", "content": A.AGENT_PROMPT}, {"role": "user", "content": "Q"}]
    first = llm.chat(msgs, tools=A.TOOL_SPECS)
    assert [c["function"]["name"] for c in first.message["tool_calls"]] == [
        "keyword_search", "chunk_read"]
    msgs += [first.message, {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}]
    second = llm.chat(msgs, tools=A.TOOL_SPECS)
    req = client.requests[1]
    assert req["cache_control"] == {"type": "ephemeral"}
    assert req["tool_choice"] == {"type": "auto"}
    assert req["messages"][1] == {"role": "assistant", "content": blocks}  # sent back unchanged
    results = req["messages"][2]["content"]
    assert [(b["tool_use_id"], b["content"]) for b in results] == [("tu_1", "r1"), ("tu_2", "r2")]
    assert second.message["content"] == "DONE" and "tool_calls" not in second.message


def test_refusal_yields_no_answer():
    client = FakeClient([response([{"type": "text", "text": "partial"}], stop="refusal")])
    result = C.AnthropicChat(client=client).chat([{"role": "user", "content": "Q"}])
    assert result.message["content"] == ""
    assert result.usage["stop_reason"] == "refusal"
    assert G.parse_answer(result.message["content"]).status == "invalid"


def test_tool_result_without_call_is_an_error():
    with pytest.raises(ValueError):
        C.to_anthropic([{"role": "user", "content": "Q"}, {"role": "tool", "content": "x"}])


def test_usd_counts_every_token_kind():
    prices = {"input": 2.0, "cache_write": 2.5, "cache_read": 0.1, "output": 10.0}
    usage = {"input_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000,
             "cache_read_input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert C.usd(usage, prices) == pytest.approx(14.6)


def test_unknown_effort_is_rejected():
    with pytest.raises(ValueError):
        C.AnthropicChat(effort="max")
