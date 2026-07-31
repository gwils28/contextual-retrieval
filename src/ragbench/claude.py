"""Claude API generator, behind the same ``ChatModel`` interface as ``OllamaChat``.

The rest of the package speaks the Ollama message format (``tool_calls`` on assistant messages,
``{"role": "tool"}`` results without ids). This module translates it to the Messages API and
back, so the Block 3 generator and agent run unchanged on either backend (l2-poc-v2,
generators.prompts).

Settings frozen by the protocol: adaptive thinking (it cannot be disabled on
claude-sonnet-5-5), an effort level, no temperature, structured output through
``output_config.format``, tools with ``tool_choice`` auto. No server-side fallback model: a
refusal is recorded as such, so every answer comes from the model under test. Prompt caching is
used only for tool loops, where the conversation prefix is re-read at every turn; a one-shot
call would pay the cache write for nothing.

Every request and response can be logged (``log``): API outputs are not bit-reproducible, so the
stored responses are the record and the report never calls the API.
"""

from __future__ import annotations

import copy
import time
from typing import Any

from ragbench.generation import ChatResult

DEFAULT_MODEL = "claude-sonnet-5-5"
EFFORTS = ("low", "medium")  # the two levels compared on the development questions
MAX_TOKENS = 16000  # thinking + answer; non-streaming requests stay under the SDK timeout


def strict_schema(schema: dict) -> dict:
    """Copy of a JSON schema with ``additionalProperties: false`` on every object (required by
    structured outputs)."""
    out = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node.setdefault("additionalProperties", False)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(out)
    return out


def to_anthropic_tool(spec: dict) -> dict:
    """Ollama/OpenAI function spec -> Messages API tool."""
    fn = spec["function"]
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
    }


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """Split the system prompt and convert the conversation.

    An assistant message produced by ``AnthropicChat`` carries its original content blocks
    (thinking included) under ``_anthropic_content``; they are sent back unchanged. Tool results
    are matched, in order, to the tool calls of the preceding assistant message, and grouped in
    one user message.
    """
    system_parts: list[str] = []
    out: list[dict] = []
    pending_ids: list[str] = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            system_parts.append(msg["content"])
        elif role == "user":
            out.append({"role": "user", "content": msg["content"]})
        elif role == "assistant":
            blocks = msg.get("_anthropic_content")
            if blocks is None:
                blocks = [{"type": "text", "text": msg.get("content") or ""}]
            out.append({"role": "assistant", "content": blocks})
            pending_ids = [b["id"] for b in blocks if b.get("type") == "tool_use"]
        elif role == "tool":
            if not pending_ids:
                raise ValueError("tool result without a pending tool call")
            block = {
                "type": "tool_result",
                "tool_use_id": pending_ids.pop(0),
                "content": msg["content"],
            }
            last = out[-1] if out else None
            if last and last["role"] == "user" and isinstance(last["content"], list) and all(
                b.get("type") == "tool_result" for b in last["content"]
            ):
                last["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        else:
            raise ValueError(f"unknown role {role!r}")
    return "\n\n".join(system_parts), out


def from_anthropic(blocks: list[dict]) -> dict:
    """Content blocks -> Ollama-style assistant message (text, tool_calls), originals kept."""
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    message: dict = {"role": "assistant", "content": text, "_anthropic_content": blocks}
    calls = [
        {"id": b["id"], "function": {"name": b["name"], "arguments": b.get("input") or {}}}
        for b in blocks
        if b.get("type") == "tool_use"
    ]
    if calls:
        message["tool_calls"] = calls
    return message


def usd(usage: dict, prices: dict) -> float:
    """Cost of one call from its usage, with prices in USD per million tokens."""
    return (
        usage.get("input_tokens", 0) * prices["input"]
        + usage.get("cache_creation_input_tokens", 0) * prices["cache_write"]
        + usage.get("cache_read_input_tokens", 0) * prices["cache_read"]
        + usage.get("output_tokens", 0) * prices["output"]
    ) / 1e6


class AnthropicChat:
    """``ChatModel`` over the Claude Messages API."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        max_tokens: int = MAX_TOKENS,
        client: Any = None,
        log: list | None = None,
    ):
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}")
        self.name = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = client
        self.log = log
        self.tag = ""  # e.g. the question id, written with each logged call
        self.totals: dict[str, float] = {}

    def take_totals(self) -> dict[str, float]:
        """Usage summed since the last call (calls, tokens by kind, seconds), then reset."""
        totals, self.totals = self.totals, {}
        return totals

    @property
    def client(self):
        if self._client is None:
            import anthropic

            # Credentials come from the environment (ANTHROPIC_API_KEY, loaded from .env by the
            # caller); the key is never read or printed here.
            self._client = anthropic.Anthropic(max_retries=5)
        return self._client

    def request(self, messages: list[dict], tools=None, schema=None) -> dict:
        system, msgs = to_anthropic(messages)
        params: dict = {
            "model": self.name,
            "max_tokens": self.max_tokens,
            "messages": msgs,
            "output_config": {"effort": self.effort},
        }
        if system:
            params["system"] = system
        if schema:
            params["output_config"]["format"] = {
                "type": "json_schema",
                "schema": strict_schema(schema),
            }
        if tools:
            params["tools"] = [to_anthropic_tool(t) for t in tools]
            params["tool_choice"] = {"type": "auto"}
            params["cache_control"] = {"type": "ephemeral"}
        return params

    def chat(self, messages, tools=None, schema=None) -> ChatResult:
        params = self.request(messages, tools, schema)
        t0 = time.perf_counter()
        response = self.client.messages.create(**params)
        seconds = time.perf_counter() - t0
        raw = response.to_dict()
        blocks = raw.get("content", [])
        usage = {
            k: raw.get("usage", {}).get(k) or 0
            for k in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "output_tokens",
            )
        }
        usage["stop_reason"] = raw.get("stop_reason")
        message = from_anthropic(blocks)
        if raw.get("stop_reason") in ("refusal", "max_tokens"):
            # No usable answer: parse_answer turns empty content into status "invalid".
            message["content"] = ""
            message.pop("tool_calls", None)
        if self.log is not None:
            self.log.append({"tag": self.tag, "request": params, "response": raw,
                             "seconds": seconds})
        for key, value in usage.items():
            if isinstance(value, int):
                self.totals[key] = self.totals.get(key, 0) + value
        self.totals["calls"] = self.totals.get("calls", 0) + 1
        self.totals["seconds"] = self.totals.get("seconds", 0.0) + seconds
        prompt = (
            usage["input_tokens"]
            + usage["cache_creation_input_tokens"]
            + usage["cache_read_input_tokens"]
        )
        return ChatResult(message, prompt, usage["output_tokens"], seconds, usage)
