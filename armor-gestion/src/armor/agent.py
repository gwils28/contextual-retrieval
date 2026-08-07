"""Agentic retrieval for Armor (protocol ``agent``), built with LangGraph.

Same shape as the Block 3 agent (``ragbench.agent``): the agent does not answer, it completes
the evidence pool that the generator then answers from. Differences, set by the protocol:

- it starts from the fixed pipeline's top-20 (hybrid + reranker);
- three tools: ``keyword_search`` (OpenSearch BM25), ``semantic_search`` (pgvector) and
  ``table_read`` (a chunk in full, or the whole table it belongs to, header included);
- after 6 tool calls it stops and the generator answers from what was read, or refuses
  (``insufficient_context``): an exhausted budget does not force a refusal.

    START -> agent --(tool calls)--> tools --(calls left)--> agent
                   \\--(no tool call: DONE)--> END   \\--(6 calls)--> END
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

MAX_TOOL_CALLS = 6
SEARCH_K = 10
SNIPPET_CHARS = 300
AGENT_PROMPT_VERSION = 1

AGENT_PROMPT = """You gather evidence to answer a question about a company's annual report \
(Form 10-K). You do not answer the question yourself: another model will compute the answer \
from the chunks you collect.

The chunks found by a search engine are shown below, each with its id. Check whether they \
contain EVERY number the question needs (each year, each line item, the right company and \
report). If something is missing, use the tools:
- keyword_search: exact terms (a line item, a year, a table title);
- semantic_search: a description in other words;
- table_read: read a chunk in full; when it comes from a table, read the whole table (all its \
rows, with the column headers). Search results only show the beginning of each chunk.
Only chunks shown below or read with table_read are passed on.

You have at most 6 tool calls. When the evidence is complete, or cannot be found, reply with \
the single word DONE and no tool call."""

AGENT_USER = """Question: {question}

Chunks found by the search engine:
{chunks}"""

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {arg: {"type": "string", "description": arg_doc}},
                "required": [arg],
            },
        },
    }
    for name, description, arg, arg_doc in [
        (
            "keyword_search",
            "Keyword (BM25) search over all report chunks (every company and year). Returns 10 "
            "chunk ids with the beginning of each chunk.",
            "query",
            "exact terms to look for",
        ),
        (
            "semantic_search",
            "Semantic (embedding) search over all report chunks (every company and year). "
            "Returns 10 chunk ids with the beginning of each chunk.",
            "query",
            "what the chunk talks about",
        ),
        (
            "table_read",
            "Read one chunk in full and pass it on as evidence; if the chunk is part of a table, "
            "read and pass on every chunk of that table.",
            "chunk_id",
            "a chunk id such as c1234",
        ),
    ]
]


def chunk_label(i: int) -> str:
    return f"c{i}"


def parse_label(label: str) -> int | None:
    label = str(label).strip().strip("[]<>'\"")
    digits = label[1:] if label[:1] in "cC" else label
    return int(digits) if digits.isdigit() else None


@dataclass
class ToolBox:
    texts: Sequence[str]  # what the agent and the generator read (header + chunk text)
    table_chunks: Callable[[int], list[int]]  # chunk -> chunks of its table (or itself)
    keyword: Callable[[str, int], list[int]]
    semantic: Callable[[str, int], list[int]]


class AgentState(TypedDict):
    messages: list[dict]
    pool: list[int]
    tool_calls: int
    trace: list[dict]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    llm_seconds: float
    stop: str  # "" while running, then "done" or "tool_budget"


def format_pool(texts: Sequence[str], ids: Sequence[int]) -> str:
    return "\n".join(f'<chunk id="{chunk_label(i)}">\n{texts[i]}\n</chunk>' for i in ids)


def run_tool(box: ToolBox, name: str, args: dict, pool: list[int]) -> tuple[str, list, list]:
    """(tool message, result ids, ids added to the pool)."""
    if name in ("keyword_search", "semantic_search"):
        search = box.keyword if name == "keyword_search" else box.semantic
        hits = search(str(args.get("query", "")), SEARCH_K)
        lines = [f"{chunk_label(i)}: {box.texts[i][:SNIPPET_CHARS]}..." for i in hits]
        return "\n".join(lines) or "no result", hits, []
    if name == "table_read":
        idx = parse_label(args.get("chunk_id", ""))
        if idx is None or not 0 <= idx < len(box.texts):
            return f"unknown chunk id {args.get('chunk_id')!r}", [], []
        ids = box.table_chunks(idx)
        return format_pool(box.texts, ids), ids, [i for i in ids if i not in pool]
    return f"unknown tool {name!r}", [], []


def build_graph(llm, box: ToolBox):
    def agent(state: AgentState) -> dict:
        result = llm.chat(state["messages"], tools=TOOL_SPECS)
        return {
            "messages": state["messages"] + [result.message],
            "llm_calls": state["llm_calls"] + 1,
            "prompt_tokens": state["prompt_tokens"] + result.prompt_tokens,
            "completion_tokens": state["completion_tokens"] + result.completion_tokens,
            "llm_seconds": state["llm_seconds"] + result.seconds,
            "stop": "" if result.message.get("tool_calls") else "done",
        }

    def tools(state: AgentState) -> dict:
        messages, pool, trace = list(state["messages"]), list(state["pool"]), list(state["trace"])
        calls = state["tool_calls"]
        for call in messages[-1].get("tool_calls", []):
            if calls >= MAX_TOOL_CALLS:
                # every tool call of the last turn gets a result, as the API requires
                messages.append({"role": "tool", "content": "tool budget exhausted"})
                continue
            calls += 1
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            content, results, added = run_tool(box, name, args, pool)
            pool += added
            trace.append({"tool": name, "args": args, "results": results, "added": added})
            messages.append({"role": "tool", "content": content})
        return {
            "messages": messages,
            "pool": pool,
            "tool_calls": calls,
            "trace": trace,
            "stop": "tool_budget" if calls >= MAX_TOOL_CALLS else "",
        }

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", lambda s: END if s["stop"] else "tools")
    graph.add_conditional_edges("tools", lambda s: END if s["stop"] else "agent")
    return graph.compile()


def gather(llm, box: ToolBox, question: str, initial: Sequence[int]) -> AgentState:
    initial = list(initial)
    state: AgentState = {
        "messages": [
            {"role": "system", "content": AGENT_PROMPT},
            {
                "role": "user",
                "content": AGENT_USER.format(
                    question=question, chunks=format_pool(box.texts, initial)
                ),
            },
        ],
        "pool": initial,
        "tool_calls": 0,
        "trace": [],
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "llm_seconds": 0.0,
        "stop": "",
    }
    return build_graph(llm, box).invoke(state, {"recursion_limit": 4 * MAX_TOOL_CALLS + 4})
