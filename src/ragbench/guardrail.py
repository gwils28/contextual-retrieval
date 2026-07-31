"""Sourced-numbers guardrail (L2, configs/l2_poc_protocol.yaml, pipeline.guardrail).

The client requires that no number is served without its source. Applied in order to an answer:

1. check      - the Block 3 grounding check (``generation.is_grounded``);
2. recite     - deterministic, no LLM: an operand not found in the chunk it cites, but found in
                another chunk of the context, is re-cited to the first such chunk;
3. regenerate - still failing: one new call to the same generator, told which operands are
                unsourced; its answer is re-cited and checked again;
4. refuse     - still failing: status ``unsourced_refusal``, no number is served.

The four variants of the protocol keep subsets of these steps: ``fixed`` (none), ``gate_refuse``
(1 + 4), ``gate_recite`` (1 + 2 + 4), ``gate_full`` (1 + 2 + 3 + 4). They are composed from one
generation pass: the regeneration is run once and reused.

Matching follows ``is_grounded`` exactly: a number literal is found in a chunk when its absolute
value is among the numbers written there; a table row label when it appears in the chunk
(case-insensitive).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from ragbench import generation as G
from ragbench import program as P

VARIANTS = ("fixed", "gate_refuse", "gate_recite", "gate_full")
UNSOURCED = "unsourced_refusal"

# Regeneration prompt versions, tried on the qwen development questions (protocol development:
# at most 4 versions, keep the best gate_full exec accuracy, ties -> the shorter prompt):
# v1: one line per unsourced operand ("100 cites no chunk"). exec 0.29, wrong 0.26.
# v2: names numbers found in no chunk and the FinQA constant to write (100 -> const_100).
#     exec 0.29, wrong 0.27: qwen kept the literal 100 in 8 of 9 such cases.
# v3: for 100, repeats that a percentage stops at the division. exec 0.29, wrong 0.34: nine more
#     answers served, all wrong; the gate had been refusing wrong answers.
# All three tie on exec accuracy: v1, the shortest, is FROZEN (results/development/README.md).
REGEN_PROMPT_VERSION = 1

REGEN_TEMPLATE = """Your answer uses numbers that are not in the chunk you cite:
{problems}
Answer the same question again, with JSON only and the same rules. Copy every number from the \
chunk where it is written, and cite that chunk. If the chunks do not contain a number you need, \
answer "insufficient_context"."""


def load_steps(raw: str) -> dict | None:
    """The answer JSON, or None when it is not an object with a ``steps`` list."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return None
    return data


def _is_number(arg: str) -> bool:
    return G.literal_value(arg) is not None


def found_in(arg: str, text: str, table_label: bool) -> bool:
    if table_label:
        return arg.lower() in text.lower()
    value = G.literal_value(arg)
    return value is not None and value in G.numbers_in(text)


def _sourced_args(step: dict):
    """(argument key, value, is a table row label) for every argument that needs a source."""
    table_op = step.get("op") in P.TABLE_OPS
    for key in ("arg1", "arg2"):
        value = str(step.get(key, "")).strip()
        if table_op:
            if key == "arg1":
                yield key, value, True
        elif _is_number(value):
            yield key, value, False


def recite(raw: str, texts: Sequence[str]) -> tuple[str, int]:
    """Re-cite each unsourced operand to the first context chunk that contains it.

    Returns the new answer JSON and the number of citations changed. Arguments found nowhere are
    left as they were (the check will fail on them).
    """
    data = load_steps(raw)
    if data is None:
        return raw, 0
    changed = 0
    for step in data["steps"]:
        if not isinstance(step, dict):
            continue
        for key, value, label in _sourced_args(step):
            chunk_key = f"{key}_chunk"
            try:
                cited = int(step.get(chunk_key, 0))
            except (TypeError, ValueError):
                cited = 0
            if 1 <= cited <= len(texts) and found_in(value, texts[cited - 1], label):
                continue
            for n, text in enumerate(texts, start=1):
                if found_in(value, text, label):
                    step[chunk_key] = n
                    changed += 1
                    break
    return (json.dumps(data) if changed else raw), changed


def problems(raw: str, texts: Sequence[str]) -> list[str]:
    """One feedback line per argument that is not found in the chunk it cites."""
    data = load_steps(raw)
    if data is None:
        return []
    out = []
    for step in data["steps"]:
        if not isinstance(step, dict):
            continue
        for key, value, label in _sourced_args(step):
            try:
                cited = int(step.get(f"{key}_chunk", 0))
            except (TypeError, ValueError):
                cited = 0
            if 1 <= cited <= len(texts) and found_in(value, texts[cited - 1], label):
                continue
            what = f'the row label "{value}"' if label else value
            out.append(f"- {what} is not in chunk {cited}" if cited else f"- {what} cites no chunk")
    return out


def regeneration_messages(messages: list[dict], raw: str, issues: list[str]) -> list[dict]:
    return messages + [
        {"role": "assistant", "content": raw},
        {"role": "user", "content": REGEN_TEMPLATE.format(problems="\n".join(issues))},
    ]


@dataclass
class Gate:
    """Everything the guardrail did for one question, and what each variant serves."""

    raw: str                      # first answer (the `fixed` generation)
    grounded: bool                # step 1 on the first answer
    recited_raw: str              # after step 2
    recited: int                  # citations changed by step 2
    recited_grounded: bool
    regen_raw: str | None = None  # step 3 output (None when not needed)
    regen_recited_raw: str | None = None
    regen_grounded: bool = False
    regen_usage: dict = field(default_factory=dict)

    def served(self, variant: str) -> tuple[str, str | None]:
        """(answer JSON served, refusal status or None) for a variant."""
        status = G.parse_answer(self.raw).status
        if variant == "fixed" or status != "answer":
            return self.raw, None
        if variant == "gate_refuse":
            return (self.raw, None) if self.grounded else ("", UNSOURCED)
        if self.recited_grounded:
            return self.recited_raw, None
        if variant == "gate_recite" or self.regen_recited_raw is None:
            return "", UNSOURCED
        regen_status = G.parse_answer(self.regen_recited_raw).status
        if regen_status == "insufficient_context":
            return self.regen_recited_raw, None  # the model's own refusal
        if regen_status == "answer" and self.regen_grounded:
            return self.regen_recited_raw, None
        return "", UNSOURCED


def needs_regeneration(raw: str, texts: Sequence[str]) -> tuple[str, int, bool]:
    """Steps 1-2: the re-cited answer, citations changed, and whether it is now grounded."""
    recited_raw, changed = recite(raw, texts)
    return recited_raw, changed, G.is_grounded(G.parse_answer(recited_raw), texts)


def run_gate(llm: G.ChatModel | None, messages: list[dict], raw: str, texts: Sequence[str]) -> Gate:
    """Apply steps 1-3 to a first answer. ``llm`` is called only when step 3 is needed."""
    answer = G.parse_answer(raw)
    gate = Gate(raw=raw, grounded=G.is_grounded(answer, texts), recited_raw=raw, recited=0,
                recited_grounded=False)
    if answer.status != "answer":
        return gate
    gate.recited_raw, gate.recited, gate.recited_grounded = needs_regeneration(raw, texts)
    if gate.recited_grounded or llm is None:
        return gate
    issues = problems(gate.recited_raw, texts) or ["- a number of the program has no source"]
    result = llm.chat(regeneration_messages(messages, gate.recited_raw, issues),
                      schema=G.ANSWER_SCHEMA)
    gate.regen_raw = result.message.get("content", "")
    gate.regen_recited_raw, _, gate.regen_grounded = needs_regeneration(gate.regen_raw, texts)
    gate.regen_usage = {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "llm_seconds": result.seconds,
        **{f"api_{k}": v for k, v in result.usage.items()},
    }
    return gate


def locate(value: str, page, table_label: bool = False) -> dict | None:
    """Where a served operand sits on its page (protocol: pipeline.citations).

    A number in a table cell -> its row label and column header; else the index of the first
    sentence (FinQA ``text_i`` order) that contains it. A row label -> its table row. None when
    the value is not found on the page (it was grounded in the LLM-written context only).
    """
    table = page.table
    if table_label:
        for row in table:
            if row and row[0].strip().lower() == value.strip().lower():
                return {"kind": "table_row", "row": row[0]}
        return None
    number = G.literal_value(value)
    if number is None:
        return None
    header = table[0] if table else ()
    for row in table[1:]:
        for j, cell in enumerate(row[1:], start=1):
            if number in G.numbers_in(cell):
                column = header[j] if j < len(header) else ""
                return {"kind": "table_cell", "row": row[0], "column": column}
    for k, sentence in enumerate(page.texts):
        if number in G.numbers_in(sentence):
            return {"kind": "sentence", "index": k}
    return None
