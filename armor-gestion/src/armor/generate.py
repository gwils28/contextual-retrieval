"""Generation, guardrail and cell citations (protocol ``generation`` and ``systems``).

    uv run --env-file .env python -m armor.generate run --role development --system fixed \
        --strategy naive [--limit N]
    uv run python -m armor.generate summary --role development

The generator (claude-sonnet-5-5, effort low) writes FinQA program steps; each copied number
cites the context chunk it comes from (Block 3 prompt v4, unchanged). The guardrail then runs
``gate_recite`` (ADR-0002): check that every number is written in its chunk, move a wrong
citation to the chunk that contains the number, otherwise refuse (``unsourced_refusal``). No
regeneration.

Cell citations: code resolves each served operand to the element of its chunk that contains it,
a table cell ``t:<tag>:<table>:<row>:<col>`` or a paragraph ``p:...`` (no LLM involved).

The generator reads each chunk under a header written from metadata (company, report), never
the LLM-written context prefix: a number is only grounded in text from the filing.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import re
import time
from functools import cache
from pathlib import Path

import numpy as np

from armor import agent as A
from armor import align, chunk, parse, questions, retrieve
from armor.corpus import PROJECT
from ragbench import generation as G
from ragbench import guardrail as GR
from ragbench import program as P

MODEL = "claude-sonnet-5-5"
EFFORT = "low"  # frozen in L2, reused (protocol generation.model)
PRICES = {"input": 2.0, "cache_write": 2.5, "cache_read": 0.10, "output": 10.0}  # USD / M
CAP_USD = 35.0  # protocol cost_control.api_cap_usd (Armor runs only)
SYSTEMS = ("fixed", "agentic")
VARIANT = "gate_recite"
RESULTS = PROJECT / "results"


def header(c: chunk.Chunk) -> str:
    ticker, year = c.filing.split("/")
    return f"[{chunk.COMPANIES.get(ticker, ticker)}, Form 10-K {year}]"


def reader_text(c: chunk.Chunk) -> str:
    return f"{header(c)}\n{c.text}"


@cache
def tables_of(tag: str) -> dict[str, list[list[str]]]:
    return {e["id"]: e["rows"] for e in parse.load_elements(tag) if e["kind"] == "table"}


@cache
def paragraphs_of(tag: str) -> dict[str, str]:
    return {e["id"]: e["text"] for e in parse.load_elements(tag) if e["kind"] == "paragraph"}


def chunk_tables(c: chunk.Chunk) -> list[str]:
    """Tables with a row in the chunk. Read from its units: naive chunks have no parent_table."""
    return list(dict.fromkeys(u.rsplit(":", 1)[0] for u in c.units if u.startswith("t:")))


def chunk_table(c: chunk.Chunk) -> tuple[tuple[str, ...], ...]:
    """Rows a FinQA table step can run on: the chunk's own rows first, then the other rows of
    its tables; () for text."""
    tables = tables_of(c.filing.replace("/", "_"))
    own = [u.rsplit(":", 1) for u in c.units if u.startswith("t:")]
    rows = [(t, int(r)) for t, r in own]
    rows += [(t, r) for t in chunk_tables(c) for r in range(len(tables[t]))]
    return tuple(tuple(tables[t][r]) for t, r in dict.fromkeys(rows))


def resolve(value: str, c: chunk.Chunk) -> str | None:
    """Element id holding an operand in chunk ``c``: table cell, table row (row label) or
    paragraph. None when the value is in none of the chunk's elements (header only)."""
    tag = c.filing.replace("/", "_")
    number = G.literal_value(value)
    for unit in c.units:
        if unit.startswith("t:"):
            table_id, row = unit.rsplit(":", 1)
            cells = tables_of(tag)[table_id][int(row)]
            if number is None:
                if cells and cells[0].strip().lower() == value.strip().lower():
                    return unit
                continue
            for col, cell in enumerate(cells):
                if col and number in G.numbers_in(cell):
                    return f"{unit}:{col}"
        elif number is not None and number in G.numbers_in(paragraphs_of(tag)[unit]):
            return unit
    return None


_THOUSANDS = re.compile(r"\d{1,3}(,\d{3})+(\.\d+)?%?")


def normalize(raw: str) -> str:
    """Drop thousands separators from the step arguments ("1,120" -> "1120"): a comma separates
    the arguments of a FinQA program, so such a number would be split in two."""
    try:
        data = json.loads(raw)
        steps = data["steps"]
        for step in steps:
            for key in ("arg1", "arg2"):
                if _THOUSANDS.fullmatch(step[key].strip()):
                    step[key] = step[key].replace(",", "").strip()
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return raw
    return json.dumps(data)


def citations(raw: str, context: list[int], chunks: list[chunk.Chunk]) -> list[dict]:
    answer = G.parse_answer(raw)
    out = []
    for value, label in answer.operands:
        element = resolve(value, chunks[context[label - 1]]) if 1 <= label <= len(context) else None
        out.append({"value": value, "chunk": label, "element": element})
    return out


def score(raw: str, refusal: str | None, context, chunks, gold: str) -> dict:
    """Score the served answer with the relative numeric rule (protocol metrics_generation)."""
    if refusal:
        return {
            "status": refusal,
            "answered": False,
            "program_valid": False,
            "value": None,
            "correct": False,
            "unsourced_served": False,
            "wrong_answer": False,
        }
    texts = [reader_text(chunks[i]) for i in context]
    answer = G.parse_answer(raw)
    scored = G.score_answer(answer, texts, [chunk_table(chunks[i]) for i in context], gold)
    answered = answer.status == "answer"
    correct = answered and scored.program_valid and P.answers_match_relative(scored.value, gold)
    return {
        "status": answer.status,
        "answered": answered,
        "program_valid": scored.program_valid,
        "value": scored.value,
        "correct": bool(correct),
        "unsourced_served": answered and not G.is_grounded(answer, texts),
        "wrong_answer": answered and scored.program_valid and not correct,
    }


def answer_row(llm, question: str, gold: str, context: list[int], chunks) -> dict:
    messages = G.answer_messages(question, [reader_text(chunks[i]) for i in context])
    result = llm.chat(messages, schema=G.ANSWER_SCHEMA)
    raw = result.message.get("content", "")
    row = {"context": context, "raw": raw, **evaluate(raw, gold, context, chunks)}
    return {**row, "generator_seconds": result.seconds}


def evaluate(raw: str, gold: str, context: list[int], chunks) -> dict:
    """Guardrail, scores and citations of one raw model answer (no model call)."""
    raw = normalize(raw)
    gate = GR.run_gate(None, [], raw, [reader_text(chunks[i]) for i in context])
    served, refusal = gate.served(VARIANT)
    return {
        "gate": dataclasses.asdict(gate),
        "served": served,
        "refusal": refusal,
        "first": score(raw, None, context, chunks, gold),
        **score(served, refusal, context, chunks, gold),
        "citations": citations(served, context, chunks) if not refusal else [],
    }


def run_dir(role: str, strategy: str) -> Path:
    return RESULTS / role / "generation" / strategy


def spent_usd() -> float:
    total = 0.0
    for path in RESULTS.glob("*/generation/*/*.jsonl"):
        total += sum(json.loads(line).get("usd", 0.0) for line in path.open())
    return total


def toolbox(retriever: retrieve.Retriever, chunks: list[chunk.Chunk]) -> A.ToolBox:
    by_table: dict[str, list[int]] = {}
    for pos, c in enumerate(chunks):
        for table in chunk_tables(c):
            by_table.setdefault(table, []).append(pos)

    def table_chunks(i: int) -> list[int]:
        found = {p for table in chunk_tables(chunks[i]) for p in by_table[table]}
        return sorted(found) or [i]

    return A.ToolBox(
        texts=[reader_text(c) for c in chunks],
        table_chunks=table_chunks,
        keyword=lambda q, k: retriever.bm25(q, k, None),
        semantic=lambda q, k: retriever.dense(q, k, None),
    )


def cmd_run(args: argparse.Namespace) -> None:
    from ragbench.claude import AnthropicChat, usd

    gold = {r["qid"]: r for r in (json.loads(x) for x in align.GOLD.read_text().splitlines())}
    flag = "generation_dev" if args.role == "development" else None
    selected = questions.load(args.role, flag)[: args.limit]
    qids = [q["qid"] for q in selected]
    gold_types = {q["qid"]: q["gold_type"] for q in selected}
    rankings = {
        r["qid"]: r
        for r in map(
            json.loads, gzip.open(retrieve.run_path(args.role, args.strategy, "pooled"), "rt")
        )
    }
    chunks = chunk.load_chunks(args.strategy)
    out_dir = run_dir(args.role, args.strategy)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.system}.jsonl"
    done = {json.loads(x)["qid"] for x in out.open()} if out.exists() else set()
    llm = AnthropicChat(MODEL, effort=EFFORT, log=[])
    box = None
    if args.system == "agentic":
        embedder, reranker = retrieve.load_models()
        box = toolbox(retrieve.Retriever(args.strategy, embedder, reranker), chunks)
    log_path = out_dir / f"{args.system}_api_log.jsonl.gz"
    todo = [q for q in qids if q not in done]
    with out.open("a") as f:
        for n, qid in enumerate(todo, 1):
            if spent_usd() >= CAP_USD:
                raise SystemExit(f"API cap reached ({CAP_USD} USD): stopped before {qid}")
            g, ranking = gold[qid], rankings[qid]
            question = retrieve.query_text(g["question"], g["filing"])
            llm.tag = qid
            t0 = time.perf_counter()
            context, trace = ranking["reranked"], {}
            if args.system == "agentic":
                state = A.gather(llm, box, question, context)
                context = state["pool"]
                trace = {k: state[k] for k in ("stop", "tool_calls", "trace", "llm_calls")}
                trace["agent_prompt_version"] = A.AGENT_PROMPT_VERSION
            row = {
                "qid": qid,
                "system": args.system,
                "strategy": args.strategy,
                "gold_type": gold_types[qid],
                "gold": g["answer"],
            }
            row.update(answer_row(llm, question, g["answer"], context, chunks))
            gold_sets = [set(s) for s in ranking["gold"]]
            row["pass_all_ctx"] = int(all(s & set(context) for s in gold_sets))
            row.update(trace)
            row["prompt_version"] = G.PROMPT_VERSION
            row["generation_s"] = time.perf_counter() - t0
            row["retrieval_s"] = ranking["seconds"]["total"]
            row["api"] = llm.take_totals()
            row["usd"] = usd(row["api"], PRICES)
            with gzip.open(log_path, "at") as log:
                for entry in llm.log:
                    log.write(json.dumps(entry) + "\n")
            llm.log.clear()
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(
                f"{n}/{len(todo)} {qid} {row['status']} correct={row['correct']} "
                f"usd={row['usd']:.4f} total={spent_usd():.2f}",
                flush=True,
            )


def cmd_rescore(args: argparse.Namespace) -> None:
    """Rerun the guardrail, the scores and the citations on the stored answers (no API call)."""
    chunks = chunk.load_chunks(args.strategy)
    for path in sorted(run_dir(args.role, args.strategy).glob("*.jsonl")):
        rows = [json.loads(x) for x in path.open()]
        before = sum(r["correct"] for r in rows)
        for r in rows:
            r.update(evaluate(r["raw"], r["gold"], r["context"], chunks))
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{path.stem}: {before} -> {sum(r['correct'] for r in rows)} correct / {len(rows)}")


def summarize(rows: list[dict]) -> dict[str, float]:
    def mean(key):
        return float(np.mean([bool(r[key]) for r in rows]))

    table_ops = [c for r in rows for c in r["citations"] if c["element"] is not None]
    cells = [c for c in table_ops if c["element"].startswith("t:") and c["element"].count(":") == 4]
    tables = [c for c in table_ops if c["element"].startswith("t:")]
    return {
        "n": len(rows),
        "exec_accuracy": mean("correct"),
        "answer_rate": mean("answered"),
        "wrong_answer_rate": mean("wrong_answer"),
        "unsourced_served_rate": mean("unsourced_served"),
        "unsourced_refusals": float(sum(r["refusal"] == GR.UNSOURCED for r in rows)),
        "insufficient_context": float(sum(r["status"] == "insufficient_context" for r in rows)),
        "first_answer_unsourced": float(np.mean([r["first"]["unsourced_served"] for r in rows])),
        "cell_citation_rate": len(cells) / len(tables) if tables else float("nan"),
        "operands_resolved": len(table_ops) / max(1, sum(len(r["citations"]) for r in rows)),
        "pass_all_ctx": mean("pass_all_ctx"),
        "usd_per_1000": 1000 * float(np.mean([r["usd"] for r in rows])),
        "generation_p95_s": float(np.percentile([r["generation_s"] for r in rows], 95)),
    }


def cmd_summary(args: argparse.Namespace) -> None:
    lines, head = [], None
    for path in sorted((RESULTS / args.role / "generation").glob("*/*.jsonl")):
        rows = [json.loads(x) for x in path.open()]
        m = summarize(rows)
        head = head or "strategy,system," + ",".join(m)
        lines.append(f"{path.parent.name},{path.stem}," + ",".join(f"{v:.3f}" for v in m.values()))
    out = RESULTS / args.role / "generation" / "summary.csv"
    out.write_text("\n".join([head, *lines]) + "\n")
    print(out.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.generate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--role", required=True, choices=["development", "evaluation"])
    r.add_argument("--system", required=True, choices=SYSTEMS)
    r.add_argument("--strategy", required=True, choices=chunk.STRATEGIES)
    r.add_argument("--limit", type=int)
    r.set_defaults(func=cmd_run)
    c = sub.add_parser("rescore")
    c.add_argument("--role", required=True, choices=["development", "evaluation"])
    c.add_argument("--strategy", required=True, choices=chunk.STRATEGIES)
    c.set_defaults(func=cmd_rescore)
    s = sub.add_parser("summary")
    s.add_argument("--role", required=True, choices=["development", "evaluation"])
    s.set_defaults(func=cmd_summary)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
