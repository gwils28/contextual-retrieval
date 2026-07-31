"""L2 runner: the sourced-numbers guardrail with two generators, and fixed vs agentic with the API
generator. Implements configs/l2_poc_protocol.yaml (l2-poc-v2).

python -m ragbench.l2 questions                       # draw the 100 evaluation questions (seed 0)
python -m ragbench.l2 retrieve --role evaluation      # fixed top-10 (GPU); development reuses B3
python -m ragbench.l2 generate --generator qwen --role development           # needs Ollama
python -m ragbench.l2 generate --generator sonnet --effort low --role development --limit 10
python -m ragbench.l2 generate --generator sonnet --effort low --system agentic --role development
python -m ragbench.l2 cost                            # API spend so far and projection
python -m ragbench.l2 summary --role development      # quick tables, no CI (development only)
python -m ragbench.l2 report --role evaluation        # protocol tables: CI, paired tests, SLOs

Every API call is logged (request and response, gzipped jsonl) next to the rows it produced.
``summary`` and ``report`` read the stored rows and never call a model.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gzip
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from ragbench import b3, finqa
from ragbench import evaluation as ev
from ragbench import generation as G
from ragbench import guardrail as GR
from ragbench import program as P
from ragbench.audit import audited_sample, gold_type

if TYPE_CHECKING:
    import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "configs" / "l2_poc_protocol.yaml"
QUESTIONS = ROOT / "configs" / "l2_questions.csv"
RESULTS = ROOT / "deliverable-2-armor-gestion" / "results"

N_QUESTIONS = 100
SEED = 0
GENERATORS = ("qwen", "sonnet")
SYSTEMS = ("fixed", "agentic")
SONNET_MODEL = "claude-sonnet-5-5"
# USD per million tokens. Sonnet: protocol metrics.cost.usd + amendment A1. Qwen: Block 3 table.
SONNET_PRICES = {"input": 2.0, "cache_write": 2.5, "cache_read": 0.10, "output": 10.0}
CAP_USD = 45.0  # protocol cost_control.cap_usd: development + evaluation, both studies
EFFORT_GAIN_POINTS = 5  # protocol development.effort


# --- Questions and retrieval ----------------------------------------------------------------


def draw_questions(questions: list[finqa.Question], excluded: set[str]) -> list[finqa.Question]:
    """100 new test questions, disjoint from Block 3, stratified by gold type (seed 0)."""
    return audited_sample([q for q in questions if q.qid not in excluded], N_QUESTIONS, SEED)


def cmd_questions(_: argparse.Namespace) -> None:
    if QUESTIONS.exists():
        raise SystemExit(f"{QUESTIONS} exists: the evaluation list is drawn once")
    _, questions = finqa.load(b3.RAW / "test.json")
    excluded = {qid for qids in b3.load_questions().values() for qid in qids}
    drawn = draw_questions(questions, excluded)
    with QUESTIONS.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "role", "gold_type", "page_id"])
        for q in drawn:
            w.writerow([q.qid, "evaluation", gold_type(q), q.page_id])
    print(f"wrote {QUESTIONS}: {len(drawn)} questions, none in Block 3 ({len(excluded)} excluded)")


def question_ids(role: str) -> list[str]:
    if role == "development":  # protocol data.development: the Block 3 development questions
        return b3.load_questions()["development"]
    with QUESTIONS.open() as f:
        return [row["qid"] for row in csv.DictReader(f)]


def retrieval_path(role: str) -> Path:
    if role == "development":
        return b3.role_dir("development") / "retrieval.json"
    return RESULTS / role / "retrieval.json"


def cmd_retrieve(args: argparse.Namespace) -> None:
    if args.role == "development":
        raise SystemExit("development reuses the Block 3 retrieval (same questions, same system)")
    b3.retrieve_questions(question_ids(args.role), retrieval_path(args.role))


# --- Generation -----------------------------------------------------------------------------


def run_name(generator: str, effort: str | None) -> str:
    return generator if generator == "qwen" else f"sonnet-{effort}"


def run_dir(role: str, generator: str, effort: str | None) -> Path:
    return RESULTS / role / run_name(generator, effort)


def make_llm(generator: str, system: str, effort: str | None):
    if generator == "qwen":
        return G.OllamaChat(num_ctx=b3.AGENT_NUM_CTX if system == "agentic" else 8192)
    from ragbench.claude import AnthropicChat

    return AnthropicChat(SONNET_MODEL, effort=effort, log=[])


def qwen_usd(tokens: float) -> float:
    prices = b3.price_table()  # one price for input and output (Block 3 amendment A1)
    return tokens * prices["usd_per_million_input_tokens"] / 1e6


def fixed_row(llm, corpus: b3.Corpus, q: finqa.Question, ctx: list[int], first: dict | None):
    """First answer (generated, or reused from Block 3), then guardrail steps 1-3."""
    texts = [corpus.texts[i] for i in ctx]
    messages = G.answer_messages(corpus.query(q), texts)
    row = dict(first) if first is not None else b3.run_question(llm, corpus, q, ctx)
    row["first_answer_reused"] = first is not None
    gate = GR.run_gate(llm, messages, row["raw"], texts)
    row["gate"] = dataclasses.asdict(gate)
    row["regen_prompt_version"] = GR.REGEN_PROMPT_VERSION
    return row


def spent_usd() -> float:
    """API spend recorded so far, all sonnet runs (development and evaluation)."""
    total = 0.0
    for path in RESULTS.glob("*/sonnet-*/*.jsonl"):
        total += sum(json.loads(line).get("usd", 0.0) for line in path.open())
    return total


def cmd_generate(args: argparse.Namespace) -> None:
    if args.generator == "qwen" and args.system == "agentic":
        raise SystemExit("study B runs the agent with sonnet only (protocol study_b)")
    if args.generator == "sonnet" and not args.effort:
        raise SystemExit("--effort is required for sonnet")
    corpus = b3.Corpus()
    retrieval = {r["qid"]: r for r in json.loads(retrieval_path(args.role).read_text())}
    out_dir = run_dir(args.role, args.generator, args.effort)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.system}.jsonl"
    done = {json.loads(line)["qid"] for line in out.open()} if out.exists() else set()
    reuse: dict[str, dict] = {}
    if args.generator == "qwen" and args.role == "development":
        # protocol data.development: the Block 3 qwen `fixed` answers are reused as first answers
        reuse = b3.read_rows("development", "fixed")
    llm = make_llm(args.generator, args.system, args.effort)
    sonnet = args.generator == "sonnet"
    box = b3.agent_toolbox(corpus) if args.system == "agentic" else None
    qids = [qid for qid in question_ids(args.role)[: args.limit] if qid not in done]
    log_path = out_dir / f"{args.system}_api_log.jsonl.gz"
    with out.open("a") as f:
        for n, qid in enumerate(qids, start=1):
            if sonnet and spent_usd() >= CAP_USD:
                raise SystemExit(f"API cap reached ({CAP_USD} USD): stopped before {qid}")
            q, top = corpus.question(qid), retrieval[qid]["top"]
            if sonnet:
                llm.tag = qid
            t0 = time.perf_counter()
            if args.system == "fixed":
                row = fixed_row(llm, corpus, q, top, reuse.get(qid))
            else:
                row = b3.run_agentic(llm, box, corpus, q, top)
            row["generation_s"] = time.perf_counter() - t0
            row["retrieval_ms"] = retrieval[qid]["latency_ms"]
            row["generator"] = llm.name
            row["effort"] = args.effort
            if sonnet:
                from ragbench.claude import usd

                row["api"] = llm.take_totals()
                row["usd"] = usd(row["api"], SONNET_PRICES)
                with gzip.open(log_path, "at") as log:
                    for entry in llm.log:
                        log.write(json.dumps(entry) + "\n")
                llm.log.clear()
            else:
                regen = (row.get("gate") or {}).get("regen_usage") or {}
                tokens = row["prompt_tokens"] + row["completion_tokens"]
                tokens += regen.get("prompt_tokens", 0) + regen.get("completion_tokens", 0)
                row["usd"] = qwen_usd(tokens)
            f.write(json.dumps(row) + "\n")
            f.flush()
            served = GR.Gate(**row["gate"]).served("gate_full")[1] if "gate" in row else None
            print(f"{n}/{len(qids)} {qid} {row['status']} correct={row['correct']} "
                  f"gate_full={served or 'served'} usd={row['usd']:.4f}", flush=True)
    if not sonnet:
        llm.unload()


# --- Scoring the variants (no model call) ---------------------------------------------------


def read_run(role: str, run: str, system: str) -> list[dict]:
    path = RESULTS / role / run / f"{system}.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else []


def score_served(raw: str, refusal: str | None, texts, tables, gold: str) -> dict:
    if refusal:
        return {"status": refusal, "answered": False, "program_valid": False, "value": None,
                "correct": False, "correct_b3_rule": False, "grounded": False,
                "unsourced_served": False, "wrong_answer": False, "operands": []}
    answer = G.parse_answer(raw)
    scored = G.score_answer(answer, texts, tables, gold)
    answered = answer.status == "answer"
    correct = answered and scored.program_valid and P.answers_match_relative(scored.value, gold)
    return {
        "status": answer.status,
        "answered": answered,
        "program_valid": scored.program_valid,
        "value": scored.value,
        "correct": bool(correct),
        "correct_b3_rule": bool(scored.correct),
        "grounded": bool(scored.grounded),
        "unsourced_served": answered and not G.is_grounded(answer, texts),
        "wrong_answer": answered and scored.program_valid and not correct,
        "operands": answer.operands,
    }


def citation_coverage(operands, ctx: list[int], corpus: b3.Corpus) -> tuple[int, int]:
    """(served operands, operands located on their page) for one answer."""
    located = 0
    for value, label in operands:
        if not 1 <= label <= len(ctx):
            continue
        page = corpus.bench.pages[corpus.chunks.chunks[ctx[label - 1]].page_id]
        is_label = G.literal_value(value) is None
        located += GR.locate(value, page, table_label=is_label) is not None
    return len(operands), located


def variant_frame(rows: list[dict], corpus: b3.Corpus, variant: str, sonnet: bool):
    """One row per question for a guardrail variant: outcome, cost and latency."""
    import pandas as pd

    from ragbench.claude import usd

    out = []
    for r in rows:
        q = corpus.question(r["qid"])
        ctx = r["context"]
        texts = [corpus.texts[i] for i in ctx]
        tables = [corpus.table(i) for i in ctx]
        gate = GR.Gate(**r["gate"])
        raw, refusal = gate.served(variant)
        s = score_served(raw, refusal, texts, tables, q.answer)
        used_regen = variant == "gate_full" and gate.regen_raw is not None
        regen = gate.regen_usage if used_regen else {}
        if sonnet:
            all_api = r["api"]
            regen_api = {k.removeprefix("api_"): v for k, v in gate.regen_usage.items()
                         if k.startswith("api_") and isinstance(v, int)}
            cost = usd(all_api, SONNET_PRICES)
            if not used_regen:
                cost -= usd(regen_api, SONNET_PRICES)
        else:
            tokens = r["prompt_tokens"] + r["completion_tokens"]
            tokens += regen.get("prompt_tokens", 0) + regen.get("completion_tokens", 0)
            cost = qwen_usd(tokens)
        n_ops, n_located = (
            citation_coverage(s["operands"], ctx, corpus) if s["answered"] else (0, 0)
        )
        seconds = r["llm_seconds"] + regen.get("llm_seconds", 0.0)
        out.append({
            "qid": r["qid"],
            "pass_all_ctx": bool(r["pass_all_ctx"]),
            **{k: v for k, v in s.items() if k not in ("operands", "value")},
            "refusal_model": s["status"] == "insufficient_context",
            "refusal_guardrail": s["status"] == GR.UNSOURCED,
            "invalid": s["status"] == "invalid",
            "recited": gate.recited > 0 and variant in ("gate_recite", "gate_full"),
            "regenerated": used_regen,
            "llm_calls": 1 + int(used_regen),
            "prompt_tokens": r["prompt_tokens"] + regen.get("prompt_tokens", 0),
            "completion_tokens": r["completion_tokens"] + regen.get("completion_tokens", 0),
            "operands_served": n_ops,
            "operands_located": n_located,
            "latency_ms": r["retrieval_ms"] + seconds * 1000,
            "usd": cost,
        })
    return pd.DataFrame(out).set_index("qid")


def agentic_frame(rows: list[dict], corpus: b3.Corpus):
    """Study B: the agent's rows, scored with the L2 numeric rule."""
    import pandas as pd

    out = []
    for r in rows:
        q = corpus.question(r["qid"])
        texts = [corpus.texts[i] for i in r["context"]]
        tables = [corpus.table(i) for i in r["context"]]
        s = score_served(r["raw"], None, texts, tables, q.answer)
        out.append({
            "qid": r["qid"],
            "pass_all_ctx": bool(r["pass_all_ctx"]),
            **{k: v for k, v in s.items() if k not in ("operands", "value")},
            "refusal_model": s["status"] == "insufficient_context",
            "refusal_guardrail": False,
            "invalid": s["status"] == "invalid",
            "llm_calls": r["llm_calls"],
            "tool_calls": r["tool_calls"],
            "stop": r["stop"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "latency_ms": r["retrieval_ms"] + r["generation_s"] * 1000,
            "usd": r["usd"],
        })
    return pd.DataFrame(out).set_index("qid")


RATES = {
    "answer_rate": "answered",
    "exec_accuracy": "correct",
    "exec_accuracy_b3_rule": "correct_b3_rule",
    "wrong_answer_rate": "wrong_answer",
    "unsourced_served_rate": "unsourced_served",
    "refusal_model_rate": "refusal_model",
    "refusal_guardrail_rate": "refusal_guardrail",
    "pass_all_ctx": "pass_all_ctx",
}


def summary_row(df: pd.DataFrame, with_ci: bool) -> dict:
    row: dict = {"n": len(df)}
    for name, col in RATES.items():
        row[name] = df[col].mean()
        if with_ci:
            row[f"{name}_lo"], row[f"{name}_hi"] = ev.bootstrap_ci(df[col].astype(float).to_numpy())
    answered = df[df.answered]
    row["served_precision"] = answered.correct.mean() if len(answered) else float("nan")
    if "operands_served" in df:
        served = df.operands_served.sum()
        row["citation_location_rate"] = df.operands_located.sum() / served if served else float(
            "nan")
        row["recited_share"] = df.recited.mean()
        row["regenerated_share"] = df.regenerated.mean()
    if "tool_calls" in df:
        row["tool_calls_mean"] = df.tool_calls.mean()
    row.update({
        "llm_calls_mean": df.llm_calls.mean(),
        "prompt_tokens_mean": df.prompt_tokens.mean(),
        "completion_tokens_mean": df.completion_tokens.mean(),
        "latency_p50_s": df.latency_ms.median() / 1000,
        "latency_p95_s": df.latency_ms.quantile(0.95) / 1000,
        "usd_per_1000_questions": df.usd.mean() * 1000,
    })
    return row


def runs_of(role: str) -> list[str]:
    base = RESULTS / role
    return sorted(p.name for p in base.iterdir() if (p / "fixed.jsonl").exists()) if base.exists(
    ) else []


def study_tables(role: str, with_ci: bool):
    """Study A (generator x variant) and study B (fixed vs agentic) frames and summaries."""
    import pandas as pd

    corpus = b3.Corpus()
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for run in runs_of(role):
        rows = read_run(role, run, "fixed")
        for variant in GR.VARIANTS:
            frames[(run, variant)] = variant_frame(rows, corpus, variant, run.startswith("sonnet"))
        agent_rows = read_run(role, run, "agentic")
        if agent_rows:
            frames[(run, "agentic")] = agentic_frame(agent_rows, corpus)
    summary = pd.DataFrame([
        {"run": run, "system": system, **summary_row(df, with_ci)}
        for (run, system), df in frames.items()
    ])
    return frames, summary


def cmd_summary(args: argparse.Namespace) -> None:
    import pandas as pd

    _, summary = study_tables(args.role, with_ci=False)
    cols = ["run", "system", "n", "answer_rate", "exec_accuracy", "wrong_answer_rate",
            "unsourced_served_rate", "refusal_model_rate", "refusal_guardrail_rate",
            "served_precision", "llm_calls_mean", "latency_p50_s", "latency_p95_s",
            "usd_per_1000_questions"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))


def paired(frames, pairs, family: str):
    import pandas as pd

    rows = []
    for metric in ("correct", "wrong_answer"):
        for a, b in pairs:
            x = frames[a][metric]
            y = frames[b][metric].reindex(x.index)
            r = ev.mcnemar_exact(x.to_numpy(), y.to_numpy())
            rows.append({"family": family, "metric": metric, "a": "/".join(a), "b": "/".join(b),
                         "rate_a": x.mean(), "rate_b": y.mean(), "delta": y.mean() - x.mean(),
                         **r})
    tests = pd.DataFrame(rows)
    tests["p_holm"] = ev.holm(tests.p_value.tolist())
    tests["significant"] = tests.p_holm < 0.05
    return tests


def cmd_report(args: argparse.Namespace) -> None:
    import pandas as pd

    frames, summary = study_tables(args.role, with_ci=True)
    out = RESULTS / args.role
    summary.to_csv(out / "summary.csv", index=False)
    runs = runs_of(args.role)
    qwen = next((r for r in runs if r == "qwen"), None)
    sonnet = next((r for r in runs if r.startswith("sonnet")), None)
    family_a = []
    for run in [r for r in (qwen, sonnet) if r]:
        family_a += [((run, "fixed"), (run, "gate_full")), ((run, "fixed"), (run, "gate_recite")),
                     ((run, "gate_recite"), (run, "gate_full"))]
    if qwen and sonnet:
        family_a.append(((qwen, "gate_full"), (sonnet, "gate_full")))
    tests = [paired(frames, family_a, "a")] if family_a else []
    if sonnet and (sonnet, "agentic") in frames:
        tests.append(paired(frames, [((sonnet, "fixed"), (sonnet, "agentic"))], "b"))
    if tests:
        pd.concat(tests).to_csv(out / "paired_tests.csv", index=False)
    slo = []
    for _, r in summary[summary.system == "gate_full"].iterrows():
        slo += [
            {"run": r.run, "slo": "unsourced_served_rate", "target": "0",
             "value": r.unsourced_served_rate, "met": r.unsourced_served_rate == 0},
            {"run": r.run, "slo": "pass_all_ctx", "target": ">= 0.90", "value": r.pass_all_ctx,
             "met": r.pass_all_ctx >= 0.90},
            {"run": r.run, "slo": "latency_p95_s", "target": "<= 10", "value": r.latency_p95_s,
             "met": r.latency_p95_s <= 10},
        ]
    pd.DataFrame(slo).to_csv(out / "slo.csv", index=False)
    per_question = pd.concat(
        {f"{run}/{system}": df for (run, system), df in frames.items()}, names=["arm", "qid"]
    )
    per_question.reset_index().to_csv(out / "per_question.csv", index=False)
    print(f"wrote {out}/summary.csv, paired_tests.csv, slo.csv, per_question.csv")


# --- Cost control ---------------------------------------------------------------------------


def cmd_cost(_: argparse.Namespace) -> None:
    """API spend so far, mean cost per question per run, and the projection of the protocol."""
    print(f"API spend recorded: {spent_usd():.2f} USD (cap {CAP_USD})")
    means = {}
    for path in sorted(RESULTS.glob("*/sonnet-*/*.jsonl")):
        rows = [json.loads(line) for line in path.open()]
        mean = sum(r["usd"] for r in rows) / len(rows)
        means[(path.parent.name, path.stem)] = mean
        print(f"  {path.parent.parent.name}/{path.parent.name}/{path.name}: {len(rows)} questions, "
              f"{mean:.4f} USD/question, calls/question "
              f"{sum(r['api']['calls'] for r in rows) / len(rows):.2f}")
    for effort in ("low", "medium"):
        fixed = means.get((f"sonnet-{effort}", "fixed"))
        if fixed is None:
            continue
        agent = means.get((f"sonnet-{effort}", "agentic"))
        # Before any agent run, assume the Block 3 token ratio agent / fixed (29609 / 3839).
        agent = agent if agent is not None else fixed * 29609 / 3839
        total = 2 * N_QUESTIONS * (fixed + agent)  # development + evaluation, both systems
        print(f"projection at effort {effort}: fixed {fixed:.4f} + agentic {agent:.4f} USD/question"
              f" -> {total:.2f} USD for 100 development + 100 evaluation questions")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ragbench.l2")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("questions").set_defaults(func=cmd_questions)
    r = sub.add_parser("retrieve")
    r.add_argument("--role", choices=b3.ROLES, required=True)
    r.set_defaults(func=cmd_retrieve)
    g = sub.add_parser("generate")
    g.add_argument("--generator", choices=GENERATORS, required=True)
    g.add_argument("--system", choices=SYSTEMS, default="fixed")
    g.add_argument("--effort", choices=("low", "medium"))
    g.add_argument("--role", choices=b3.ROLES, required=True)
    g.add_argument("--limit", type=int, default=None, help="first N questions (pilot)")
    g.set_defaults(func=cmd_generate)
    sub.add_parser("cost").set_defaults(func=cmd_cost)
    for name, func in (("summary", cmd_summary), ("report", cmd_report)):
        s = sub.add_parser(name)
        s.add_argument("--role", choices=b3.ROLES, required=True)
        s.set_defaults(func=func)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
