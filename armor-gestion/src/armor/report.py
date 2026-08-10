"""Statistics of the stored runs (protocol ``statistics`` and ``slo``); makes no API call.

    uv run python -m armor.report stats --role evaluation

Written and tested on the development runs before any evaluation result existed. Outputs, in
``results/<role>/``: ``intervals.csv`` (bootstrap 95 % intervals), ``paired_tests.csv`` (exact
McNemar, Holm per family), ``slo.csv`` and ``by_gold_type.csv``.

    uv run python -m armor.report latency [--n 100]

sends development questions to the running API, one at a time, and writes
``results/development/api_latency.json`` (end-to-end latency, paid API calls).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time

import numpy as np

from armor import align, chunk, generate, questions, retrieve
from ragbench.evaluation import bootstrap_ci, holm, mcnemar_exact

PRIMARY = "hybrid_rrf_rerank"
SLO_PASS_ALL_10 = 0.80
SLO_LATENCY_P95 = 10.0
GENERATION_METRICS = ("correct", "answered", "wrong_answer", "unsourced_served")


def write_csv(path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def retrieval_hits(role: str, strategy: str, scope: str, k: int) -> dict[str, int]:
    """qid -> pass_all@k of the reranked configuration."""
    with gzip.open(retrieve.run_path(role, strategy, scope), "rt") as f:
        rows = [json.loads(x) for x in f]
    return {
        r["qid"]: retrieve.score(r["reranked"], [set(g) for g in r["gold"]], k)[0] for r in rows
    }


def generation_rows(role: str, strategy: str, system: str) -> dict[str, dict]:
    with (generate.run_dir(role, strategy) / f"{system}.jsonl").open() as f:
        return {r["qid"]: r for r in map(json.loads, f)}


def paired(family: str, metric: str, names, a: dict[str, int], b: dict[str, int]) -> dict:
    if a.keys() != b.keys():
        raise ValueError(f"{metric}: the two systems do not cover the same questions")
    qids = sorted(a)
    x, y = [int(a[q]) for q in qids], [int(b[q]) for q in qids]
    test = mcnemar_exact(x, y)
    low, high = bootstrap_ci(np.subtract(y, x))
    return {
        "family": family,
        "metric": metric,
        "a": names[0],
        "b": names[1],
        "n": len(qids),
        "mean_a": round(float(np.mean(x)), 4),
        "mean_b": round(float(np.mean(y)), 4),
        "diff_b_minus_a": round(float(np.mean(y) - np.mean(x)), 4),
        "low": round(low, 4),
        "high": round(high, 4),
        **test,
    }


def with_holm(tests: list[dict]) -> list[dict]:
    adjusted = holm([t["p_value"] for t in tests])
    return [{**t, "p_holm": p} for t, p in zip(tests, adjusted, strict=True)]


def cmd_stats(args: argparse.Namespace) -> None:
    role, strategy = args.role, args.strategy
    out = retrieve.RESULTS / role
    intervals, tests = [], []

    def interval(name: str, metric: str, values) -> None:
        values = [float(v) for v in values]
        low, high = bootstrap_ci(values)
        intervals.append(
            {
                "system": name,
                "metric": metric,
                "n": len(values),
                "mean": round(float(np.mean(values)), 4),
                "low": round(low, 4),
                "high": round(high, 4),
            }
        )

    for scope in retrieve.SCOPES:
        for k in retrieve.KS:
            hits = {s: retrieval_hits(role, s, scope, k) for s in chunk.STRATEGIES}
            for s, h in hits.items():
                interval(f"{s}/{scope}/{PRIMARY}", f"pass_all@{k}", h.values())
            if scope == "pooled":
                names = chunk.STRATEGIES
                tests.append(
                    paired("retrieval", f"pass_all@{k}", names, *(hits[s] for s in names))
                )
    runs = {s: generation_rows(role, strategy, s) for s in generate.SYSTEMS}
    for s, rows in runs.items():
        for metric in GENERATION_METRICS:
            interval(f"{strategy}/{s}", metric, (r[metric] for r in rows.values()))
    generation = [
        paired(
            "generation",
            metric,
            generate.SYSTEMS,
            *({q: r[metric] for q, r in runs[s].items()} for s in generate.SYSTEMS),
        )
        for metric in ("correct", "unsourced_served")
    ]
    write_csv(out / "intervals.csv", intervals)
    write_csv(out / "paired_tests.csv", with_holm(tests) + with_holm(generation))

    types = []
    pooled = retrieval_hits(role, strategy, "pooled", 20)
    for s, rows in runs.items():
        for t in ("table", "table+text", "text"):
            sel = [r for r in rows.values() if r["gold_type"] == t]
            types.append(
                {
                    "system": s,
                    "gold_type": t,
                    "n": len(sel),
                    "pass_all@20": round(float(np.mean([pooled[r["qid"]] for r in sel])), 4),
                    "exec_accuracy": round(float(np.mean([r["correct"] for r in sel])), 4),
                }
            )
    write_csv(out / "by_gold_type.csv", types)

    at_10 = float(np.mean(list(retrieval_hits(role, strategy, "pooled", 10).values())))
    slo = []
    for s, rows in runs.items():
        unsourced = sum(bool(r["unsourced_served"]) for r in rows.values())
        total = [r["retrieval_s"] + r["generation_s"] for r in rows.values()]
        p95 = float(np.percentile(total, 95))
        for name, value, target, met in (
            ("unsourced_numbers_served", unsourced, 0, unsourced == 0),
            ("pass_all_at_10", round(at_10, 4), SLO_PASS_ALL_10, at_10 >= SLO_PASS_ALL_10),
            ("latency_p95_seconds", round(p95, 2), SLO_LATENCY_P95, p95 <= SLO_LATENCY_P95),
        ):
            slo.append({"system": s, "slo": name, "value": value, "target": target, "met": met})
    write_csv(out / "slo.csv", slo)
    for name in ("intervals", "paired_tests", "by_gold_type", "slo"):
        print(f"--- {name}\n{(out / f'{name}.csv').read_text()}")


def cmd_latency(args: argparse.Namespace) -> None:
    import httpx

    gold = {r["qid"]: r for r in map(json.loads, align.GOLD.read_text().splitlines())}
    qs = questions.load("development", "generation_dev")[: args.n]
    seconds, cost, unsourced = [], 0.0, 0
    with httpx.Client(base_url=args.url, timeout=120) as http:
        strategy = http.get("/health").json()
        for q in qs:
            g = gold[q["qid"]]
            body = {"question": g["question"], "company": g["filing"].split("/")[0]}
            t0 = time.perf_counter()
            response = http.post("/ask", json=body)
            seconds.append(time.perf_counter() - t0)
            response.raise_for_status()
            data = response.json()
            cost += data["cost_usd"]
            unsourced += sum(s["element"] is None for s in data["sources"])
    result = {
        "service": strategy,
        "n": len(seconds),
        "p50_s": round(float(np.percentile(seconds, 50)), 3),
        "p95_s": round(float(np.percentile(seconds, 95)), 3),
        "max_s": round(max(seconds), 3),
        "cost_usd": round(cost, 4),
        "operands_without_element": unsourced,
    }
    (retrieve.RESULTS / "development" / "api_latency.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.report")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--role", required=True, choices=["development", "evaluation"])
    s.add_argument("--strategy", default="naive", choices=chunk.STRATEGIES)
    s.set_defaults(func=cmd_stats)
    lat = sub.add_parser("latency")
    lat.add_argument("--n", type=int, default=100)
    lat.add_argument("--url", default="http://127.0.0.1:8090")
    lat.set_defaults(func=cmd_latency)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
