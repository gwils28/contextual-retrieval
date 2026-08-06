"""Draw the question sets (protocol ``questions`` + amendment A2).

    uv run python -m armor.questions

Writes ``armor-gestion/configs/questions.csv`` with one row per fully aligned question:

- ``evaluation``: FinQA test questions, minus the Block 3 development questions (also the L2
  development questions); all kept when there are at most 150.
- ``development``: FinQA train + dev questions. ``generation_dev`` marks a stratified sample of
  100 of them for the generator and agent (API cost), ``ci`` the first 30 of that sample (the
  CI retrieval fixture).
"""

from __future__ import annotations

import csv
import json
import random

from armor import align, corpus

QUESTIONS_CSV = corpus.PROJECT / "configs" / "questions.csv"
B3_QUESTIONS = corpus.ROOT / "configs" / "b3_questions.csv"
EVAL_CAP = 150
GENERATION_DEV = 100
CI_SIZE = 30
SEED = 0


def gold_type(row: dict) -> str:
    kinds = {f["kind"] for f in row["facts"]}
    return "table+text" if kinds == {"table", "text"} else kinds.pop()


def stratified(rows: list[dict], n: int, seed: int) -> list[dict]:
    """n rows, proportional to the gold types (largest remainder), shuffled with the seed."""
    if len(rows) <= n:
        return list(rows)
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["qid"]):
        groups.setdefault(r["gold_type"], []).append(r)
    quotas = {k: n * len(v) / len(rows) for k, v in groups.items()}
    counts = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: quotas[k] - counts[k], reverse=True)[
        : n - sum(counts.values())
    ]:
        counts[k] += 1
    picked = [r for k in sorted(groups) for r in rng.sample(groups[k], counts[k])]
    rng.shuffle(picked)
    return picked


def build(aligned: list[dict], excluded: set[str]) -> list[dict]:
    rows = [{**r, "gold_type": gold_type(r)} for r in aligned if r["aligned"]]
    evaluation = [r for r in rows if r["split"] == "test" and r["qid"] not in excluded]
    evaluation = stratified(evaluation, EVAL_CAP, SEED)
    development = [r for r in rows if r["split"] != "test"]
    sample = stratified(development, GENERATION_DEV, SEED)
    gen_ids = {r["qid"] for r in sample}
    ci_ids = {r["qid"] for r in sample[:CI_SIZE]}
    out = [
        {
            "qid": r["qid"],
            "role": "evaluation",
            "filing": r["filing"],
            "gold_type": r["gold_type"],
            "generation_dev": 0,
            "ci": 0,
        }
        for r in sorted(evaluation, key=lambda r: r["qid"])
    ]
    out += [
        {
            "qid": r["qid"],
            "role": "development",
            "filing": r["filing"],
            "gold_type": r["gold_type"],
            "generation_dev": int(r["qid"] in gen_ids),
            "ci": int(r["qid"] in ci_ids),
        }
        for r in sorted(development, key=lambda r: r["qid"])
    ]
    return out


def load(role: str | None = None, flag: str | None = None) -> list[dict]:
    with QUESTIONS_CSV.open() as f:
        rows = list(csv.DictReader(f))
    return [
        r for r in rows if (role is None or r["role"] == role) and (flag is None or r[flag] == "1")
    ]


def main() -> None:
    aligned = [json.loads(line) for line in align.GOLD.read_text().splitlines()]
    with B3_QUESTIONS.open() as f:
        excluded = {r["qid"] for r in csv.DictReader(f) if r["role"] == "development"}
    rows = build(aligned, excluded)
    with QUESTIONS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for role, flag in (
        ("evaluation", None),
        ("development", None),
        ("development", "generation_dev"),
        ("development", "ci"),
    ):
        sel = [r for r in rows if r["role"] == role and (flag is None or r[flag])]
        types = {t: sum(r["gold_type"] == t for r in sel) for t in ("table", "table+text", "text")}
        print(f"{role}{'/' + flag if flag else ''}: {len(sel)} {types}")


if __name__ == "__main__":
    main()
