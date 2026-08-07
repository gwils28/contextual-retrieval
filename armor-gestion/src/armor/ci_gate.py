"""CI retrieval gate on a frozen fixture (protocol ``serving_and_mlops.ci``).

    uv run python -m armor.ci_gate build --strategy naive   # local, needs the indexes
    uv run python -m armor.ci_gate check                    # CI: no GPU, database or model

The fixture holds the 30 ``ci`` development questions, their query embeddings, and a small
corpus: every gold chunk, the 50 best hybrid candidates of each question in the real index
(hard negatives) and 1,000 random chunks. Vectors are cached (float16), BM25 runs in memory.

``check`` recomputes hybrid RRF ``pass_all@10`` with the current code and fails when it drops
more than 2 points under the baseline frozen at build time. It catches regressions in the
chunking, the gold mapping, BM25 and the fusion; the embedding model itself is not re-run.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys

import numpy as np

from armor import align, chunk, contextual, index, questions, retrieve
from armor.corpus import PROJECT
from ragbench.fusion import rrf_fuse
from ragbench.retrieval import BM25Retriever

FIXTURE = PROJECT / "tests" / "fixtures" / "ci_retrieval"
TOLERANCE = 0.02
K = 10
HARD_NEGATIVES = 50
RANDOM_CHUNKS = 1000
SEED = 0


def pass_all_at_k(texts, emb, queries, query_emb, gold, k: int = K) -> float:
    bm25 = BM25Retriever(texts)
    hits = 0
    for q, qe, g in zip(queries, query_emb, gold, strict=True):
        dense = list(np.argsort(-(emb @ qe), kind="stable")[: retrieve.DEPTH])
        lexical = bm25.search(q, retrieve.DEPTH)
        fused = [int(i) for i, _ in rrf_fuse([dense, lexical], k=retrieve.RRF_K, top_n=k)]
        hits += all(set(s) & set(fused) for s in g)
    return hits / len(queries)


def cmd_build(args: argparse.Namespace) -> None:
    from sentence_transformers import SentenceTransformer

    chunks = chunk.load_chunks(args.strategy)
    contexts = contextual.load_contexts(args.strategy)
    gold_rows = {r["qid"]: r for r in map(json.loads, align.GOLD.read_text().splitlines())}
    qs = questions.load("development", "ci")
    ranked = {
        r["qid"]: r
        for r in map(
            json.loads,
            gzip.open(retrieve.run_path("development", args.strategy, "pooled"), "rt"),
        )
    }
    keep: set[int] = set()
    for q in qs:
        keep |= {p for s in ranked[q["qid"]]["gold"] for p in s}
        keep |= set(ranked[q["qid"]]["fused"][:HARD_NEGATIVES])
    rng = random.Random(SEED)
    keep |= set(rng.sample(range(len(chunks)), RANDOM_CHUNKS))
    positions = sorted(keep)
    local = {p: i for i, p in enumerate(positions)}
    texts = [contextual.indexed_text(chunks[p], contexts) for p in positions]
    model = SentenceTransformer(index.EMBED_MODEL, device="cpu")
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True).astype(np.float16)
    queries = [
        retrieve.query_text(gold_rows[q["qid"]]["question"], gold_rows[q["qid"]]["filing"])
        for q in qs
    ]
    query_emb = model.encode(
        [index.QUERY_PREFIX + q for q in queries], normalize_embeddings=True
    ).astype(np.float16)
    gold = [[[local[p] for p in s] for s in ranked[q["qid"]]["gold"]] for q in qs]
    baseline = pass_all_at_k(
        texts, emb.astype(np.float32), queries, query_emb.astype(np.float32), gold
    )
    FIXTURE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIXTURE / "vectors.npz", emb=emb, query_emb=query_emb)
    meta = {
        "strategy": args.strategy,
        "index_version": index.INDEX_VERSION,
        "qids": [q["qid"] for q in qs],
        "queries": queries,
        "gold": gold,
        "texts": texts,
        "baseline_pass_all_at_10": baseline,
    }
    with gzip.open(FIXTURE / "fixture.json.gz", "wt") as f:
        json.dump(meta, f)
    print(f"fixture: {len(texts)} chunks, {len(qs)} questions, baseline pass_all@10 {baseline:.3f}")


def cmd_check(_: argparse.Namespace) -> None:
    with gzip.open(FIXTURE / "fixture.json.gz", "rt") as f:
        meta = json.load(f)
    vec = np.load(FIXTURE / "vectors.npz")
    value = pass_all_at_k(
        meta["texts"],
        vec["emb"].astype(np.float32),
        meta["queries"],
        vec["query_emb"].astype(np.float32),
        meta["gold"],
    )
    floor = meta["baseline_pass_all_at_10"] - TOLERANCE
    print(
        f"retrieval gate: pass_all@10 {value:.3f} (baseline "
        f"{meta['baseline_pass_all_at_10']:.3f}, floor {floor:.3f})"
    )
    if value < floor:
        sys.exit("retrieval gate FAILED")


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.ci_gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--strategy", required=True, choices=chunk.STRATEGIES)
    b.set_defaults(func=cmd_build)
    sub.add_parser("check").set_defaults(func=cmd_check)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
