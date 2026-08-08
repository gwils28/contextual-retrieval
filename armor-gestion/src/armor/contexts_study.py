"""Exploratory: does an LLM-written context add to a metadata header? (amendment A3)

    uv run python -m armor.contexts_study

Restricted to the filings whose naive chunks all have a context (the interrupted run finished
them; not a random sample) and to their development questions. Dense, BM25 and hybrid RRF run in
memory, without a reranker. No decision of the main study depends on this table.
"""

from __future__ import annotations

import csv
import json

import numpy as np

from armor import align, chunk, contextual, index, questions, retrieve
from ragbench.fusion import rrf_fuse
from ragbench.retrieval import BM25Retriever

STRATEGY = "naive"
VARIANTS = ("plain", "header", "header_context")
OUT = retrieve.RESULTS / "development" / "contexts_study"
RESAMPLES = 10_000
SEED = 0


def complete_filings(chunks: list[chunk.Chunk], contexts: dict[str, str]) -> set[str]:
    missing = {c.filing for c in chunks if c.id not in contexts}
    return {c.filing for c in chunks} - missing


def variant_text(variant: str, c: chunk.Chunk, contexts: dict[str, str]) -> str:
    if variant == "plain":
        return c.text
    if variant == "header":
        return chunk.indexed_text(c)
    head, text = chunk.indexed_text(c).split("\n", 1)
    return f"{head}\n{contexts[c.id]}\n{text}"


def paired_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Mean of b - a with its 95 % bootstrap interval over questions."""
    d = b.astype(float) - a.astype(float)
    idx = np.random.default_rng(SEED).integers(0, len(d), (RESAMPLES, len(d)))
    low, high = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), float(low), float(high)


def main() -> None:
    from sentence_transformers import SentenceTransformer

    contexts = contextual.load_contexts(STRATEGY)
    chunks = chunk.load_chunks(STRATEGY)
    filings = complete_filings(chunks, contexts)
    chunks = [c for c in chunks if c.filing in filings]
    rows = {r["qid"]: r for r in map(json.loads, align.GOLD.read_text().splitlines())}
    qs = [rows[q["qid"]] for q in questions.load("development") if q["filing"] in filings]
    golds = [retrieve.gold_positions(q["facts"], chunks) for q in qs]
    queries = [retrieve.query_text(q["question"], q["filing"]) for q in qs]
    model = SentenceTransformer(index.EMBED_MODEL, device="cuda")
    q_emb = model.encode([index.QUERY_PREFIX + q for q in queries], normalize_embeddings=True)

    hits: dict[tuple[str, str, int], np.ndarray] = {}
    for variant in VARIANTS:
        texts = [variant_text(variant, c, contexts) for c in chunks]
        emb = index.embed(model, texts, f"study_{variant}")
        bm25 = BM25Retriever(texts)
        ranked: dict[str, list[list[int]]] = {"dense": [], "bm25": [], "hybrid_rrf": []}
        for query, vec in zip(queries, q_emb, strict=True):
            dense = [int(i) for i in np.argsort(-(emb @ vec), kind="stable")[: retrieve.DEPTH]]
            lexical = [int(i) for i in bm25.search(query, retrieve.DEPTH)]
            fused = rrf_fuse([dense, lexical], k=retrieve.RRF_K, top_n=retrieve.DEPTH)
            ranked["dense"].append(dense)
            ranked["bm25"].append(lexical)
            ranked["hybrid_rrf"].append([int(i) for i, _ in fused])
        for config, lists in ranked.items():
            for k in retrieve.KS:
                scores = [retrieve.score(r, g, k)[0] for r, g in zip(lists, golds, strict=True)]
                hits[variant, config, k] = np.array(scores)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["config", "k", "n", *VARIANTS]
            + ["header_minus_plain", "low", "high", "context_minus_header", "low", "high"]
        )
        for config in ("dense", "bm25", "hybrid_rrf"):
            for k in retrieve.KS:
                plain, head, ctx = (hits[v, config, k] for v in VARIANTS)
                values = [plain.mean(), head.mean(), ctx.mean()]
                values += [*paired_ci(plain, head), *paired_ci(head, ctx)]
                writer.writerow([config, k, len(qs), *(f"{v:.3f}" for v in values)])
    print(f"{len(filings)} filings, {len(chunks)} chunks, {len(qs)} questions")
    print((OUT / "summary.csv").read_text())


if __name__ == "__main__":
    main()
