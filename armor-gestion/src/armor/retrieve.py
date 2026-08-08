"""Retrieval and its evaluation (protocol ``retrieval``).

    uv run python -m armor.retrieve run --role development [--strategy ...] [--scope ...]
    uv run python -m armor.retrieve summary --role development

Configs: ``dense`` (pgvector), ``bm25`` (OpenSearch), ``hybrid_rrf`` (RRF of both, 150 deep),
``hybrid_rrf_rerank`` (cross-encoder on the 150 fused candidates -> top-20).
Scopes: ``pooled`` (all 20 filings) and ``filing`` (filter on the question's company and year).

Scoring uses the gold elements only (never a generated answer): a fact is found at k when a
chunk overlapping one of its elements is in the top-k; ``pass_all@k`` needs every fact.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import dataclass

import numpy as np

from armor import align, chunk, index, questions
from armor.corpus import PROJECT
from ragbench.fusion import rrf_fuse

CONFIGS = ("dense", "bm25", "hybrid_rrf", "hybrid_rrf_rerank")
SCOPES = ("pooled", "filing")
KS = (5, 10, 20)
DEPTH = 150
TOP = 20
RRF_K = 60
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RESULTS = PROJECT / "results"


def query_text(question: str, filing: str) -> str:
    """The analyst names the company (Block 2 'company' query setting), not the year."""
    ticker = filing.split("/")[0]
    return f"{chunk.COMPANIES.get(ticker, ticker)}: {question}"


@dataclass
class Ranking:
    dense: list[int]
    bm25: list[int]
    fused: list[int]
    reranked: list[int]
    rerank_scores: list[float]
    seconds: dict[str, float]

    def top(self, config: str) -> list[int]:
        return {
            "dense": self.dense,
            "bm25": self.bm25,
            "hybrid_rrf": self.fused,
            "hybrid_rrf_rerank": self.reranked,
        }[config]


class Retriever:
    """Searches the stable index names of one chunking strategy."""

    def __init__(self, strategy: str, embedder, reranker, conn=None, client=None):
        self.strategy = strategy
        self.embedder, self.reranker = embedder, reranker
        self.conn = conn or index.pg_connect()
        self.client = client or index.os_client()
        self.view = index.stable_name(strategy)
        self.conn.execute(f"SET hnsw.ef_search = {2 * DEPTH}")
        rows = self.conn.execute(f"SELECT pos, indexed_text FROM {self.view} ORDER BY pos")
        self.texts = [t for _, t in rows.fetchall()]

    def dense(self, query: str, k: int, filing: str | None) -> list[int]:
        vec = self.embedder.encode(index.QUERY_PREFIX + query, normalize_embeddings=True)
        vec = np.asarray(vec, dtype=np.float32)
        if filing:
            # Exact search inside one report: HNSW filters after its scan and would return
            # far fewer than k chunks.
            sql = (
                f"WITH f AS MATERIALIZED (SELECT pos, embedding FROM {self.view} WHERE filing = %s)"
                " SELECT pos FROM f ORDER BY embedding <#> %s LIMIT %s"
            )
            params = [filing, vec, k]
        else:
            sql = f"SELECT pos FROM {self.view} ORDER BY embedding <#> %s LIMIT %s"
            params = [vec, k]
        rows = self.conn.execute(sql, params).fetchall()
        return [r[0] for r in rows]

    def bm25(self, query: str, k: int, filing: str | None) -> list[int]:
        match = {"match": {"indexed_text": query}}
        body = {
            "size": k,
            "_source": ["pos"],
            "query": {"bool": {"must": [match], "filter": [{"term": {"filing": filing}}]}}
            if filing
            else match,
        }
        hits = self.client.search(index=self.view, body=body)["hits"]["hits"]
        return [h["_source"]["pos"] for h in hits]

    def rank(self, query: str, filing: str | None = None) -> Ranking:
        t0 = time.perf_counter()
        dense = self.dense(query, DEPTH, filing)
        t1 = time.perf_counter()
        bm25 = self.bm25(query, DEPTH, filing)
        t2 = time.perf_counter()
        fused = [int(i) for i, _ in rrf_fuse([dense, bm25], k=RRF_K, top_n=DEPTH)]
        pairs = [(query, self.texts[i]) for i in fused]
        scores = np.asarray(
            self.reranker.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float64
        )
        order = np.argsort(-scores, kind="stable")[:TOP]
        t3 = time.perf_counter()
        return Ranking(
            dense=dense[:TOP],
            bm25=bm25[:TOP],
            fused=fused,
            reranked=[fused[i] for i in order],
            rerank_scores=[round(float(scores[i]), 4) for i in order],
            seconds={
                "dense": round(t1 - t0, 4),
                "bm25": round(t2 - t1, 4),
                "rerank": round(t3 - t2, 4),
                "total": round(t3 - t0, 4),
            },
        )


def gold_positions(facts: list[dict], chunks: list[chunk.Chunk]) -> list[set[int]]:
    """For each fact, the positions of the chunks overlapping one of its elements."""
    by_unit: dict[str, set[int]] = {}
    for pos, c in enumerate(chunks):
        for u in c.units:
            by_unit.setdefault(u, set()).add(pos)
    return [set().union(*(by_unit.get(e, set()) for e in f["elements"])) for f in facts]


def score(ranked: list[int], gold: list[set[int]], k: int) -> tuple[int, float]:
    top = set(ranked[:k])
    found = [bool(g & top) for g in gold]
    return int(all(found)), sum(found) / len(found)


def load_models():
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    embedder = SentenceTransformer(index.EMBED_MODEL, device="cuda")
    reranker = CrossEncoder(
        RERANK_MODEL, device="cuda", max_length=512, model_kwargs={"torch_dtype": torch.float16}
    )
    return embedder, reranker


def run_path(role: str, strategy: str, scope: str):
    return RESULTS / role / "retrieval" / f"{strategy}__{scope}.jsonl.gz"


def cmd_run(args: argparse.Namespace) -> None:
    gold = {r["qid"]: r for r in (json.loads(x) for x in align.GOLD.read_text().splitlines())}
    qs = questions.load(args.role, args.flag)
    embedder, reranker = load_models()
    for strategy in args.strategy:
        chunks = chunk.load_chunks(strategy)
        retriever = Retriever(strategy, embedder, reranker)
        for scope in args.scope:
            path = run_path(args.role, strategy, scope)
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wt") as out:
                for q in qs:
                    g = gold[q["qid"]]
                    ranking = retriever.rank(
                        query_text(g["question"], g["filing"]),
                        g["filing"] if scope == "filing" else None,
                    )
                    row = {
                        "qid": q["qid"],
                        "gold_type": q["gold_type"],
                        "gold": [sorted(s) for s in gold_positions(g["facts"], chunks)],
                        **ranking.__dict__,
                    }
                    out.write(json.dumps(row) + "\n")
            print(f"{strategy}/{scope}: {len(qs)} questions -> {path.relative_to(PROJECT)}")


def cmd_timing(args: argparse.Namespace) -> None:
    """Time the pipeline on a few development questions; no score is computed (amendment A3)."""
    gold = {r["qid"]: r for r in (json.loads(x) for x in align.GOLD.read_text().splitlines())}
    all_qs = questions.load("development")
    qs = questions.stratified(all_qs, args.n, questions.SEED)
    models = load_models()
    projected = 0.0
    for strategy in chunk.STRATEGIES:
        retriever = Retriever(strategy, *models)
        retriever.rank("warm-up")
        for scope in SCOPES:
            t0 = time.perf_counter()
            for q in qs:
                g = gold[q["qid"]]
                filing = g["filing"] if scope == "filing" else None
                retriever.rank(query_text(g["question"], g["filing"]), filing)
            per_q = (time.perf_counter() - t0) / len(qs)
            projected += per_q * len(all_qs) / 3600
            print(f"{strategy}/{scope}: {per_q:.2f} s/question")
    print(f"projected for {len(all_qs)} questions, all runs: {projected:.2f} h (budget 2 h)")


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    out = {}
    for config in CONFIGS:
        key = {"hybrid_rrf": "fused", "hybrid_rrf_rerank": "reranked"}.get(config, config)
        m: dict[str, float] = {}
        for k in KS:
            s = [score(r[key], [set(g) for g in r["gold"]], k) for r in rows]
            m[f"pass_all@{k}"] = float(np.mean([a for a, _ in s]))
            m[f"recall@{k}"] = float(np.mean([b for _, b in s]))
        stage = {"dense": ["dense"], "bm25": ["bm25"], "hybrid_rrf": ["dense", "bm25"]}.get(
            config, ["total"]
        )
        lat = [sum(r["seconds"][s] for s in stage) for r in rows]
        m["latency_p50_s"] = float(np.percentile(lat, 50))
        m["latency_p95_s"] = float(np.percentile(lat, 95))
        out[config] = m
    return out


def cmd_summary(args: argparse.Namespace) -> None:
    lines = []
    header = None
    for strategy in chunk.STRATEGIES:
        for scope in SCOPES:
            path = run_path(args.role, strategy, scope)
            if not path.exists():
                continue
            rows = [json.loads(x) for x in gzip.open(path, "rt")]
            for config, m in summarize(rows).items():
                if header is None:
                    header = "strategy,scope,config,n," + ",".join(m)
                vals = ",".join(f"{v:.3f}" for v in m.values())
                lines.append(f"{strategy},{scope},{config},{len(rows)},{vals}")
    out = RESULTS / args.role / "retrieval" / "summary.csv"
    out.write_text("\n".join([header, *lines]) + "\n")
    print(out.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.retrieve")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--role", required=True, choices=["development", "evaluation"])
    r.add_argument("--flag", choices=["generation_dev", "ci"])
    r.add_argument("--strategy", nargs="*", default=list(chunk.STRATEGIES))
    r.add_argument("--scope", nargs="*", default=list(SCOPES))
    r.set_defaults(func=cmd_run)
    t = sub.add_parser("timing")
    t.add_argument("--n", type=int, default=20)
    t.set_defaults(func=cmd_timing)
    s = sub.add_parser("summary")
    s.add_argument("--role", required=True, choices=["development", "evaluation"])
    s.set_defaults(func=cmd_summary)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
