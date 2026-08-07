"""Analyst-facing API (protocol ``serving_and_mlops``).

    uv run --env-file .env uvicorn armor.service:app --port 8090

- ``POST /ask`` {"question": ..., "company": "UNP" (optional, ticker), "filing": "UNP/2012"
  (optional filter)} -> the answer value with every operand and its source cell or paragraph,
  or a refusal with its reason.
- ``GET /health``; ``GET /metrics`` (Prometheus text).

Pipeline per request: hybrid retrieval (pgvector + OpenSearch, RRF, 150 deep) -> reranker
(local, or the reranker service when ``ARMOR_RERANKER_URL`` is set) -> top-20 -> generator ->
guardrail (gate_recite) -> cell citations. The agentic loop sits behind ``ARMOR_AGENTIC=1``
(off by default, ADR-0001). Every request is logged as one JSON line (``ARMOR_REQUEST_LOG``).
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

from armor import agent as A
from armor import chunk, generate, retrieve
from ragbench import generation as G

STRATEGY = os.environ.get("ARMOR_STRATEGY", "naive")
AGENTIC = os.environ.get("ARMOR_AGENTIC", "0") == "1"
# Reranker score under which a top-1 chunk counts as "no chunk above the threshold" (a weak
# retrieval signal for monitoring, not a gate).
NO_CHUNK_THRESHOLD = float(os.environ.get("ARMOR_NO_CHUNK_THRESHOLD", "0.0"))
REQUEST_LOG = Path(os.environ.get("ARMOR_REQUEST_LOG", "armor-gestion/logs/requests.jsonl"))

REQUESTS = Counter("armor_requests_total", "Questions received")
OUTCOME = Counter("armor_guardrail_outcome_total", "Guardrail outcome", ["outcome"])
VIOLATIONS = Counter(
    "armor_grounding_violations_total", "Served answers with an unsourced number (must stay 0)"
)
NO_CHUNK = Counter("armor_no_chunk_above_threshold_total", "Top-1 reranker score under threshold")
TOP1 = Histogram(
    "armor_reranker_top1_score", "Top-1 reranker score", buckets=(-8, -4, -2, 0, 2, 4, 8, 12)
)
LATENCY = Histogram(
    "armor_latency_seconds",
    "Latency by stage",
    ["stage"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
TOKENS = Counter("armor_llm_tokens_total", "LLM tokens", ["kind"])
COST = Counter("armor_cost_usd_total", "Generator cost in USD")

STATE: dict = {}


class RemoteReranker:
    """Same ``predict`` interface as a CrossEncoder, backed by the reranker service."""

    def __init__(self, url: str):
        import httpx

        self.http = httpx.Client(base_url=url, timeout=60)

    def predict(self, pairs, batch_size=32, show_progress_bar=False):
        response = self.http.post("/rerank", json={"pairs": [list(p) for p in pairs]})
        response.raise_for_status()
        return response.json()["scores"]


def load_state() -> None:
    from sentence_transformers import SentenceTransformer

    from ragbench.claude import AnthropicChat

    embedder = SentenceTransformer(retrieve.index.EMBED_MODEL, device="cuda")
    url = os.environ.get("ARMOR_RERANKER_URL")
    reranker = RemoteReranker(url) if url else retrieve.load_models()[1]
    chunks = chunk.load_chunks(STRATEGY)
    retriever = retrieve.Retriever(STRATEGY, embedder, reranker)
    STATE.update(
        chunks=chunks,
        retriever=retriever,
        llm=AnthropicChat(generate.MODEL, effort=generate.EFFORT),
        box=generate.toolbox(retriever, chunks) if AGENTIC else None,
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not STATE:
        load_state()
    yield


app = FastAPI(title="Armor Gestion analyst assistant", lifespan=lifespan)


class Ask(BaseModel):
    question: str
    company: str | None = None  # ticker, named in the query as the analyst would
    filing: str | None = None  # "UNP/2012": restrict retrieval to one report


def describe(element: str | None) -> dict:
    """Human-readable source of an element id (page, row label, column header)."""
    if element is None:
        return {}
    kind, tag, *rest = element.split(":")
    if kind == "p":
        return {"kind": "paragraph", "page": int(rest[0])}
    rows = generate.tables_of(tag)[f"t:{tag}:{rest[0]}"]
    row = rows[int(rest[1])]
    out = {"kind": "table_row" if len(rest) == 2 else "table_cell", "row": row[0] if row else ""}
    if len(rest) == 3:
        col = int(rest[2])
        out["column"] = next((r[col] for r in rows if col < len(r) and r[col]), "")
    return out


def answer(req: Ask) -> dict:
    chunks, retriever, llm = STATE["chunks"], STATE["retriever"], STATE["llm"]
    ticker = req.company or (req.filing.split("/")[0] if req.filing else None)
    query = f"{chunk.COMPANIES.get(ticker, ticker)}: {req.question}" if ticker else req.question
    t0 = time.perf_counter()
    ranking = retriever.rank(query, req.filing)
    for stage in ("dense", "bm25", "rerank"):
        LATENCY.labels(stage).observe(ranking.seconds[stage])
    top1 = ranking.rerank_scores[0] if ranking.rerank_scores else float("-inf")
    TOP1.observe(top1)
    if top1 < NO_CHUNK_THRESHOLD:
        NO_CHUNK.inc()
    context, agent_info = ranking.reranked, None
    t1 = time.perf_counter()
    if AGENTIC:
        state = A.gather(llm, STATE["box"], query, context)
        context = state["pool"]
        agent_info = {"tool_calls": state["tool_calls"], "stop": state["stop"]}
    row = generate.answer_row(llm, query, "0", context, chunks)
    t2 = time.perf_counter()
    LATENCY.labels("generation").observe(t2 - t1)
    LATENCY.labels("total").observe(t2 - t0)
    usage = llm.take_totals()
    from ragbench.claude import usd

    cost = usd(usage, generate.PRICES)
    COST.inc(cost)
    for kind in ("input_tokens", "output_tokens"):
        TOKENS.labels(kind).inc(usage.get(kind, 0))
    outcome = row["refusal"] or (
        "recited" if row["gate"]["recited"] and not row["gate"]["grounded"] else row["status"]
    )
    OUTCOME.labels(outcome).inc()
    texts = [generate.reader_text(chunks[i]) for i in context]
    if not row["refusal"] and G.parse_answer(row["served"]).status == "answer":
        if not G.is_grounded(G.parse_answer(row["served"]), texts):
            VIOLATIONS.inc()  # cannot happen behind the gate; counted to prove it
    sources = []
    for cite in row["citations"]:
        c = chunks[context[cite["chunk"] - 1]]
        sources.append({**cite, "filing": c.filing, "page": c.page, **describe(cite["element"])})
    result = {
        "status": row["refusal"] or row["status"],
        "value": row["value"] if not row["refusal"] else None,
        "program": G.parse_answer(row["served"]).program if not row["refusal"] else "",
        "sources": sources,
        "guardrail": {
            "first_answer_grounded": row["gate"]["grounded"],
            "recited": row["gate"]["recited"],
            "outcome": outcome,
        },
        "retrieval": {"top1_reranker_score": top1, "filter": req.filing},
        "agent": agent_info,
        "latency_s": {
            "retrieval": round(t1 - t0, 3),
            "generation": round(t2 - t1, 3),
            "total": round(t2 - t0, 3),
        },
        "cost_usd": round(cost, 5),
    }
    REQUEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with REQUEST_LOG.open("a") as f:
        f.write(
            json.dumps(
                {
                    "ts": time.time(),
                    "question": req.question,
                    "company": ticker,
                    "filing": req.filing,
                    "context": context,
                    **result,
                }
            )
            + "\n"
        )
    return result


@app.post("/ask")
def ask(req: Ask) -> dict:
    REQUESTS.inc()
    if not req.question.strip():
        raise HTTPException(422, "empty question")
    return answer(req)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "strategy": STRATEGY,
        "agentic": AGENTIC,
        "index": retrieve.index.physical_name(STRATEGY),
    }


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
