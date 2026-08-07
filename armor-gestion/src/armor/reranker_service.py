"""Reranker endpoint (protocol ``serving_and_mlops.stack``): the cross-encoder behind HTTP.

    uv run uvicorn armor.reranker_service:app --port 8091

``POST /rerank`` {"pairs": [[query, passage], ...]} -> {"scores": [...]}. Keeping the GPU model
in its own process lets the API scale without loading a model per worker.
"""

from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel

from armor import retrieve

app = FastAPI(title="Armor reranker")
MODEL: dict = {}


class Pairs(BaseModel):
    pairs: list[list[str]]


def model():
    if "m" not in MODEL:
        import torch
        from sentence_transformers import CrossEncoder

        MODEL["m"] = CrossEncoder(
            retrieve.RERANK_MODEL,
            device=os.environ.get("ARMOR_RERANKER_DEVICE", "cuda"),
            max_length=512,
            model_kwargs={"torch_dtype": torch.float16},
        )
    return MODEL["m"]


@app.post("/rerank")
def rerank(body: Pairs) -> dict:
    pairs = [(q, p) for q, p in body.pairs]
    scores = model().predict(pairs, batch_size=32, show_progress_bar=False) if pairs else []
    return {"model": retrieve.RERANK_MODEL, "scores": [float(s) for s in scores]}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": retrieve.RERANK_MODEL}
