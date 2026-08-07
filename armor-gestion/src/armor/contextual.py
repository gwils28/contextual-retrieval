"""Contextual prefixes for every chunk (protocol ``ingestion.contextual_prefix``).

    uv run python -m armor.contextual [--strategy naive table_aware] [--limit N]

One qwen2.5:7b-instruct call per chunk (local Ollama, temperature 0), Block 2 prompt. A full
10-K does not fit the model window, so the "document" is the report header, the section and
the chunk's page (at most 3,000 tokens). Chunks are sent page by page: consecutive prompts share
their document prefix, which Ollama keeps in its cache.

Cache: ``data/contexts/armor/<strategy>__<model>.jsonl`` keyed by chunk id; a run resumes where
it stopped.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from armor import chunk, corpus, parse
from ragbench.contextual import PROMPT, contextualized_text, ollama_generate

MODEL = "qwen2.5:7b-instruct"
CONTEXTS = corpus.ROOT / "data" / "contexts" / "armor"
DOC_TOKENS = 3000
OLLAMA_HOST = os.environ.get("ARMOR_OLLAMA_HOST", "http://127.0.0.1:11435")
WORKERS = 4  # = OLLAMA_NUM_PARALLEL of the compose service


def cache_path(strategy: str) -> Path:
    return CONTEXTS / f"{strategy}__{MODEL.replace(':', '-')}.jsonl"


def load_contexts(strategy: str) -> dict[str, str]:
    path = cache_path(strategy)
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {r["chunk_id"]: r["context"] for r in rows}


def page_texts(tokenize: chunk.Tokenizer) -> dict[tuple[str, int], str]:
    """(filing, page) -> page text (paragraphs and flattened table rows), cut to DOC_TOKENS."""
    out = {}
    for f in corpus.read_filings():
        key = f"{f.ticker}/{f.fiscal_year}"
        elements = parse.load_elements(f"{f.ticker}_{f.fiscal_year}")
        for page, units in chunk.page_units(elements).items():
            text = "\n".join(t for _, t, _ in units)
            offsets = tokenize(text)
            if len(offsets) > DOC_TOKENS:
                text = text[: offsets[DOC_TOKENS - 1][1]]
            out[(key, page)] = text
    return out


def document(c: chunk.Chunk, page_text: str) -> str:
    ticker, year = c.filing.split("/")
    head = f"Company: {chunk.COMPANIES.get(ticker, ticker)}\nReport: Form 10-K, fiscal year {year}"
    section = f"\nSection: {c.section}" if c.section else ""
    return f"{head}{section}\nPage {c.page}:\n{page_text}"


def run(strategy: str, generate, limit: int | None = None) -> None:
    tokenize = chunk.hf_tokenizer()
    pages = page_texts(tokenize)
    done = load_contexts(strategy)
    todo = [c for c in chunk.load_chunks(strategy) if c.id not in done]
    todo.sort(key=lambda c: (c.filing, c.page))
    if limit is not None:
        todo = todo[:limit]
    path = cache_path(strategy)
    path.parent.mkdir(parents=True, exist_ok=True)
    # One worker per page group: prompts of one page share their prefix in one Ollama slot.
    groups = [list(g) for _, g in itertools.groupby(todo, key=lambda c: (c.filing, c.page))]
    lock, done_n, start = threading.Lock(), [0], time.time()

    with path.open("a") as out:

        def work(group: list[chunk.Chunk]) -> None:
            for c in group:
                doc = document(c, pages[(c.filing, c.page)])
                context = generate(PROMPT.format(document=doc, chunk=c.text))
                with lock:
                    out.write(json.dumps({"chunk_id": c.id, "context": context}) + "\n")
                    out.flush()
                    done_n[0] += 1
                    i = done_n[0]
                    if i % 500 == 0 or i == len(todo):
                        rate = (time.time() - start) / i
                        left = (len(todo) - i) * rate / 3600
                        print(
                            f"{strategy}: {i}/{len(todo)} {rate:.2f} s/chunk, ~{left:.1f} h left",
                            flush=True,
                        )

        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(work, groups))


def indexed_text(c: chunk.Chunk, contexts: dict[str, str]) -> str:
    return contextualized_text(contexts[c.id], c.text) if c.id in contexts else c.text


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.contextual")
    parser.add_argument("--strategy", nargs="*", default=list(chunk.STRATEGIES))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    generate = ollama_generate(MODEL, host=OLLAMA_HOST, num_ctx=4096)
    for strategy in args.strategy:
        run(strategy, generate, args.limit)


if __name__ == "__main__":
    main()
