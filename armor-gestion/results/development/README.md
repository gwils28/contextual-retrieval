# Armor Gestion development log

Development questions only. Choices made here are frozen before the single evaluation run.

## Retrieval (2026-12-23, amendment A3)

`make armor-timing`: 0.83 h projected for all runs, under the 2 h budget, so all 825 development
questions are used. `make armor-retrieve-dev` writes `retrieval/summary.csv`.

`pass_all`, `hybrid_rrf_rerank`:

| scope | chunking | @5 | @10 | @20 |
|---|---|---|---|---|
| pooled | naive | 0.605 | 0.732 | **0.823** |
| pooled | table_aware | 0.504 | 0.613 | 0.730 |
| filing | naive | 0.662 | 0.787 | 0.864 |
| filing | table_aware | 0.559 | 0.688 | 0.790 |

- **Choice:** `naive` for generation (primary metric: pass_all@20, pooled, reranked).
- Likely cause, seen in a few examples and not tested: table-aware chunks separate a table from
  the sentence that introduces it, and FinQA questions often use the words of that sentence.
- Table-aware chunks are shorter, so a top-20 carries less text. This accounts for part of the gap.
- The reranker improves naive pooled retrieval at every k. With the filing filter, BM25 alone is
  as good or better at k = 5 and k = 20.

## LLM contexts (exploratory, no decision depends on it)

`make armor-contexts-study` writes `contexts_study/summary.csv`: 7 filings, 299 questions, naive
chunks, no reranker. Hybrid pass_all@20: plain 0.645, header 0.773, header + LLM context 0.813.
The header brings most of the gain. The context adds a smaller one, clear for BM25 at k = 10 and
20 and uncertain for dense and hybrid (intervals reach zero). The 7 filings are not a random sample.

## CI gate

Fixture built with `python -m armor.ci_gate build --strategy naive`; baseline pass_all@10 0.600 on
30 questions (hybrid without reranker, reduced corpus with hard negatives).

## Generation (2026-12-23)

`make armor-gen-dev STRATEGY=naive`: 100 questions, Sonnet effort low, prompt version 4 (Block 3,
unchanged), 5.74 USD in total. `make armor-rescore-dev STRATEGY=naive` recomputes
`generation/summary.csv` from the stored answers.

| system | exec accuracy | wrong answers served | insufficient context | unsourced refusals | unsourced served | USD / 1,000 |
|---|---|---|---|---|---|---|
| fixed | 0.41 | 0.38 | 17 | 4 | 0 | 17.4 |
| agentic | 0.42 | 0.40 | 14 | 4 | 0 | 40.0 |

Two harness fixes were made during these runs. Neither changes the prompt or a stored raw answer:

- Naive chunks carry no `parent_table`, so `table_read` returned one chunk and table steps could
  not run. Tables now come from the chunk's units. Fixed before the agentic run, except for its
  5 pilot questions, which made no tool call.
- A number copied as `1,120` was split at the comma and refused by the guardrail. Thousands
  separators are now dropped before the guardrail; all stored answers were rescored.

## API latency (2026-12-23)

`make armor-api`, then `make armor-latency`: 100 development questions sent one at a time to the
fixed pipeline. End-to-end p50 2.5 s, p95 3.5 s (`api_latency.json`). Measured on one machine
without concurrent requests, after the evaluation; no choice depends on it.
