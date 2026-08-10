# ADR-0003: Naive chunks with a metadata header on full 10-K filings

- **Status:** accepted
- **Date:** 2026-12-23
- **Evidence:** [`protocol.yaml`](../configs/protocol.yaml) (armor-v1, amendments A1 to A3),
  [`results/evaluation/`](../results/evaluation/) (145 questions, run once),
  [`results/development/`](../results/development/) (825 questions). Numbers come from
  `make armor-report` and `make armor-contexts-study`.

## Context

The client asked for table-aware chunking. Block 2 found naive chunks better, but on short FinQA
pages. This project asks again on 20 complete annual reports: 21,767 naive or 32,372 table-aware
chunks, all searched together.

Both chunkings get the same header (company, form, fiscal year, section), written from metadata.
Only 12 % of the naive chunks contain their company's name.

## Evidence

`pass_all@k`: every gold fact of the question is in the top-k (hybrid search, then reranker).

| k | naive | table_aware | difference [95 % CI] | p (McNemar, Holm) |
|---|---|---|---|---|
| 5 | 0.648 | 0.531 | -0.117 [-0.179, -0.055] | 0.001 |
| 10 | 0.759 | 0.628 | -0.131 [-0.207, -0.062] | 0.001 |
| 20 (primary) | 0.821 | 0.731 | -0.090 [-0.159, -0.028] | 0.015 |

The development questions show the same gap (0.823 against 0.730 at k = 20).

The result depends on the search configuration. With dense search alone, table-aware chunks are
ahead on the evaluation questions (0.683 against 0.621 at k = 20, not tested). Naive chunks win
through BM25 and the reranker.

## Decision

1. Index **naive 200-token chunks** with the metadata header.
2. Resolve cell citations after generation, from the chunk's table rows. Citing a cell does not
   require table-aware chunks: 98 % of the served table operands point to a cell.
3. Do not add LLM-written contexts for now. In an exploratory comparison on 7 filings (299
   development questions, no reranker), the header raises hybrid pass_all@20 from 0.645 to 0.773 and
   the LLM context raises it to 0.813, a gain whose interval reaches zero.

## Limits

- Table-aware chunks are shorter, so a top-20 carries less text. The protocol fixes k, not the
  number of tokens.
- The likely cause was seen in a few examples and not tested: a table-aware chunk loses the
  sentence that introduces the table, and questions often use its words. Adding that sentence to
  table chunks would be a new design to evaluate.
- LLM contexts were not evaluated on the full corpus. This was a compute budget choice (about
  11.5 more GPU hours). The 7 filings are those an interrupted run had finished, not a random sample.
- The target of 0.80 for pass_all@10 is missed (0.759).

## Revisit when

- table chunks carry their introducing sentence, or both chunkings are compared at equal tokens;
- LLM contexts are computed for the whole corpus.
