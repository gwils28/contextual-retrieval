[Français](README.fr.md)

# Armor Gestion: sourced answers over full annual reports

An analyst assistant that answers numeric questions over 20 complete 10-K filings (10 companies)
and cites the table cell or paragraph behind every number. Armor Gestion is a fictional client; the
filings are real (SEC EDGAR).

## Results

145 evaluation questions from FinQA, run once under a protocol frozen beforehand
([`configs/protocol.yaml`](configs/protocol.yaml)).

| Question | Result |
|---|---|
| Is all the evidence in the top 20 chunks? | 82 % with naive chunks, 73 % with table-aware chunks |
| Is the answer right? | 66 % with the fixed pipeline, 63 % with the agent (no difference shown) |
| Is the answer served but wrong? | 20 % fixed, 23 % agent |
| Were unsourced numbers served? | none |
| What do 1,000 questions cost? | 19 USD fixed, 40 USD agent (list price) |

Three targets were set before the results:

| Target | Result | Met |
|---|---|---|
| No unsourced number served | 0 | yes |
| Evidence complete in the top 10 for at least 80 % of questions | 76 % | **no** |
| p95 latency of at most 10 s | 3.5 s through the API | yes |

A sourced number is not always the right one. The guardrail checks where each number comes from,
not whether it answers the question, so an analyst must still review the answers.

Decisions: [chunking (ADR-0003)](docs/adr-0003-chunking-full-filings.md),
[agent (ADR-0004)](docs/adr-0004-agent-full-filings.md). Choices made before the evaluation:
[development log](results/development/README.md).

## How it works

1. **Ingestion:** each 10-K is printed to PDF and parsed with Docling into paragraphs and tables.
2. **Indexing:** 200-token chunks with a header (company, year, section), in Postgres with pgvector
   and in OpenSearch (BM25).
3. **Retrieval:** both searches are fused, then a reranker keeps the best 20 of 150 chunks.
4. **Generation:** Claude Sonnet writes the steps of the calculation; code computes the result.
5. **Guardrail:** every number must be written in the chunk it cites. Otherwise code looks for
   the right chunk, and refuses to answer if there is none.

## Run it

Commands run from the repository root. You need Docker, an NVIDIA GPU, and a `.env` file with
`SEC_USER_AGENT` (EDGAR) and `ANTHROPIC_API_KEY` (generation).

```bash
uv sync --all-packages --all-extras
make armor-align       # download, parse and align the filings
make armor-chunk
make armor-index       # starts Postgres and OpenSearch
make armor-api         # http://127.0.0.1:8090 (paid API calls)
curl -s localhost:8090/ask -H 'content-type: application/json' \
  -d '{"question": "what was the percentage change in revenue from 2011 to 2012?", "filing": "UNP/2012"}'
```

`make armor-report` recomputes the tables from the stored runs without any API call.
`make armor-gate` runs the retrieval check used in CI.

## Not done

- LLM-written chunk contexts on the full corpus: dropped to save about 11.5 GPU hours. A partial
  comparison is in the development log.
- Automatic reindexing of new filings, query drift report, and a course for this project.
- Any test with real analysts: the time saved on research was not measured.
