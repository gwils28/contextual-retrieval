# L2 - Armor Gestion: design dossier

Armor Gestion (fictional) is a regional asset manager. Its analysts spend about 30 % of their time
searching annual reports, earnings releases and regulatory documents. A naive RAG pilot served
hallucinated figures. The client wants **40 % less research time and zero unsourced number**:
every number of an answer cites the cell or the sentence it comes from.

This dossier designs the production system and reports the local proof of concept (POC) that
measured its two key choices. Course material (English and French):
[`course/en/05-armor-gestion/`](/course/en/05-armor-gestion/) ·
[`course/fr/05-armor-gestion/`](/course/fr/05-armor-gestion/).

| Document | Content |
|---|---|
| [ADR-0002](adr-0002-sourced-numbers-guardrail.md) | Guardrail design and generator choice |
| [ADR-0001](/blocks/03-system-design/adr-0001-fixed-vs-agentic.md) + addendum | Fixed pipeline vs agentic loop |
| [`configs/l2_poc_protocol.yaml`](/configs/l2_poc_protocol.yaml) | Protocol, frozen before any run |
| [`results/evaluation/`](results/evaluation/) | Single evaluation run (`make l2`) |
| [`results/development/`](results/development/README.md) | Development log |

## 1. What was measured (POC, 100 FinQA test questions, run once)

| | local 7B (qwen2.5:7b) | API model (claude-sonnet-5-5, effort low) |
|---|---|---|
| exec accuracy behind the gate [95 % CI] | 0.37 [0.28, 0.47] | 0.75 [0.66, 0.83] |
| answers served | 0.83 | 0.94 |
| wrong answers served (sourced but wrong) | 0.26 | 0.19 |
| unsourced numbers served | 0 (0.47 without gate) | 0 (0.02 without gate) |
| served operands located on the page | 96 % | 98 % |
| latency p50 / p95 (retrieval + generation) | 3.3 s / 4.2 s | 2.3 s / 3.5 s |
| USD per 1,000 questions | 1.17 (API price of the same model) | 13.90 |

The generator gap (+38 points) is the only difference the paired tests show (p_holm < 1e-8).
The gate itself costs the strong generator nothing measurable; the regeneration step adds nothing
for either (ADR-0002). The agentic loop adds nothing either, even with the strong generator
(ADR-0001 addendum). Total API spend of the POC, development included: 9.21 USD.

## 2. Architecture

```
                  offline, at each new filing                        online, per question
 PDF filings ──> parse (pages, tables) ──> chunk 200 tokens ──┐
                                           + LLM context      │   question + company
                                             prefix (cached)  │          │
                                                              ▼          ▼
                                         BM25 index + vector index ──> hybrid (RRF) ──> reranker
                                                                                       top-10
                                                                                         │
                     analyst UI <── answer + cited cells <── guardrail <── generator <───┘
                     (sourced draft)      or refusal         check, re-cite,   program steps,
                                                             refuse            each number cites
                                                                               its chunk; code
                                                                               computes
```

| Component | POC (built, local) | Production (designed) |
|---|---|---|
| Parsing | FinQA pages (already parsed) | PDF parser keeping tables as rows (Docling or Unstructured class), checked on a sample of client filings |
| Chunking | naive 200 tokens + Qwen context prefix | same; contexts written once per filing with prompt caching |
| Lexical index | BM25 in memory | OpenSearch |
| Vector index | cached bge embeddings in memory | pgvector or Qdrant, EU-hosted |
| Reranker | bge-reranker-v2-m3 on a local GPU | same model behind an internal endpoint (GPU) |
| Generator | qwen2.5:7b (Ollama) or claude-sonnet-5-5 | API model of the Sonnet class (section 6), structured output |
| Guardrail | `ragbench.guardrail`: check, re-cite, refuse | same code, a service step; refusals routed to an analyst queue |
| Agentic loop | LangGraph, behind a disabled flag | kept disabled; re-tested if questions start spanning several documents |
| Serving | in-process calls | FastAPI service, one endpoint per question, async |

Choices that diverge from the client spec, and why (evidence in Blocks 2-3 and L2):

- **Naive contextual chunks, not table-aware chunking:** on FinQA, table-aware chunking retrieved
  worse with every layer (`pass_all@10` 0.811 vs 0.944, Block 2): one chunk per row spreads a
  question's evidence over more chunks, and all of them must be found. To re-check on the
  client's PDFs during week 1.
- **No agentic layer by default:** no gain shown with either generator, at 1.9× to 7.6× the cost.
- **No regeneration loop:** it never turned a refused answer into a correct one.

## 3. SLOs

| SLO | Target | POC result | How it is enforced in production |
|---|---|---|---|
| Unsourced numbers served | 0 (hard gate) | 0 with both generators | the guardrail runs on every answer; a failing answer is never shown |
| Retrieval: gold facts in context (`pass_all_ctx`) | ≥ 0.90 | 0.94 | weekly run of the golden set; alert under 0.90 |
| Latency p95 | ≤ 10 s | 3.5 s (API), 4.7 s (local) | measured per request; alert above 10 s |
| Research time | -40 % | not measurable in a POC | shadow then A/B study with analysts (week 4) |
| Wrong answers served | (new) report, no target yet | 0.19 (API) | sample review by analysts; target to set after the shadow study |

The last line is the main finding for the client: the gate guarantees provenance, not correctness.
One served answer in five is sourced and wrong. The UI must show the cited cells next to each
number so that the analyst checks the calculation in seconds.

## 4. Costs

Per 1,000 questions at list price (POC measurement):

| Item | Local 7B | API model |
|---|---|---|
| Generation | 0 (own GPU; 1.17 USD at the API price of the same model) | 13.90 USD |
| Retrieval (embeddings, BM25, reranker) | own GPU, ~0.47 s per question | same |
| Contextual prefixes (one-time per filing) | one LLM call per chunk (1,702 calls for 380 pages in Block 2) | idem, or a small API model with prompt caching |

For a team asking 5,000 questions a month, the API generator costs about 70 USD a month. The
cost that matters is the analysts' time on wrong answers, not the API bill.

## 5. Observability and monitoring

- **Per request:** retrieval scores (top-1 reranker score, share of questions with no chunk above
  a threshold), guardrail outcome (served / re-cited / refused), latency by stage, tokens and cost.
- **Quality, sampled:** analysts flag wrong answers; each flagged question goes to the golden set
  (failure -> golden set loop) with its expected program.
- **Gate violations:** must stay at 0; any served number not found in its chunk is an incident.
- **Re-indexing triggers:** new filings (quarterly), a new embedding or reranker version (full
  re-index and golden-set run before switching), a new generator version (re-run `make l2`-style
  evaluation before switching: generator changes move accuracy most).
- **Drift:** distribution of query embeddings and of top-1 reranker scores, compared month to month.

## 6. Data protection and compliance (AMF / GDPR)

To settle with the client's compliance officer before production; this is a checklist, not legal
advice.

- **What leaves the perimeter with an API generator:** the question and the 10 retrieved chunks,
  for each request. Public filings carry little risk; internal research notes and client data do.
- **GDPR:** a data processing agreement with the provider (art. 28); processing region and any
  transfer outside the EU (chapter V); retention of prompts and outputs by the provider; no
  personal data in questions unless needed (minimization).
- **Financial regulation:** using an external model provider for analyst support is ICT
  outsourcing; DORA (Regulation (EU) 2022/2554) third-party risk rules and the ESMA cloud
  outsourcing guidelines apply, with an exit plan.
- **Options if the API is not allowed for some documents:** an EU-hosted deployment of the same
  model through a cloud platform that offers it in EU regions, or a stronger open model hosted on
  premises. Either must pass this protocol before use: the 7B tested here does not meet the bar.
- **Audit trail:** every answer is stored with its chunks, cited cells, guardrail outcome and model
  version (the POC already logs each API request and response).

## 7. One-month plan

| Week | Deliverable | Exit criterion |
|---|---|---|
| 1 | Parse a sample of client filings; chunk + contextual prefixes; BM25 + vector indexes; client golden set started (50 questions with expected programs) | retrieval `pass_all_ctx` measured on client documents |
| 2 | Reranker endpoint; generator with structured output; guardrail service; compliance decision on the generator (section 6) | gate violations 0 on the golden set |
| 3 | Evaluation harness in CI (retrieval and generation scored separately); analyst UI showing cited cells | CI gate on `pass_all_ctx` and gate violations |
| 4 | Shadow run with analysts, then A/B on research time; dashboards; AMF review; go / no-go | research time measured; wrong-answer rate reviewed |

## 8. Risks and open questions

- **Client PDFs are not FinQA pages:** table extraction quality decides everything downstream.
  Measured in week 1 before any other investment.
- **Sourced but wrong answers (19 %):** the main residual risk. Mitigations: show cited cells,
  sample review, and a confidence signal to be found on development data (none separated right
  from wrong in Block 3).
- **Generator lock-in and versions:** the generator is the lever; a version change must go through
  the evaluation before release.
- **Statistical limits:** 100 questions per arm, CIs of ±9 points; one API model at one effort.
