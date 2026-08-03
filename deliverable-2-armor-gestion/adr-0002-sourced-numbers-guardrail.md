# ADR-0002: Serve a number only with its source; the generator is the lever, not the repair loop

- **Status:** accepted
- **Date:** 2026-08-03
- **Context block:** L2 (Armor Gestion client case)
- **Evidence:** [`configs/l2_poc_protocol.yaml`](/configs/l2_poc_protocol.yaml) (l2-poc-v2),
  [`results/evaluation/`](results/evaluation/), development log
  [`results/development/README.md`](results/development/README.md). Every number below comes from
  `make l2` (100 evaluation questions, run once).

## Context

The client's hard requirement is "zero unsourced number": every number an answer uses must cite
where it comes from. Their naive RAG pilot served hallucinated figures. The client spec asked for
table-aware chunking, an agentic retrieval layer and a post-generation grounding check followed by
regeneration or human escalation.

Blocks 2 and 3 already decided part of the architecture: naive chunks with contextual prefixes beat
table-aware chunking on retrieval (Block 2), and the agentic loop showed no gain over the fixed
pipeline (ADR-0001). Block 3 also located the bottleneck in generation: with a 7B generator, half
the answers cite a number that is not in the cited chunk.

L2 measured four guardrail variants with two generators on the same 100 new test questions, same
retrieval (contextual hybrid + rerank, top-10; the gold facts are all in the context for 94 % of
questions):

| generator | variant | answers served | exec accuracy [95 % CI] | wrong answers | unsourced served | USD / 1,000 q | p95 latency |
|---|---|---|---|---|---|---|---|
| qwen2.5:7b (local) | fixed | 0.96 | 0.40 [0.31, 0.50] | 0.33 | 0.47 | 1.17 | 4.2 s |
| | gate_refuse | 0.49 | 0.16 [0.09, 0.24] | 0.16 | 0 | 1.17 | 4.2 s |
| | gate_recite | 0.83 | 0.37 [0.28, 0.47] | 0.26 | 0 | 1.17 | 4.2 s |
| | gate_full | 0.83 | 0.37 [0.28, 0.47] | 0.26 | 0 | 1.33 | 4.7 s |
| claude-sonnet-5-5 (API, effort low) | fixed | 0.95 | 0.75 [0.66, 0.83] | 0.20 | 0.02 | 13.90 | 3.5 s |
| | gate_refuse | 0.93 | 0.75 [0.66, 0.83] | 0.18 | 0 | 13.90 | 3.5 s |
| | gate_recite | 0.94 | 0.75 [0.66, 0.83] | 0.19 | 0 | 13.90 | 3.5 s |
| | gate_full | 0.95 | 0.75 [0.66, 0.83] | 0.20 | 0 | 14.04 | 3.7 s |

Paired tests (exact McNemar, Holm over the 14 tests of study A):

- qwen gate_full vs sonnet gate_full, exec accuracy: +38 points, 40 questions only sonnet solves vs
  2, p_holm < 1e-8. **Shown.**
- every guardrail variant vs `fixed`, within a generator: no difference shown. For qwen the gate
  loses 3 correct answers (correct value, number not in the context) and removes 7 points of wrong
  answers (8 vs 1 discordant, p = 0.04, p_holm = 0.51: not shown after correction).

## Decision

1. **The guardrail is a hard gate in front of every answer, with deterministic re-citation:**
   check, re-cite, refuse (`gate_recite`). No number reaches the analyst without a chunk that
   contains it, and 96 % (qwen) to 98 % (sonnet) of served operands are located on the page, to a
   table cell or a sentence. The SLO "zero unsourced number" is met by construction for both
   generators.
2. **The regeneration step is not adopted.** On qwen, its 13 regenerations produced 9 model
   refusals and 4 answers still unsourced: no answer gained, 13 % more LLM calls, +0.5 s at p95.
   During development, a feedback that did repair the sourcing turned refusals into wrong answers
   (v3: nine more answers served, all wrong). On sonnet it ran once in 100 questions. The burden of
   proof is on the extra step; it shows nothing.
3. **The generator is the lever.** Swapping the 7B for an API model of the Sonnet class, with the
   same retrieval and the same prompt, takes exec accuracy from 0.37 to 0.75 behind the gate and
   makes the gate almost free (it refuses 1 answer in 100 instead of 13 to 47). It costs about
   14 USD per 1,000 questions instead of about 1.
4. **Fixed pipeline, agent behind a disabled flag** (ADR-0001 confirmed with the strong generator,
   see its addendum). Naive contextual chunks, not table-aware chunking (Block 2). This diverges
   from the client spec, which asked for "table-aware + agentic": the evidence of this project
   says neither pays on these documents.

## Consequences

- **What the client gets:** behind the gate, three answers in four are right and every number is
  traceable to a cell or a sentence. One answer in five is still wrong *and sourced*: the operands
  exist in the documents, the calculation or the choice of operands is wrong. The gate guarantees
  provenance, not correctness. The product must present answers as sourced drafts for an analyst,
  with the cited cells shown, never as checked figures.
- **With the local 7B,** the same gate serves 83 % of questions with 45 % precision: not acceptable
  for analysts. A local model is only an option if a stronger open model is validated with this
  same protocol (`make l2` with another generator).
- **Data protection:** an API generator sends document chunks and questions to a third party. The
  dossier (section 6) lists what must be settled before production: processing region, retention,
  contract terms, and the AMF outsourcing rules.
- **Cost:** about 14 USD per 1,000 questions at list price, plus retrieval on our own hardware. For
  a team asking a few thousand questions a month, the API bill is a few tens of USD.
- **Limits:** 100 questions per arm (CIs of ±9 points); FinQA pages, not the client's PDFs; one
  API model at one effort level; latency measured from one machine, network included.
