# ADR-0004: The fixed pipeline stays the default on full 10-K filings

- **Status:** accepted
- **Date:** 2026-12-23
- **Evidence:** [`protocol.yaml`](../configs/protocol.yaml) (armor-v1),
  [`results/evaluation/`](../results/evaluation/) (145 questions, run once). Numbers come from
  `make armor-report`.

## Context

ADR-0001 kept the fixed pipeline on FinQA pages, where retrieval rarely fails. On full filings it
fails more often (pass_all@20 = 0.821), which gives an agent more room to help. The agent starts
from the same top-20 and can search by keyword, search by meaning or read a whole table, with at
most 6 tool calls. Both systems use `claude-sonnet-5-5` (effort low) and the same guardrail.

## Evidence

| system | exec accuracy [95 % CI] | wrong answers | evidence complete | unsourced served | USD / 1,000 | generation p95 |
|---|---|---|---|---|---|---|
| fixed | 0.655 [0.579, 0.731] | 0.200 | 0.821 | 0 | 18.7 | 3.1 s |
| agentic | 0.634 [0.559, 0.710] | 0.234 | 0.828 | 0 | 39.6 | 6.9 s |

Four questions are solved only by the fixed system and one only by the agent (exact McNemar,
p_holm = 0.75): no difference is shown. The agent costs 2.1 times as much. It makes no tool call
on 116 of 145 questions, and its searches barely complete the evidence (0.821 to 0.828).

## Decision

1. **Fixed is the default.** The agent stays behind `ARMOR_AGENTIC=1`, off by default.
2. **The guardrail stays in front of every answer** (ADR-0002). No unsourced number was served.

## Consequences

- One answer in five is wrong although every number in it is sourced. The guardrail guarantees
  where a number comes from, not that it answers the question. Answers must be shown to the
  analyst as drafts, with their cited cells.
- The agent judges the evidence sufficient too easily. Missing evidence is not what it detects.

## Limits

- 145 questions: a small effect in either direction could go unseen.
- FinQA questions were written for one page. On a pooled corpus, some do not say which year,
  subsidiary or table they mean, and some reference answers look wrong. Accuracy is therefore a
  measure on this benchmark, not an estimate of accuracy on analysts' questions.
- FinQA rarely asks for facts from several documents, which is where an agent should help most.

## Revisit when

- questions need evidence from several reports;
- the agent gets a reliable signal that evidence is missing.
