# L2 development log

Protocol: [`configs/l2_poc_protocol.yaml`](/configs/l2_poc_protocol.yaml) (l2-poc-v2), section
`development`. Development questions: the 100 Block 3 development questions. Numbers below come
from `make l2-dev` (`python -m ragbench.l2 summary --role development`): no confidence
interval, development only, never compared with the evaluation.

## Qwen: guardrail and regeneration prompt

First answers are the Block 3 `fixed` answers (prompt v4), reused as the protocol says; only the
guardrail steps were run. Exec accuracy uses the L2 relative rule.

| variant | answer rate | exec accuracy | wrong answers | unsourced served | guardrail refusals |
|---|---|---|---|---|---|
| fixed | 0.96 | 0.29 | 0.35 | 0.50 | 0.00 |
| gate_refuse | 0.46 | 0.15 | 0.13 | 0.00 | 0.50 |
| gate_recite | 0.81 | 0.29 | 0.26 | 0.00 | 0.15 |
| gate_full (regeneration v1) | 0.81 | 0.29 | 0.26 | 0.00 | 0.08 |

- Half of the first answers cite a number that is not in the cited chunk. Re-citation (no LLM)
  repairs 35 of these 50; the gate then serves 81 answers and loses no correct one.
- 15 answers still fail after re-citation and get one regeneration. With every prompt version
  tried, none of them became a correct answer.

Regeneration prompt versions (stopping rule: at most 4, best gate_full exec accuracy, ties ->
the shorter prompt). v1 is `qwen/fixed.jsonl`; v2 and v3 are kept in `qwen/history/`.

| version | feedback line | exec accuracy | wrong answers | served |
|---|---|---|---|---|
| v1 | `- 100 cites no chunk` | 0.29 | 0.26 | 0.81 |
| v2 | names a number found in no chunk, and the FinQA constant to write (`const_100`) | 0.29 | 0.27 | 0.82 |
| v3 | for 100, also repeats that a percentage stops at the division | 0.29 | 0.34 | 0.90 |

Most remaining failures are a literal `100` used to scale a percentage (the prompt asks to stop
at the division, and `100` is in no chunk). v2 did not change the model's behaviour (8 of 9 kept
the literal). v3 did: nine more answers were served, and all nine were wrong. The gate had been
refusing answers that were wrong anyway; a feedback that only repairs the sourcing turns those
refusals into wrong answers, the costly error in finance.

Decision: all versions tie on exec accuracy, so **v1, the shortest, is frozen**
(`guardrail.REGEN_PROMPT_VERSION = 1`). A fourth version was not tried: the evidence points at
the answers themselves, not at the feedback.

## Sonnet: pilot and effort

Pilot (`make l2-pilot`, first 10 development questions at each effort): 0.0125 USD per question,
one call, about 2.4 s, every answer grounded. Projected total for the protocol about 22 USD,
under the 45 USD cap (`make l2-cost`). The full development runs resumed after the pilot rows.

Fixed pipeline, 100 development questions, the same prompt v4 as qwen (not re-tuned):

| run | variant | answer rate | exec accuracy | wrong answers | unsourced served | USD / 1,000 q |
|---|---|---|---|---|---|---|
| sonnet-low | fixed | 0.94 | 0.76 | 0.18 | 0.01 | 12.49 |
| sonnet-low | gate_full | 0.94 | 0.76 | 0.18 | 0.00 | 12.65 |
| sonnet-medium | fixed | 0.95 | 0.78 | 0.17 | 0.00 | 12.65 |
| sonnet-medium | gate_full | 0.95 | 0.78 | 0.17 | 0.00 | 12.65 |

- Same retrieval, same prompt: exec accuracy goes from 0.29 (qwen) to 0.76. Block 3 located the
  bottleneck in generation; this is the size of it.
- Sonnet almost never cites a number outside its chunk (1 answer in 100 at effort low, repaired
  by re-citation or regeneration), so the guardrail costs it nearly nothing.
- Effort rule (protocol development.effort): medium gains 2 points (< 5), so **effort low is
  frozen** for the evaluation.

## Sonnet: agent

Block 3 agent unchanged (prompt v1, 6 tool calls, 8,000 tokens), effort low, 100 development
questions:

| system | answer rate | exec accuracy | wrong answers | LLM calls | tool calls | latency p50 / p95 | USD / 1,000 q |
|---|---|---|---|---|---|---|---|
| fixed (gate_full) | 0.94 | 0.76 | 0.18 | 1.01 | 0 | 2.4 s / 3.9 s | 12.65 |
| agentic | 0.96 | 0.77 | 0.19 | 2.13 | 0.13 | 3.6 s / 6.3 s | 26.58 |

- The agent stops at once on almost every question: 0.13 tool calls per question on average, no
  budget exhausted (Block 3 qwen: 4.9 tool calls, 29 budgets exhausted). The stronger model
  judges the fixed top-10 sufficient, which Block 3 measured to be true for 94 % of questions.
- Its cost per question (0.027 USD) is far below the projection taken from the Block 3 token
  ratio; the projected total for the protocol falls to about 8 USD, so study B runs on the 100
  evaluation questions (cost_control rule not triggered).

Spend after development: about 5.2 USD.
