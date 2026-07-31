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

## Sonnet

Not run yet: pilot (10 questions, effort low and medium), then the 100 development questions.
