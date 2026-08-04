[Français](../../fr/05-armor-gestion/cheatsheet.md)

# L2 - Cheat-sheet: sourced-numbers guardrail

Back to the [course](README.md).

## Provenance vs correctness

- **Provenance:** is each number written in the chunk it cites? Checkable without the gold answer.
- **Correctness:** is the computed value the gold one? Needs the gold answer.
- A gate enforces provenance. It never makes a wrong answer right; it can only refuse.

## The four steps

| step | what | LLM call? |
|---|---|---|
| 1 check | every number / row label of the program is in its cited chunk | no |
| 2 re-cite | number found in another context chunk -> move the citation there | no |
| 3 regenerate | one new call, told which numbers fail | yes (1) |
| 4 refuse | `unsourced_refusal`, nothing served, analyst queue | no |

Variants: `fixed` (none) · `gate_refuse` (1+4) · `gate_recite` (1+2+4) · `gate_full` (1+2+3+4).
All composed from **one** generation pass: paired comparison, one run.

## Key numbers (100 evaluation questions)

| | qwen 7B | sonnet |
|---|---|---|
| unsourced served without gate | 0.47 | 0.02 |
| served: fixed / gate_refuse / gate_recite | 0.96 / 0.49 / 0.83 | 0.95 / 0.93 / 0.94 |
| exec accuracy behind the gate | 0.37 | 0.75 |
| wrong answers behind the gate | 0.26 | 0.19 |
| USD per 1,000 questions | 1.17 | 13.90 |

- Re-citation fixes 34 of qwen's 47 unsourced answers.
- Regeneration: 13 calls -> 9 model refusals, 4 still unsourced, 0 answers gained.
- Generator gap behind the gate: +38 points, the only significant difference (p_holm < 1e-8).
- Study B (sonnet): fixed 0.75 vs agentic 0.74; 0.09 tool calls per question. ADR-0001 holds.

## Lessons

- The price of a gate is set by the generator's citation errors, not by the gate.
- Repair the pointer, not the answer: deterministic re-citation is free and safe.
- A repair that fixes only the citation can turn a refusal into a wrong answer (regeneration v3).
- Isolate one variable: same prompts for both generators, so the gap is the model's.
- API results are not reproducible bit for bit: store every response, score from storage.
- Cap the spend in code, and keep the key out of the code (`.env`, `uv run --env-file`).

## Metrics to remember

- `unsourced_served_rate` (SLO 0) · `answer_rate` · `exec_accuracy` (over all questions) ·
  `wrong_answer_rate` · `served_precision` (correct / served) · refusals by reason ·
  `citation_location_rate`.
- Relative numeric rule: `|pred - gold| <= 0.005 · |gold|` (Block 3: `0.005 · max(|gold|, 1)`).

## Glossary (EN -> FR)

| English | Français | Definition |
|---|---|---|
| guardrail | garde-fou | check run on every answer before it is served |
| provenance | provenance | where a number comes from (chunk, cell, sentence) |
| hard gate | barrière stricte | a failing answer is never served |
| re-citation | re-citation | moving a citation to the chunk that contains the number, no LLM call |
| regeneration | régénération | one new generator call with feedback on the failing numbers |
| unsourced refusal | refus pour absence de source | the gate's refusal, distinct from the model's `insufficient_context` |
| served precision | précision des réponses servies | correct answers among the answers served |
| citation location | localisation de la citation | the table cell (row, column) or sentence of a served number |
| effort (API) | effort (API) | setting of how much the API model thinks before answering |
| structured output | sortie structurée | output constrained by a JSON schema (`output_config.format`) |
| fallback model | modèle de repli | another model the API may use after a refusal (off here) |
| spend cap | plafond de dépense | API budget after which the runner stops |
| replay | rejeu | scoring stored responses without calling the model again |
