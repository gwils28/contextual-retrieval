[Français](../../fr/05-armor-gestion/README.md)

# L2 - Armor Gestion: a guardrail for sourced numbers, with a local and an API generator

> **Goal of the block.** A client in asset management wants "zero unsourced number": every number
> an answer uses must cite where it comes from. This block builds that rule as a **guardrail** in
> front of the Block 3 pipeline, measures what it costs, and asks how much of that cost depends on
> the **generator**: a local 7B model or an API model (`claude-sonnet-5-5`). It also re-asks the
> Block 3 question, fixed or agentic, with the stronger generator.
>
> **Materials.** This course · notebook:
> [01 guardrail and generators](notebooks/01_guardrail_and_generators.ipynb) ·
> [cheat-sheet](cheatsheet.md) · [exercises](exercises.md) · design dossier
> [`deliverable-2-armor-gestion/`](/deliverable-2-armor-gestion/README.md) ·
> [ADR-0002](/deliverable-2-armor-gestion/adr-0002-sourced-numbers-guardrail.md) · protocol
> [`configs/l2_poc_protocol.yaml`](/configs/l2_poc_protocol.yaml) · results in
> [`results/evaluation/`](/deliverable-2-armor-gestion/results/evaluation/) · development log
> [`results/development/`](/deliverable-2-armor-gestion/results/development/README.md) ·
> reproduce with `make l2`.

> **Results in five lines** (100 new FinQA test questions, run once):
>
> 1. **Without a gate, the 7B serves an unsourced number in 47 % of questions; the API model in
>    2 %.** The gate brings both to 0, by construction.
> 2. **What the gate costs depends on the generator.** The bare gate (check, refuse) halves the
>    7B's answers (0.96 → 0.49 served). Deterministic re-citation recovers most of them (0.83
>    served), for free. For the API model the gate costs almost nothing (0.95 → 0.94).
> 3. **Regeneration added nothing.** With every prompt version tried, it never turned a refused
>    answer into a correct one; one version only turned refusals into wrong answers.
> 4. **The generator is the lever:** 0.37 → 0.75 exec accuracy behind the gate, the only
>    difference the paired tests show (p_holm < 1e-8), at 14 USD instead of about 1 per 1,000
>    questions.
> 5. **The agent still adds nothing** with the strong generator (0.74 vs 0.75): it stops at once,
>    because the fixed top-10 already holds the evidence. ADR-0001 holds.

## 1. The client's problem: provenance is not correctness

Armor Gestion's naive RAG pilot served invented figures. In finance, a wrong number in a client
answer is worse than no answer. The client's rule, "every number cites its cell or sentence", is a
**provenance** requirement: it says *where* a number comes from, not whether the answer is right.

Keep the two apart from the start:

- **Provenance** can be checked mechanically: is the number written in the chunk the answer cites?
  This block enforces it with a gate.
- **Correctness** needs the gold answer: did the program compute the right value? FinQA gives it,
  so we can measure how often a sourced answer is still wrong.

A system can be 100 % sourced and 25 % wrong. Section 6 shows that this is exactly what happens
with a weak generator.

## 2. The guardrail, step by step

The generator is the Block 3 one: it reads 10 numbered chunks and returns the **steps of a
program**, each number copied from a chunk with the id of that chunk (Block 3, section 3). Code
executes the program. The guardrail runs on that output, in four steps:

```
answer ──> 1 check ──grounded──────────────────────────────────────────> serve
              │ not grounded
              ▼
           2 re-cite (no LLM) ──grounded─────────────────────────────────> serve
              │ still not grounded
              ▼
           3 regenerate (1 LLM call, told which numbers fail) ──grounded──> serve
              │ still not grounded                      └─refuses──────> model refusal
              ▼
           4 refuse: "unsourced_refusal", no number served, sent to an analyst
```

1. **Check.** The Block 3 grounding check: every number literal and table row label of the program
   must appear in the chunk it cites.
2. **Re-cite.** A frequent failure is a right number with a wrong chunk id. If the number is
   written in *another* chunk of the context, the citation is moved to the first such chunk. This
   is deterministic: no model call, no new number, only the pointer changes.
3. **Regenerate.** Still failing: the same generator gets one more call, with its answer and the
   list of failing numbers ("5735 is not in chunk 2"). Its new answer goes through steps 1-2 again.
4. **Refuse.** Still failing: nothing is served. The question goes to an analyst.

The protocol compares four **variants**, built from subsets of these steps:

| variant | steps | what it represents |
|---|---|---|
| `fixed` | none | the pipeline without a gate (the pilot, minus table damage) |
| `gate_refuse` | 1 + 4 | the simplest gate: check and refuse |
| `gate_recite` | 1 + 2 + 4 | gate with deterministic repair |
| `gate_full` | 1 + 2 + 3 + 4 | gate with repair and one regeneration (the client spec) |

All four come from **one generation pass**: the first answer, its re-citation and its single
regeneration are stored once, and each variant reads what it needs. The comparison is therefore
paired question by question, and costs one run.

## 3. Two generators, one variable

The question "what does the gate cost?" has no single answer: it depends on how often the
generator cites wrongly. So the protocol runs the same pipeline with two generators:

- `qwen2.5:7b-instruct`, local (Ollama), as in Blocks 2-3;
- `claude-sonnet-5-5`, through the Claude API.

**Everything else is identical:** same questions, same retrieval, same prompts (answer prompt v4,
agent prompt v1), same output schema. The prompts are *not* re-tuned for Claude. That isolates the
generator: any difference comes from the model, not from prompt work. It also means the API
model's numbers are a lower bound.

### Engineering an API generator into a measured pipeline

The package speaks one chat interface (`ChatModel`). `ragbench.claude.AnthropicChat` implements it
for the Messages API, so the Block 3 code runs unchanged. Choices worth knowing:

- **Structured output:** the answer JSON schema goes through `output_config.format`; every object
  in it must say `additionalProperties: false`.
- **Thinking and effort:** on this model thinking cannot be turned off; the `effort` setting
  controls how much the model thinks. The protocol compared `low` and `medium` on development
  questions and kept `low` (rule in section 4).
- **Tool loops:** the agent's tool calls come back as content blocks with ids. The adapter keeps
  the original blocks (thinking included) and sends them back unchanged at the next turn, as the
  API requires. Prompt caching is used only there, where the conversation prefix is re-read at
  every turn; on a one-shot call a cache write would only add cost.
- **No fallback model:** the API can retry a refused request on another model. That would mix two
  models in one arm, so it is off: a refusal is recorded as such.
- **Non-determinism:** the API takes no temperature or seed, so outputs are not bit-reproducible.
  Every request and response is stored (gzipped jsonl); `make l2` scores the stored responses and
  never calls the API. Only the generation step costs money.
- **Cost control:** the runner sums the spend of every stored row and stops before a question if
  the cap (45 USD) is reached. The key lives in `.env`, loaded by `uv run --env-file .env`, never
  read by the code that writes results.

## 4. Protocol: what was frozen, and what development decided

As in every block, the protocol was frozen before any run (`configs/l2_poc_protocol.yaml`). Its
first version (Qwen only, with an HTTP app) was frozen but never run; it was replaced by v2 when an
API budget became available, before any question was drawn. One amendment followed, also before
any API call: the price of cache writes, missing from the frozen price table (A1).

Development used the 100 Block 3 development questions. Two things were decided there, each by a
rule written in advance:

- **The regeneration prompt** (at most 4 versions, best `gate_full` exec accuracy, ties → the
  shorter prompt). Three versions were tried on qwen:

  | version | feedback | exec accuracy | wrong answers | served |
  |---|---|---|---|---|
  | v1 | `- 100 cites no chunk` | 0.29 | 0.26 | 0.81 |
  | v2 | names numbers found in no chunk and the constant to write (`const_100`) | 0.29 | 0.27 | 0.82 |
  | v3 | for 100, repeats that a percentage stops at the division | 0.29 | 0.34 | 0.90 |

  Most failures were a literal `100` used to turn a ratio into a percentage: `100` is in no chunk,
  and the prompt says to stop at the division. v2 did not change the model's behaviour. v3 did:
  nine more answers were served, **all nine wrong**. The gate had been refusing answers that were
  wrong anyway; a feedback that only repairs the citation turns those refusals into wrong answers.
  All versions tie on exec accuracy, so v1 was frozen.

- **The effort level:** `low` unless `medium` gains at least 5 points on the 100 development
  questions. It gained 2 (0.78 vs 0.76): `low` was frozen.

Then the evaluation ran once, on 100 new test questions (disjoint from the 200 of Block 3),
for both generators and both studies. Total API spend, development included: 9.21 USD.

## 5. Metrics

| metric | definition | why |
|---|---|---|
| `unsourced_served_rate` | answers served with at least one number not in its cited chunk | the client's hard SLO (target 0) |
| `answer_rate` | answers served (not refused for any reason) | what the gate costs in coverage |
| `exec_accuracy` | correct answers over **all** questions | the headline; a refusal counts as not correct |
| `wrong_answer_rate` | served, valid program, wrong value | the costly error in finance |
| `served_precision` | correct / served | what an analyst sees when an answer arrives |
| refusals by reason | `insufficient_context` (the model) vs `unsourced_refusal` (the gate) | who said no |
| `citation_location_rate` | served operands located on the page, to a table cell (row, column) or a sentence | can the analyst find the source in one click? |

**A stricter numeric rule.** Block 3 counted an answer correct when
`|pred - gold| <= 0.005 · max(|gold|, 1)`: for answers below 1 (most ratios), that is an absolute
tolerance of 0.005, loose on a ratio of 0.10 (Block 3 course, section 3.1). L2 uses a relative
tolerance: `|pred - gold| <= 0.005 · |gold|`. The Block 3 rule is reported too, for continuity; on
these questions the two differ by at most one answer per arm.

## 6. Results, study A: the guardrail

| generator | variant | served | exec accuracy [95 % CI] | wrong | unsourced served | refusals (model / gate) | precision | USD / 1,000 q |
|---|---|---|---|---|---|---|---|---|
| qwen 7B | fixed | 0.96 | 0.40 [0.31, 0.50] | 0.33 | 0.47 | 0.04 / 0 | 0.42 | 1.17 |
| | gate_refuse | 0.49 | 0.16 [0.09, 0.24] | 0.16 | 0 | 0.04 / 0.47 | 0.33 | 1.17 |
| | gate_recite | 0.83 | 0.37 [0.28, 0.47] | 0.26 | 0 | 0.04 / 0.13 | 0.45 | 1.17 |
| | gate_full | 0.83 | 0.37 [0.28, 0.47] | 0.26 | 0 | 0.13 / 0.04 | 0.45 | 1.33 |
| sonnet | fixed | 0.95 | 0.75 [0.66, 0.83] | 0.20 | 0.02 | 0.04 / 0 | 0.79 | 13.90 |
| | gate_refuse | 0.93 | 0.75 [0.66, 0.83] | 0.18 | 0 | 0.04 / 0.02 | 0.81 | 13.90 |
| | gate_recite | 0.94 | 0.75 [0.66, 0.83] | 0.19 | 0 | 0.04 / 0.01 | 0.80 | 13.90 |
| | gate_full | 0.95 | 0.75 [0.66, 0.83] | 0.20 | 0 | 0.04 / 0 | 0.79 | 14.04 |

### 6.1 The gate works, and its price is set by the generator

Every gated variant serves 0 unsourced numbers: the SLO holds by construction. The price is
coverage. With qwen, 47 of 96 answers cite a number outside its chunk, and the bare gate refuses
all of them: only 49 answers are served. With sonnet, 2 answers out of 95 fail the check.

### 6.2 Re-citation recovers most of the price, for free

Of qwen's 47 unsourced answers, 34 are fixed by re-citation alone: the number was in the context,
under another chunk id. `gate_recite` serves 83 answers, and its exec accuracy (0.37) is within
3 points of the ungated pipeline (0.40). Those 3 points are 3 answers with the right value whose
number is in no chunk of the context: the gate refuses them, as it must (a right number without a
source is exactly what the client forbids). In exchange, 7 points of wrong answers disappear
(0.33 → 0.26; 8 questions vs 1, p = 0.04 before correction, p_holm = 0.51: not shown after Holm).

### 6.3 Regeneration: no gain, as in development

qwen's 13 regenerations gave 9 refusals by the model (`insufficient_context`) and 4 answers still
unsourced. No answer was gained; the refusals only changed owner (the gate's 0.13 became the
model's 0.13 and the gate's 0.04). The extra call cost 13 % more LLM calls and 0.5 s at p95.
With sonnet, regeneration ran once in 100 questions and produced a grounded answer.

### 6.4 The generator is the lever

Behind the same gate, sonnet answers 75 questions correctly and qwen 37: 40 questions only sonnet
solves, 2 only qwen (exact McNemar, p_holm < 1e-8). It is the only significant difference of the
study. Block 3 located the bottleneck in generation (94 % of questions had all their gold facts in
the context); this is the size of that bottleneck.

### 6.5 Sourced does not mean correct

Even with sonnet, about one served answer in five is wrong (0.19-0.20) *and sourced*: the operands
are in the documents, but the choice of operands or the calculation is wrong. The gate cannot see
that. This is the residual risk to explain to the client (section 10).

## 7. Results, study B: fixed or agentic with a strong generator

| system | exec accuracy [95 % CI] | wrong | LLM calls | tool calls | p95 latency | USD / 1,000 q |
|---|---|---|---|---|---|---|
| fixed | 0.75 [0.66, 0.83] | 0.20 | 1.0 | 0 | 3.5 s | 13.90 |
| agentic | 0.74 [0.65, 0.82] | 0.22 | 2.1 | 0.09 | 5.6 s | 26.20 |

ADR-0001 asked to revisit its decision "if the generator changes". With sonnet, the agent stops on
its own, as anticipated, but for a different reason than hoped: it judges the fixed top-10
sufficient (0.09 tool calls per question; the qwen agent made 4.9). The decision holds, now at
1.9× the cost instead of 7.6×. The agent stays in the code, behind a disabled flag, for questions
that would need several documents.

## 8. Latency and cost

| | qwen 7B, local | sonnet, API |
|---|---|---|
| p50 / p95 latency, gate_recite (retrieval + generation) | 3.3 s / 4.2 s | 2.3 s / 3.5 s |
| USD per 1,000 questions | 1.17 (at the API price of the same model) | 13.90 |

Both meet the 10 s p95 SLO. The API model is faster than the local 7B on an 8 GB GPU. Its cost,
about 14 USD per 1,000 questions, is small next to an analyst's time on a wrong answer.

## 9. Deviations from plan and limits

- **The POC was first dropped** (too long), then revived in a lighter form when an API budget
  became available: no HTTP app (latency measured in process), two generators instead of one.
- **Table-aware chunking and the agentic layer, asked by the client, are not in the served
  system:** Blocks 2-3 and study B showed no gain (ADR-0002, section "Decision").
- **100 questions per arm:** confidence intervals of about ±9 points; a non-significant
  difference is "not shown", never "no difference".
- **FinQA pages, not the client's PDFs:** parsing real filings is the first risk of production.
- **One API model at one effort level,** with prompts written for the 7B. A better prompt could
  raise the API model's accuracy; it could not lower the gap with the 7B on these numbers.
- **Development questions share 15 pages with Block 3's evaluation set** (Block 3 limit, reused).

## 10. What to tell a client

- "Zero unsourced number" is achievable today, as a hard gate, with no model in the loop: check
  each number against the chunk it cites, repair the pointer when the number is elsewhere in the
  context, otherwise refuse.
- The gate guarantees **provenance, not correctness.** With the best generator tested, three
  answers in four are right; one in five is sourced and wrong. Show the cited cells next to each
  number and present answers as sourced drafts for the analyst.
- The choice that moves quality is the generator. It is also a data-protection choice: an API
  model receives the question and the retrieved chunks. Settle region, retention and outsourcing
  rules with compliance before production (dossier, section 6).
- Do not pay for complexity the evidence does not support: no agent, no regeneration loop, no
  table-aware chunking on these documents, until a test on the client's own data says otherwise.
