[Français](../../fr/05-armor-gestion/exercises.md)

# L2 - Exercises

Try each question before opening the answers at the bottom. Numbers come from
[`results/evaluation/`](/deliverable-2-armor-gestion/results/evaluation/) (`make l2`).

## Control questions

**Q1.** The client asks for "zero unsourced number". Explain why a system can meet this
requirement and still serve wrong figures. Give the L2 number that shows it.

**Q2.** Why does the protocol compute the four guardrail variants from one generation pass instead
of four runs? Give two reasons.

**Q3.** Re-citation changes the chunk id of an operand, never its value. Why is it safe to do
without asking the model? In which case would it be unsafe?

**Q4.** With qwen, `gate_recite` has an exec accuracy 3 points below `fixed`. What are those 3
questions, and should the gate serve them?

**Q5.** The prompts were not re-tuned for Claude. What does this choice buy, and what does it cost
in the interpretation of the API model's numbers?

**Q6.** Why does the Claude adapter use prompt caching for the agent loop but not for the fixed
pipeline?

**Q7.** Regeneration prompt v3 served nine more answers on the development questions, and exec
accuracy did not move. Explain, and say why this argues against regeneration in finance.

**Q8.** In study B, the sonnet agent makes 0.09 tool calls per question; the qwen agent of Block 3
made 4.9. Both show no gain over fixed. Are the two "no gain" results explained the same way?

## Exercises

**E1 (by hand).** A context has two chunks: chunk 1 "Net revenue was $ 1,250 million in 2018 and
$ 1,100 million in 2017." and chunk 2 "Headcount grew 4 % in 2018.". The model answers
`subtract(1250, 1100)` citing chunk 2 for 1250 and chunk 1 for 1100, then `divide(#0, 1100)` and
`multiply(#1, 100)` with `100` cited to chunk 0. Apply steps 1 and 2. Is the answer grounded after
re-citation? What would v1 of the regeneration feedback say?

**E2 (code).** Using `ragbench.guardrail`, reproduce E1: build the JSON answer, call `recite` and
`problems`, and check with `generation.is_grounded`.

**E3 (reading results).** From `summary.csv`, compute for qwen the number of answers served by
`gate_refuse` and by `gate_recite`, then the share of the gate's refusals that re-citation
recovers.

**E4 (cost).** The client expects 5,000 questions a month. Using the measured cost per 1,000
questions, compare the monthly generation cost of `gate_recite` with sonnet and with the agentic
system. Then say which number matters more to the client than this bill.

**E5 (design).** Propose one signal, computable without the gold answer, that could flag sourced
but wrong answers. Say how you would test it without biasing the evaluation.

---

## Answers

**A1.** The gate checks provenance (the number is written in the cited chunk), not correctness
(the program computes the gold value). An answer can use real numbers from the documents and still
pick the wrong ones or combine them wrongly. With sonnet behind the gate, 0 unsourced numbers are
served and the wrong-answer rate is still 0.19-0.20.

**A2.** (1) The comparison is paired: every variant sees exactly the same first answers, so the
differences come from the gate alone, not from a different sample of the model's outputs (the API
is not deterministic). (2) Cost: one generation pass and at most one regeneration per question,
instead of four full runs.

**A3.** The value is unchanged and it is verified to be written in the new chunk; the only change
is a pointer that the model got wrong. It would be unsafe if the same number appeared in several
chunks with different meanings (for example 120 as a 2017 revenue and 120 as a headcount): the
first chunk containing it may not be the one the model used. The POC takes the first chunk in
context order, and the citation location makes the choice visible to the analyst.

**A4.** Three answers with the right value whose number is in no chunk of the context (the model
knew or reconstructed it). The gate refuses them, and it should: a right number without a source
is exactly what the client forbids, because the analyst cannot verify it.

**A5.** It isolates the generator: the 38-point gap cannot come from prompt work done for one model
only. The cost: the API model's numbers are a lower bound; a prompt written for it might do better.

**A6.** Caching pays when the same prefix is read again soon. In the agent loop, each turn re-sends
the whole conversation, so the cached prefix is read at every turn. In the fixed pipeline each
question is one call with its own chunks: a cache write would cost 25 % more on input and never be
read.

**A7.** v3 made qwen drop the literal `100`, so answers that the gate refused became sourced and
were served, but they were wrong: the gate had been refusing wrong answers. Turning a refusal into
a wrong answer trades a cheap outcome (an analyst looks it up) for the costly one (a wrong figure
in a client answer).

**A8.** No. The qwen agent searched a lot and lost answers to its stop rule (29 budgets exhausted,
then `insufficient_context`). The sonnet agent barely searches: it judges the fixed top-10
sufficient, which is true for 94 % of questions. Same conclusion, different mechanism.

**A9 (E1).** Step 1 fails: 1250 is not in chunk 2, and 100 cites no chunk. Step 2 moves 1250 to
chunk 1 (it is written there); 100 is in no chunk, so it stays. The answer is still not grounded.
v1 feedback: `- 100 cites no chunk`. (The prompt asks to stop at the division: the answer is the
ratio, 0.136; writing `const_100` would also be grounded.)

**A10 (E2).**

```python
import json
from ragbench import generation as G, guardrail as GR

texts = ["Net revenue was $ 1,250 million in 2018 and $ 1,100 million in 2017.",
         "Headcount grew 4 % in 2018."]
raw = json.dumps({"status": "answer", "steps": [
    {"op": "subtract", "arg1": "1250", "arg1_chunk": 2, "arg2": "1100", "arg2_chunk": 1},
    {"op": "divide", "arg1": "#0", "arg1_chunk": 0, "arg2": "1100", "arg2_chunk": 1},
    {"op": "multiply", "arg1": "#1", "arg1_chunk": 0, "arg2": "100", "arg2_chunk": 0}]})
recited, changed = GR.recite(raw, texts)
print(changed, GR.problems(recited, texts), G.is_grounded(G.parse_answer(recited), texts))
# 1 ['- 100 cites no chunk'] False
```

**A11 (E3).** `gate_refuse` serves 49, `gate_recite` 83. The bare gate refuses 47 answers; 34 come
back with re-citation: 34 / 47 = 72 %.

**A12 (E4).** 5,000 questions: `gate_recite` with sonnet 5 × 13.90 = 69.5 USD a month; agentic
5 × 26.20 = 131 USD, for no gain shown. What matters more: the analysts' time spent catching the
~19 % of sourced but wrong answers, and the time saved on the others (the -40 % target).

**A13 (E5).** Examples: the program uses an operand from a chunk of another company or year than
the question; the reranker score of the cited chunk is low; two generations disagree. Test it on
the development questions only (does it separate right from wrong answers?), freeze the threshold,
then measure it once on the evaluation questions. Block 3's cascade showed that a signal that
seems reasonable may not separate at all.
