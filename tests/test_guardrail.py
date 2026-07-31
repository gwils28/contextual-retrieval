import json

from ragbench import generation as G
from ragbench import guardrail as GR

TEXTS = [
    "Revenue table. Revenue: 2016 $ 5,735 million; 2017 $ 5,829 million.",
    "Operating expenses grew 3 % in 2017. Total assets | 1,200 | 1,350",
]


def answer(*steps, status="answer"):
    return json.dumps({"status": status, "steps": list(steps)})


def step(op, a1, c1, a2, c2):
    return {"op": op, "arg1": a1, "arg1_chunk": c1, "arg2": a2, "arg2_chunk": c2}


GOOD = answer(step("subtract", "5829", 1, "5735", 1), step("divide", "#0", 0, "5735", 1))
MISCITED = answer(step("subtract", "5829", 2, "5735", 1), step("divide", "#0", 0, "5735", 1))
INVENTED = answer(step("subtract", "5900", 1, "5735", 1))


class FakeLLM:
    def __init__(self, content):
        self.content, self.calls = content, []

    def chat(self, messages, tools=None, schema=None):
        self.calls.append(messages)
        return G.ChatResult({"role": "assistant", "content": self.content}, 10, 5, 0.1)


def test_recite_moves_a_number_to_the_chunk_that_contains_it():
    fixed, changed = GR.recite(MISCITED, TEXTS)
    assert changed == 1
    assert json.loads(fixed)["steps"][0]["arg1_chunk"] == 1
    assert G.is_grounded(G.parse_answer(fixed), TEXTS)


def test_recite_leaves_grounded_and_unfindable_answers_alone():
    assert GR.recite(GOOD, TEXTS) == (GOOD, 0)
    assert GR.recite(INVENTED, TEXTS) == (INVENTED, 0)
    assert GR.recite("not json", TEXTS) == ("not json", 0)


def test_recite_handles_table_row_labels():
    raw = answer(step("table_sum", "Total assets", 1, "none", 0))
    fixed, changed = GR.recite(raw, TEXTS)
    assert changed == 1 and json.loads(fixed)["steps"][0]["arg1_chunk"] == 2


def test_problems_name_each_unsourced_operand():
    assert GR.problems(INVENTED, TEXTS) == ["- 5900 is not in chunk 1"]
    assert GR.problems(GOOD, TEXTS) == []
    uncited = answer(step("add", "5829", 0, "5735", 1))
    assert GR.problems(uncited, TEXTS) == ["- 5829 cites no chunk"]


def test_grounded_answer_never_calls_the_llm():
    llm = FakeLLM(GOOD)
    gate = GR.run_gate(llm, [], GOOD, TEXTS)
    assert gate.grounded and not llm.calls
    assert all(gate.served(v) == (GOOD, None) for v in GR.VARIANTS)


def test_recitable_answer_is_served_by_recite_and_full_but_refused_by_refuse():
    llm = FakeLLM(GOOD)
    gate = GR.run_gate(llm, [], MISCITED, TEXTS)
    assert not llm.calls
    assert gate.served("fixed") == (MISCITED, None)
    assert gate.served("gate_refuse") == ("", GR.UNSOURCED)
    assert gate.served("gate_recite")[1] is None
    assert gate.served("gate_full") == gate.served("gate_recite")


def test_regeneration_rescues_only_gate_full():
    llm = FakeLLM(GOOD)
    messages = [{"role": "user", "content": "Q"}]
    gate = GR.run_gate(llm, messages, INVENTED, TEXTS)
    assert len(llm.calls) == 1
    feedback = llm.calls[0][-1]["content"]
    assert "5900 is not in chunk 1" in feedback
    assert llm.calls[0][-2] == {"role": "assistant", "content": INVENTED}
    assert gate.served("gate_recite") == ("", GR.UNSOURCED)
    assert gate.served("gate_full") == (GOOD, None)
    assert gate.regen_usage["prompt_tokens"] == 10


def test_regeneration_that_refuses_is_the_models_refusal():
    refusal = answer(status="insufficient_context")
    gate = GR.run_gate(FakeLLM(refusal), [], INVENTED, TEXTS)
    assert gate.served("gate_full") == (refusal, None)


def test_failed_regeneration_is_an_unsourced_refusal():
    gate = GR.run_gate(FakeLLM(INVENTED), [], INVENTED, TEXTS)
    assert gate.served("gate_full") == ("", GR.UNSOURCED)


def test_model_refusal_passes_through_every_variant():
    refusal = answer(status="insufficient_context")
    gate = GR.run_gate(FakeLLM(GOOD), [], refusal, TEXTS)
    assert all(gate.served(v) == (refusal, None) for v in GR.VARIANTS)


def test_locate_finds_table_cells_rows_and_sentences():
    from ragbench.finqa import Page

    page = Page("X/2017/page_1.pdf", "X", ("Revenue rose 3 % in 2017.",),
                (("", "2016", "2017"), ("revenue", "$ 5,735", "$ 5,829")), ("Net debt was 120.",))
    assert GR.locate("5829", page) == {"kind": "table_cell", "row": "revenue", "column": "2017"}
    assert GR.locate("120", page) == {"kind": "sentence", "index": 1}
    assert GR.locate("revenue", page, table_label=True) == {"kind": "table_row", "row": "revenue"}
    assert GR.locate("999", page) is None
