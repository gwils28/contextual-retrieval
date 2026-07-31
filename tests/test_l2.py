import json

from ragbench import guardrail as GR
from ragbench import l2
from ragbench import program as P
from ragbench.finqa import Question

TEXTS = ["Revenue: 2016 $ 5,735 million; 2017 $ 5,829 million."]
TABLES = [()]
GOOD = json.dumps({"status": "answer", "steps": [
    {"op": "subtract", "arg1": "5829", "arg1_chunk": 1, "arg2": "5735", "arg2_chunk": 1},
    {"op": "divide", "arg1": "#0", "arg1_chunk": 0, "arg2": "5735", "arg2_chunk": 1}]})


def question(qid, gold_inds):
    return Question(qid=qid, page_id="X/2017/page_1.pdf", ticker="X", question="q",
                    gold_keys=tuple(gold_inds), program="", answer="1")


def test_draw_is_disjoint_stratified_and_seeded():
    qs = [question(f"q{i}", ["table_1"] if i % 3 else ["text_0"]) for i in range(400)]
    excluded = {f"q{i}" for i in range(0, 400, 2)}
    drawn = l2.draw_questions(qs, excluded)
    assert len(drawn) == l2.N_QUESTIONS
    assert not {q.qid for q in drawn} & excluded
    assert [q.qid for q in drawn] == [q.qid for q in l2.draw_questions(qs, excluded)]


def test_score_served_uses_the_relative_rule():
    s = l2.score_served(GOOD, None, TEXTS, TABLES, "1.639%")
    assert s["answered"] and s["correct"] and s["grounded"] and not s["unsourced_served"]
    wrong = l2.score_served(GOOD, None, TEXTS, TABLES, "0.0166")  # 1.3 % off
    assert not wrong["correct"] and wrong["wrong_answer"]


def test_score_served_refusal_serves_nothing():
    s = l2.score_served("", GR.UNSOURCED, TEXTS, TABLES, "1")
    assert s["status"] == GR.UNSOURCED and not s["answered"] and not s["wrong_answer"]


def test_relative_rule_is_strict_below_one_and_handles_zero():
    assert P.answers_match(0.104, "0.1")            # Block 3 rule: absolute floor of 0.005
    assert not P.answers_match_relative(0.104, "0.1")
    assert P.answers_match_relative(10.0, "10.04")
    assert P.answers_match_relative(0.0, "0") and not P.answers_match_relative(0.001, "0")
    assert P.answers_match_relative(16.39, "0.1639")  # percentage and fraction both accepted
    assert P.answers_match_relative("yes", "yes") and not P.answers_match_relative(None, "1")
