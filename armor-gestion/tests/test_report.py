import pytest
from armor import report


def test_paired_and_holm():
    a = {f"q{i}": 0 for i in range(10)}
    b = {q: 1 for q in a}
    row = report.paired("f", "m", ("a", "b"), a, b)
    assert (row["mean_a"], row["mean_b"], row["diff_b_minus_a"]) == (0.0, 1.0, 1.0)
    assert (row["a_only"], row["b_only"]) == (0, 10)
    same = report.paired("f", "m", ("a", "a"), a, a)
    tests = report.with_holm([row, same])
    assert tests[0]["p_holm"] == pytest.approx(2 * row["p_value"]) and tests[1]["p_holm"] == 1.0


def test_paired_needs_the_same_questions():
    with pytest.raises(ValueError):
        report.paired("f", "m", ("a", "b"), {"q1": 1}, {"q2": 1})
