import numpy as np
from armor import chunk, contexts_study


def test_complete_filings_and_variants():
    a = chunk.Chunk("a", "GS/2012", 1, "Results", "text", "x\ny", [])
    b = chunk.Chunk("b", "UNP/2012", 1, "", "text", "z", [])
    contexts = {"a": "Context."}
    assert contexts_study.complete_filings([a, b], contexts) == {"GS/2012"}
    assert contexts_study.variant_text("plain", a, contexts) == "x\ny"
    header = contexts_study.variant_text("header", a, contexts)
    full = contexts_study.variant_text("header_context", a, contexts)
    assert full == header.replace("\nx\ny", "\nContext.\nx\ny")


def test_paired_ci():
    mean, low, high = contexts_study.paired_ci(np.zeros(20), np.ones(20))
    assert (mean, low, high) == (1.0, 1.0, 1.0)
