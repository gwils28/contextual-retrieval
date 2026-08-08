import json

from armor import agent as A
from armor import chunk, generate

TABLES = {"t:X_2008:0": [["In millions", "2008", "2007"], ["Revenue", "$ 4,273", "6,392"]]}
PARAS = {"p:X_2008:1:0": "Headcount grew 4 % to 1,250 people."}


def patch(monkeypatch):
    monkeypatch.setattr(generate, "tables_of", lambda tag: TABLES)
    monkeypatch.setattr(generate, "paragraphs_of", lambda tag: PARAS)


def test_resolve_cell_row_and_paragraph(monkeypatch):
    patch(monkeypatch)
    table = chunk.Chunk(
        "a", "X/2008", 1, "", "table", "", ["t:X_2008:0:0", "t:X_2008:0:1"], "t:X_2008:0"
    )
    text = chunk.Chunk("b", "X/2008", 1, "", "text", "", ["p:X_2008:1:0"])
    assert generate.resolve("4273", table) == "t:X_2008:0:1:1"
    assert generate.resolve("6392", table) == "t:X_2008:0:1:2"
    assert generate.resolve("revenue", table) == "t:X_2008:0:1"
    assert generate.resolve("2008", table) == "t:X_2008:0:0:1"
    assert generate.resolve("1250", text) == "p:X_2008:1:0"
    assert generate.resolve("999", text) is None
    assert generate.chunk_table(table)[1] == ("Revenue", "$ 4,273", "6,392")
    assert generate.chunk_table(text) == ()


def test_tables_of_naive_chunks(monkeypatch):
    """Naive chunks carry no parent_table: their tables come from their units."""
    patch(monkeypatch)
    head = chunk.Chunk("a", "X/2008", 1, "", "mixed", "", ["p:X_2008:1:0", "t:X_2008:0:0"])
    row = chunk.Chunk("b", "X/2008", 1, "", "table", "", ["t:X_2008:0:1"])
    text = chunk.Chunk("c", "X/2008", 1, "", "text", "", ["p:X_2008:1:0"])
    assert generate.chunk_table(row) == (
        ("Revenue", "$ 4,273", "6,392"),
        ("In millions", "2008", "2007"),
    )
    box = generate.toolbox(None, [head, row, text])
    assert [box.table_chunks(i) for i in range(3)] == [[0, 1], [0, 1], [2]]


def test_citations_and_score(monkeypatch):
    patch(monkeypatch)
    chunks = [
        chunk.Chunk(
            "a",
            "X/2008",
            1,
            "",
            "table",
            "Revenue | 2008: $ 4,273 | 2007: 6,392",
            ["t:X_2008:0:1"],
            "t:X_2008:0",
        ),
    ]
    raw = json.dumps(
        {
            "status": "answer",
            "steps": [
                {"op": "subtract", "arg1": "4273", "arg1_chunk": 1, "arg2": "6392", "arg2_chunk": 1}
            ],
        }
    )
    cites = generate.citations(raw, [0], chunks)
    assert [c["element"] for c in cites] == ["t:X_2008:0:1:1", "t:X_2008:0:1:2"]
    s = generate.score(raw, None, [0], chunks, "-2119")
    assert s["correct"] and not s["unsourced_served"]
    assert generate.score("", "unsourced_refusal", [0], chunks, "1")["status"] == (
        "unsourced_refusal"
    )
    assert generate.reader_text(chunks[0]).startswith("[X, Form 10-K 2008]\n")


def test_agent_tools():
    box = A.ToolBox(
        texts=["alpha text", "beta table row 1", "beta table row 2"],
        table_chunks=lambda i: [1, 2] if i in (1, 2) else [i],
        keyword=lambda q, k: [2, 0],
        semantic=lambda q, k: [1],
    )
    content, results, added = A.run_tool(box, "keyword_search", {"query": "x"}, [0])
    assert results == [2, 0] and added == [] and content.startswith("c2: beta table row 2")
    content, results, added = A.run_tool(box, "table_read", {"chunk_id": "c1"}, [0, 2])
    assert results == [1, 2] and added == [1]
    assert A.run_tool(box, "table_read", {"chunk_id": "c9"}, [])[0].startswith("unknown chunk")
    assert A.run_tool(box, "nope", {}, [])[0] == "unknown tool 'nope'"


def test_thousands_separator_is_not_refused(monkeypatch):
    patch(monkeypatch)
    row = chunk.Chunk("a", "X/2008", 1, "", "table", "Revenue | 4,273 | 6,392", ["t:X_2008:0:1"])
    step = {"op": "subtract", "arg1": "4,273", "arg1_chunk": 1, "arg2": "6,392", "arg2_chunk": 1}
    raw = json.dumps({"status": "answer", "steps": [step]})
    out = generate.evaluate(raw, "-2119", [0], [row])
    assert out["correct"] and out["refusal"] is None
    assert generate.normalize("not json") == "not json"
