import re

from armor import chunk, contextual


def words(text):
    """Whitespace tokenizer with character offsets (stands in for the bge tokenizer)."""
    return [m.span() for m in re.finditer(r"\S+", text)]


ELEMENTS = [
    {"id": "p:X:1:0", "kind": "paragraph", "page": 1, "section": "MD&A", "text": "alpha beta"},
    {
        "id": "t:X:0",
        "kind": "table",
        "page": 1,
        "section": "MD&A",
        "rows": [
            ["In millions", "2008", "2007"],
            ["Revenue", "4,273", "6,392"],
            ["Cost", "1", "2"],
        ],
    },
    {"id": "p:X:1:1", "kind": "paragraph", "page": 1, "section": "Notes", "text": "gamma"},
    {"id": "p:X:2:0", "kind": "paragraph", "page": 2, "section": "Notes", "text": "delta"},
]


def test_header_rows_and_serialize():
    rows = ELEMENTS[1]["rows"]
    assert chunk.header_rows(rows) == 1
    assert chunk.header_rows([["a", "1"], ["b", "2"]]) == 0
    assert chunk.serialize_row(rows[:1], rows[1]) == "Revenue | 2008: 4,273 | 2007: 6,392"


def test_naive_windows_cover_units(monkeypatch):
    monkeypatch.setattr(chunk, "WINDOW", 4)
    chunks = chunk.chunk_naive("X/2008", ELEMENTS, words)
    page1 = [c for c in chunks if c.page == 1]
    assert page1[0].units == ["p:X:1:0", "t:X:0:0"]
    assert page1[0].kind == "mixed"
    assert all(c.id.startswith("X/2008#naive#1#") for c in page1)
    covered = {u for c in chunks for u in c.units}
    assert covered == {"p:X:1:0", "t:X:0:0", "t:X:0:1", "t:X:0:2", "p:X:1:1", "p:X:2:0"}


def test_table_aware_never_mixes_and_repeats_header(monkeypatch):
    monkeypatch.setattr(chunk, "WINDOW", 20)
    chunks = chunk.chunk_table_aware("X/2008", ELEMENTS, words)
    assert [c.kind for c in chunks] == ["text", "table", "text", "text"]
    table = chunks[1]
    assert table.text.splitlines()[0] == "In millions | 2008 | 2007"
    assert table.units == ["t:X:0:0", "t:X:0:1", "t:X:0:2"] and table.parent_table == "t:X:0"
    # paragraphs of one page are grouped across sections, never across pages or tables
    assert chunks[2].units == ["p:X:1:1"] and chunks[3].units == ["p:X:2:0"]


def test_table_aware_splits_row_groups(monkeypatch):
    monkeypatch.setattr(chunk, "WINDOW", 13)
    chunks = [c for c in chunk.chunk_table_aware("X/2008", ELEMENTS, words) if c.kind == "table"]
    assert len(chunks) == 2
    assert all(c.text.startswith("In millions | 2008 | 2007\n") for c in chunks)
    assert chunks[0].units == ["t:X:0:0", "t:X:0:1"] and chunks[1].units == ["t:X:0:0", "t:X:0:2"]


def test_document_header():
    c = chunk.Chunk("id", "GS/2012", 4, "Results", "text", "x", [])
    doc = contextual.document(c, "page text")
    assert doc.startswith(
        "Company: The Goldman Sachs Group, Inc.\nReport: Form 10-K, fiscal year 2012"
    )
    assert "Section: Results\nPage 4:\npage text" in doc


def test_indexed_text_header():
    c = chunk.Chunk("id", "GS/2012", 4, "Results", "text", "x", [])
    head = "The Goldman Sachs Group, Inc., Form 10-K, fiscal year 2012"
    assert chunk.indexed_text(c) == f"{head}, Results\nx"
    c.section = ""
    assert chunk.indexed_text(c) == f"{head}\nx"
