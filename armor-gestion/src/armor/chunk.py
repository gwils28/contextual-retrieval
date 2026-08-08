"""Chunking of parsed filings (protocol ``ingestion.chunkings``).

    uv run python -m armor.chunk

Units are the alignment's gold elements: a paragraph (``p:...``) or a table row
(``t:<tag>:<table>:<row>``). Every chunk lists the units it overlaps; a gold fact is retrieved
when any chunk overlapping one of its elements is retrieved (same rule for both chunkings).

- ``naive``: 200-token windows over the page text, tables flattened row by row (Block 2 winner).
- ``table_aware``: text chunks of at most 200 tokens that never cross a table (consecutive
  paragraphs of one page; a longer paragraph is cut into windows); each table cut
  into row groups of at most 200 tokens, the header rows repeated at the top of every group.

Output: ``data/processed/armor/chunks/<strategy>.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field

from armor import corpus, parse

CHUNKS = corpus.ROOT / "data" / "processed" / "armor" / "chunks"
WINDOW = 200
STRATEGIES = ("naive", "table_aware")
DENSE_MODEL = "BAAI/bge-base-en-v1.5"  # tokenizer that counts the 200 tokens (Block 2)
COMPANIES = {
    "AMT": "American Tower Corporation",
    "AWK": "American Water Works Company, Inc.",
    "C": "Citigroup Inc.",
    "CME": "CME Group Inc.",
    "ETR": "Entergy Corporation",
    "GS": "The Goldman Sachs Group, Inc.",
    "IP": "International Paper Company",
    "LMT": "Lockheed Martin Corporation",
    "PNC": "The PNC Financial Services Group, Inc.",
    "UNP": "Union Pacific Corporation",
}

Tokenizer = Callable[[str], list[tuple[int, int]]]  # text -> token character offsets


@dataclass
class Chunk:
    id: str
    filing: str  # "ETR/2008"
    page: int
    section: str
    kind: str  # text | table | mixed
    text: str
    units: list[str]
    parent_table: str | None = None
    meta: dict = field(default_factory=dict)


_NUM = re.compile(r"\d")
_YEARISH = re.compile(r"^\s*(\(?\$?\s*in [a-z ]+\)?|(19|20)\d\d|december 31,?|[a-z .,]*)\s*$", re.I)


def row_text(cells: list[str]) -> str:
    return " | ".join(c for c in cells if c)


def header_rows(rows: list[list[str]]) -> int:
    """Leading rows that look like headers: no number in the value cells except years. Max 3."""
    n = 0
    for cells in rows[:3]:
        values = [c for c in cells[1:] if c]
        if values and all(_YEARISH.match(c) for c in values) and len(rows) > n + 1:
            n += 1
        else:
            break
    return n


def serialize_row(header: list[list[str]], cells: list[str]) -> str:
    """'<label> | <column header>: <value> | ...' with stacked header rows joined by spaces."""
    parts = [cells[0]] if cells and cells[0] else []
    for c, value in enumerate(cells[1:], start=1):
        if not value:
            continue
        head = " ".join(h[c] for h in header if c < len(h) and h[c]).strip()
        parts.append(f"{head}: {value}" if head and head != value else value)
    return " | ".join(parts)


def page_units(elements: list[dict]) -> dict[int, list[tuple[str, str, str]]]:
    """page -> [(unit id, text, section)] in reading order (tables flattened row by row)."""
    pages: dict[int, list[tuple[str, str, str]]] = {}
    for e in elements:
        units = pages.setdefault(e["page"], [])
        if e["kind"] == "paragraph":
            units.append((e["id"], e["text"], e["section"]))
        else:
            for r, cells in enumerate(e["rows"]):
                text = row_text(cells)
                if text:
                    units.append((f"{e['id']}:{r}", text, e["section"]))
    return pages


def windows(text: str, offsets: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    return (
        [
            (offsets[i][0], offsets[min(i + size, len(offsets)) - 1][1])
            for i in range(0, len(offsets), size)
        ]
        if offsets
        else []
    )


def chunk_naive(filing: str, elements: list[dict], tokenize: Tokenizer) -> list[Chunk]:
    out = []
    for page, units in sorted(page_units(elements).items()):
        pieces, spans, pos = [], [], 0
        for uid, text, _ in units:
            spans.append((uid, pos, pos + len(text)))
            pieces.append(text)
            pos += len(text) + 1
        text = "\n".join(pieces)
        section = units[0][2] if units else ""
        for n, (s, e) in enumerate(windows(text, tokenize(text), WINDOW)):
            covered = [uid for uid, us, ue in spans if us < e and ue > s]
            tables = {uid.startswith("t:") for uid in covered}
            kind = "mixed" if len(tables) == 2 else ("table" if True in tables else "text")
            out.append(
                Chunk(f"{filing}#naive#{page}#{n}", filing, page, section, kind, text[s:e], covered)
            )
    return out


def chunk_table_aware(filing: str, elements: list[dict], tokenize: Tokenizer) -> list[Chunk]:
    out: list[Chunk] = []
    counter: dict[int, int] = {}

    def emit(page: int, section: str, kind: str, text: str, units: list[str], table=None):
        n = counter.get(page, 0)
        counter[page] = n + 1
        out.append(
            Chunk(
                f"{filing}#table_aware#{page}#{n}", filing, page, section, kind, text, units, table
            )
        )

    group: list[dict] = []

    def flush():
        if not group:
            return
        page, section = group[0]["page"], group[0]["section"]
        emit(page, section, "text", "\n".join(p["text"] for p in group), [p["id"] for p in group])
        group.clear()

    size = 0
    for e in elements:
        if e["kind"] == "paragraph":
            n = len(tokenize(e["text"]))
            same = group and group[0]["page"] == e["page"]
            if group and (not same or size + n > WINDOW):
                flush()
                size = 0
            if n > WINDOW:
                for s, t in windows(e["text"], tokenize(e["text"]), WINDOW):
                    emit(e["page"], e["section"], "text", e["text"][s:t], [e["id"]])
                continue
            group.append(e)
            size += n
            continue
        flush()
        size = 0
        rows = e["rows"]
        n_head = header_rows(rows)
        header = rows[:n_head]
        head_text = "\n".join(row_text(h) for h in header)
        head_ids = [f"{e['id']}:{r}" for r in range(n_head)]
        budget = WINDOW - len(tokenize(head_text))
        lines, ids, used = [], [], 0
        for r in range(n_head, len(rows)):
            line = serialize_row(header, rows[r])
            if not line:
                continue
            n = len(tokenize(line))
            if lines and used + n > budget:
                text = "\n".join(([head_text] if head_text else []) + lines)
                emit(e["page"], e["section"], "table", text, head_ids + ids, e["id"])
                lines, ids, used = [], [], 0
            lines.append(line)
            ids.append(f"{e['id']}:{r}")
            used += n
        if lines or head_ids:
            text = "\n".join(([head_text] if head_text else []) + lines)
            emit(e["page"], e["section"], "table", text, head_ids + ids, e["id"])
    flush()
    return out


def hf_tokenizer() -> Tokenizer:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(DENSE_MODEL)

    def tokenize(text: str) -> list[tuple[int, int]]:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        return enc["offset_mapping"]

    return tokenize


def indexed_text(c: Chunk) -> str:
    """Text indexed, embedded and reranked: a metadata header, then the chunk (amendment A3)."""
    ticker, year = c.filing.split("/")
    head = f"{COMPANIES.get(ticker, ticker)}, Form 10-K, fiscal year {year}"
    return f"{head}{f', {c.section}' if c.section else ''}\n{c.text}"


CHUNKERS = {"naive": chunk_naive, "table_aware": chunk_table_aware}


def load_chunks(strategy: str) -> list[Chunk]:
    path = CHUNKS / f"{strategy}.jsonl"
    return [Chunk(**json.loads(line)) for line in path.read_text().splitlines()]


def build(strategies: Iterable[str]) -> None:
    tokenize = hf_tokenizer()
    filings = corpus.read_filings()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    for strategy in strategies:
        chunks = []
        for f in filings:
            tag = f"{f.ticker}_{f.fiscal_year}"
            chunks += CHUNKERS[strategy](
                f"{f.ticker}/{f.fiscal_year}", parse.load_elements(tag), tokenize
            )
        path = CHUNKS / f"{strategy}.jsonl"
        path.write_text("".join(json.dumps(asdict(c)) + "\n" for c in chunks))
        kinds = {k: sum(c.kind == k for c in chunks) for k in ("text", "table", "mixed")}
        print(f"{strategy}: {len(chunks)} chunks {kinds}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.chunk")
    parser.add_argument("--strategy", nargs="*", default=list(STRATEGIES))
    build(parser.parse_args().strategy)


if __name__ == "__main__":
    main()
