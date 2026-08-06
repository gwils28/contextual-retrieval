"""Align FinQA gold facts to parsed filing elements (protocol ``alignment``).

    uv run python -m armor.align [--only ETR/2008 ...]

- text fact (``text_i``): the paragraph containing the most fact tokens; located when at least
  90 % of the fact's distinct tokens are in it.
- table fact (``table_i``): a parsed table row whose numbers contain the gold row's numbers as a
  subsequence (same order) and at least half of the gold label's tokens (amendment A1). A gold
  row without numbers is located by its label (90 % rule).
  Among candidate rows, the best label match wins.

A question is kept when every gold fact is located. Ties keep every best element: retrieval
counts the fact as found when any of them is retrieved.
"""

from __future__ import annotations

import argparse
import collections
import json
import re

from armor import corpus, parse

GOLD = corpus.PROJECT / "configs" / "gold_alignment.jsonl"
REPORT = corpus.PROJECT / "results" / "alignment"
TEXT_THRESHOLD = 0.90
LABEL_MIN = 0.5  # amendment A1: a numeric row match also needs half of the label tokens

_NUM = re.compile(r"\d+(?:\.\d+)?")
_TOK = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def normalize(text: str) -> str:
    """Lowercase; join thousands separators; FinQA's '2019s' artifact (curly apostrophe) -> 's'."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\b20(19|18)(?=s\b)", "'", text)
    return text


def tokens(text: str) -> set[str]:
    return set(_TOK.findall(normalize(text)))


_FINQA_DUP = re.compile(r"^\s*-?\$?\s*([\d.,]+)\s*%?\s*\(\s*\$?\s*\1\s*%?\s*\)\s*$")


def finqa_cell(cell: str) -> str:
    """FinQA writes negatives and percents twice: '-12.0 ( 12.0 )', '120% ( 120 % )' -> once."""
    match = _FINQA_DUP.match(cell)
    return match.group(1) if match else cell


def numbers(cells: list[str]) -> list[str]:
    """Numbers of a row in order, sign and currency dropped ('( 1,234 )' -> '1234')."""
    return [n for cell in cells for n in _NUM.findall(normalize(cell))]


def containment(needle: set[str], hay: set[str]) -> float:
    return len(needle & hay) / len(needle) if needle else 0.0


def is_subsequence(small: list[str], big: list[str]) -> bool:
    it = iter(big)
    return all(any(_same(x, y) for y in it) for x in small)


def _same(a: str, b: str) -> bool:
    return a == b or (a.replace(".", "", 1).isdigit() and b.replace(".", "", 1).isdigit()
                      and float(a) == float(b))


def locate_text(fact: str, paragraphs: list[dict]) -> tuple[list[str], float]:
    need = tokens(fact)
    scored = [(containment(need, tokens(p["text"])), p["id"]) for p in paragraphs]
    best = max((s for s, _ in scored), default=0.0)
    if best < TEXT_THRESHOLD:
        return [], best
    return [i for s, i in scored if s == best], best


def locate_row(row: list[str], tables: list[dict]) -> tuple[list[str], float]:
    """Row ids 't:<tag>:<table>:<row>' of the best matching parsed rows."""
    gold_nums = numbers([finqa_cell(c) for c in row[1:]]) if len(row) > 1 else []
    label = tokens(row[0]) if row else set()
    candidates = []
    for table in tables:
        for r, cells in enumerate(table["rows"]):
            label_score = containment(label, tokens(" ".join(cells)))
            if gold_nums:
                if label_score < LABEL_MIN or not is_subsequence(gold_nums, numbers(cells)):
                    continue
                candidates.append((label_score, f"{table['id']}:{r}"))
            elif label_score >= TEXT_THRESHOLD:
                candidates.append((label_score, f"{table['id']}:{r}"))
    if not candidates:
        return [], 0.0
    best = max(s for s, _ in candidates)
    return [i for s, i in candidates if s == best], best


def align_question(record: dict, paragraphs: list[dict], tables: list[dict]) -> dict:
    texts = record["pre_text"] + record["post_text"]
    facts = []
    for key in record["qa"]["gold_inds"]:
        kind, idx = key.split("_")
        if kind == "text":
            ids, score = locate_text(texts[int(idx)], paragraphs)
        else:
            ids, score = locate_row(record["table"][int(idx)], tables)
        facts.append({"key": key, "kind": kind, "elements": ids, "score": round(score, 3)})
    return {
        "qid": record["id"],
        "filing": corpus.filing_key(record["filename"]),
        "question": record["qa"]["question"],
        "program": record["qa"]["program"],
        "answer": record["qa"]["exe_ans"],
        "facts": facts,
        "aligned": all(f["elements"] for f in facts),
    }


def table_cell_recall(pages: dict[str, list[list[str]]], tables: list[dict]) -> tuple[int, int]:
    """(numeric cells found, numeric cells) over the FinQA tables of one filing's pages.

    A cell counts as found when its row is located (same rule as a table fact), so every
    number of the row sits in one parsed row, in order.
    """
    found = total = 0
    for table in pages.values():
        for row in table:
            n = len(numbers([finqa_cell(c) for c in row[1:]]))
            if not n:
                continue
            total += n
            found += n if locate_row(row, tables)[0] else 0
    return found, total


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.align")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    records = corpus.load_records()
    rows, stats = [], collections.defaultdict(collections.Counter)
    for filing in corpus.read_filings(args.only):
        key = f"{filing.ticker}/{filing.fiscal_year}"
        els = parse.load_elements(f"{filing.ticker}_{filing.fiscal_year}")
        paragraphs = [e for e in els if e["kind"] == "paragraph"]
        tables = [e for e in els if e["kind"] == "table"]
        pages = {
            rec["filename"]: rec["table"]
            for recs in records.values()
            for rec in recs
            if corpus.filing_key(rec["filename"]) == key
        }
        found, total = table_cell_recall(pages, tables)
        stats[key]["cells_found"] += found
        stats[key]["cells"] += total
        for split, recs in records.items():
            for rec in recs:
                if corpus.filing_key(rec["filename"]) != key:
                    continue
                row = align_question(rec, paragraphs, tables)
                row["split"] = split
                rows.append(row)
                s = stats[key]
                s["questions"] += 1
                s["aligned"] += row["aligned"]
                for f in row["facts"]:
                    s[f"{f['kind']}_facts"] += 1
                    s[f"{f['kind']}_located"] += bool(f["elements"])
    GOLD.write_text("".join(json.dumps(r) + "\n" for r in rows))
    REPORT.mkdir(parents=True, exist_ok=True)
    total = collections.Counter()
    lines = ["filing,questions,aligned,rate,text_located,table_located,table_cell_recall"]
    for key, s in stats.items():
        total.update(s)
        lines.append(_line(key, s))
    lines.append(_line("all", total))
    (REPORT / "alignment.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _line(key: str, s: collections.Counter) -> str:
    return (
        f"{key},{s['questions']},{s['aligned']},{s['aligned'] / s['questions']:.3f},"
        f"{s['text_located']}/{s['text_facts']},{s['table_located']}/{s['table_facts']},"
        f"{s['cells_found'] / s['cells']:.3f}"
    )


if __name__ == "__main__":
    main()
