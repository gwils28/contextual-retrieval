"""Parse filing PDFs with Docling into elements: paragraphs and tables with cell coordinates.

    uv run python -m armor.parse [--only ETR/2008 ...]

Output per filing: ``data/processed/armor/elements/<TICKER>_<YEAR>.jsonl``, one element per line:

- paragraph: ``{"id": "p:ETR_2008:12:3", "kind": "paragraph", "page", "section", "text"}``
- table: ``{"id": "t:ETR_2008:7", "kind": "table", "page", "section", "rows": [[cell, ...], ...]}``;
  a cell is addressed as ``t:ETR_2008:7:<row>:<col>``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from armor import corpus

ELEMENTS = corpus.ROOT / "data" / "processed" / "armor" / "elements"
TEXT_LABELS = {"text", "paragraph", "list_item", "footnote", "caption"}
HEADER_LABELS = {"section_header", "title"}
# EDGAR pages repeat a "Table of Contents" link and page numbers; they are not section titles.
NOT_A_SECTION = re.compile(r"^(table of contents|index|page \d+|\d+)$", re.I)


def converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    options.table_structure_options.do_cell_matching = True
    pdf = PdfFormatOption(pipeline_options=options)
    return DocumentConverter(format_options={InputFormat.PDF: pdf})


def table_rows(table) -> list[list[str]]:
    """Grid of cell texts; a spanning cell is written in every slot it covers."""
    data = table.data
    grid = [["" for _ in range(data.num_cols)] for _ in range(data.num_rows)]
    for cell in data.table_cells:
        for r in range(cell.start_row_offset_idx, cell.end_row_offset_idx):
            for c in range(cell.start_col_offset_idx, cell.end_col_offset_idx):
                grid[r][c] = cell.text.strip()
    return grid


def elements(doc, filing_tag: str, page_offset: int = 0) -> list[dict]:
    """DoclingDocument -> elements in reading order."""
    out, section = [], ""
    n_par: dict[int, int] = {}
    n_table = 0
    for item, _level in doc.iterate_items():
        label = str(getattr(item, "label", "")).split(".")[-1].lower()
        page = (item.prov[0].page_no if item.prov else 0) + page_offset
        if label in HEADER_LABELS:
            if not NOT_A_SECTION.match(item.text.strip()):
                section = item.text.strip()
            continue
        if label == "table":
            rows = table_rows(item)
            if rows:
                out.append(
                    {
                        "id": f"t:{filing_tag}:{n_table}",
                        "kind": "table",
                        "page": page,
                        "section": section,
                        "rows": rows,
                    }
                )
                n_table += 1
        elif label in TEXT_LABELS and item.text.strip():
            n = n_par.get(page, 0)
            n_par[page] = n + 1
            out.append(
                {
                    "id": f"p:{filing_tag}:{page}:{n}",
                    "kind": "paragraph",
                    "page": page,
                    "section": section,
                    "text": item.text.strip(),
                }
            )
    return out


def parse_filing(conv, filing) -> Path:
    tag = f"{filing.ticker}_{filing.fiscal_year}"
    out = ELEMENTS / f"{tag}.jsonl"
    if out.exists():
        return out
    ELEMENTS.mkdir(parents=True, exist_ok=True)
    rows, offset = [], 0
    for pdf in sorted(corpus.filing_dir(filing).glob("*.pdf")):
        doc = conv.convert(pdf).document
        rows += elements(doc, tag, page_offset=offset)
        offset += doc.num_pages()
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(out)
    return out


def load_elements(tag: str) -> list[dict]:
    return [json.loads(line) for line in (ELEMENTS / f"{tag}.jsonl").read_text().splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.parse")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    conv = converter()
    for filing in corpus.read_filings(args.only):
        start = time.time()
        out = parse_filing(conv, filing)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        n_tables = sum(r["kind"] == "table" for r in rows)
        print(
            f"{filing.ticker}/{filing.fiscal_year}: {len(rows) - n_tables} paragraphs, "
            f"{n_tables} tables, {time.time() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
