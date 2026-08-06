"""Corpus: select the 20 filings (protocol ``corpus.selection``), download them, render PDFs.

    uv run --env-file .env python -m armor.corpus select
    uv run --env-file .env python -m armor.corpus fetch [--only ETR/2008 ...]
    uv run python -m armor.corpus render [--only ...]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import subprocess
from pathlib import Path

from armor import edgar
from ragbench import finqa

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "armor-gestion"
FINQA_RAW = ROOT / "data" / "raw" / "finqa"
EDGAR_RAW = ROOT / "data" / "raw" / "edgar"
FILINGS_CSV = PROJECT / "configs" / "filings.csv"
N_FILINGS = 20
PILOT = ("ETR/2008", "C/2008", "GS/2012")  # 3 highest-ranked filings with distinct tickers
CHROME = "google-chrome"


def filing_key(page_id: str) -> str:
    """'ETR/2008/page_313.pdf' -> 'ETR/2008'."""
    return page_id.rsplit("/", 1)[0]


def rank_filings(records_by_split: dict[str, list[dict]]) -> list[tuple[str, int]]:
    """(ticker/year, question count over all splits), most questions first, ties by key."""
    counts = collections.Counter(
        filing_key(r["filename"]) for records in records_by_split.values() for r in records
    )
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def load_records() -> dict[str, list[dict]]:
    return {s: json.loads((FINQA_RAW / f"{s}.json").read_text()) for s in finqa.FINQA_SHA256}


def cmd_select(args: argparse.Namespace) -> None:
    client = edgar.Client()
    ciks = client.cik_map()
    chosen, skipped = [], []
    for key, n in rank_filings(load_records()):
        if len(chosen) == N_FILINGS:
            break
        ticker, year = key.split("/")
        cik = ciks.get(ticker.upper())
        filing = pick_10k(client, cik, int(year)) if cik else None
        if filing is None:
            skipped.append(key)
            continue
        chosen.append({"filing": key, "questions": n, "cik": cik, **filing})
    FILINGS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with FILINGS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(chosen[0]))
        writer.writeheader()
        writer.writerows(chosen)
    print(f"wrote {FILINGS_CSV} ({len(chosen)} filings); skipped: {skipped or 'none'}")


_filings_cache: dict[int, list[dict]] = {}


def pick_10k(client: edgar.Client, cik: int, year: int) -> dict | None:
    if cik not in _filings_cache:
        _filings_cache[cik] = client.annual_filings(cik)
    return edgar.pick_10k(_filings_cache[cik], year)


def read_filings(only: list[str] | None = None) -> list[edgar.Filing]:
    with FILINGS_CSV.open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if only and r["filing"] not in only:
            continue
        ticker, year = r["filing"].split("/")
        out.append(
            edgar.Filing(
                ticker=ticker,
                fiscal_year=int(year),
                cik=int(r["cik"]),
                accession=r["accession"],
                form=r["form"],
                report_date=r["report_date"],
                filing_date=r["filing_date"],
            )
        )
    return out


def filing_dir(filing: edgar.Filing) -> Path:
    return EDGAR_RAW / filing.ticker / str(filing.fiscal_year)


def cmd_fetch(args: argparse.Namespace) -> None:
    client = edgar.Client()
    for filing in read_filings(args.only):
        paths = edgar.fetch_filing(client, filing, filing_dir(filing))
        sizes = ", ".join(f"{p.name} {p.stat().st_size // 1024} KB" for p in paths)
        print(f"{filing.ticker}/{filing.fiscal_year} {filing.accession}: {sizes}")


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    """Print an HTML document to PDF with headless Chrome (what the client would receive)."""
    subprocess.run(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=600,
    )


def cmd_render(args: argparse.Namespace) -> None:
    for filing in read_filings(args.only):
        for html_path in sorted(filing_dir(filing).glob("*.html")):
            pdf_path = html_path.with_suffix(".pdf")
            if not pdf_path.exists():
                render_pdf(html_path, pdf_path)
            print(f"{pdf_path.relative_to(ROOT)} {pdf_path.stat().st_size // 1024} KB")


MANIFEST = ROOT / "data" / "MANIFEST.json"


def cmd_manifest(args: argparse.Namespace) -> None:
    """Record the sha256 of every raw file (FinQA splits, EDGAR HTML and rendered PDF)."""
    manifest = json.loads(MANIFEST.read_text())
    for path in sorted((ROOT / "data" / "raw").rglob("*")):
        if path.is_file():
            manifest[str(path.relative_to(ROOT / "data" / "raw"))] = finqa.sha256_file(path)
    MANIFEST.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n")
    print(f"{MANIFEST.relative_to(ROOT)}: {len(manifest)} files")


def main() -> None:
    parser = argparse.ArgumentParser(prog="armor.corpus")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select").set_defaults(func=cmd_select)
    sub.add_parser("manifest").set_defaults(func=cmd_manifest)
    for name, func in (("fetch", cmd_fetch), ("render", cmd_render)):
        p = sub.add_parser(name)
        p.add_argument("--only", nargs="*")
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
