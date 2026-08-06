"""SEC EDGAR access: find the 10-K of a (ticker, fiscal year) and store its documents.

The SEC fair-access policy asks automated clients for a User-Agent naming a contact. It comes
from the ``SEC_USER_AGENT`` environment variable (``.env``, loaded by ``uv run --env-file``) and
is never logged or written to disk.

A 10-K may keep its financial statements in an exhibit (EX-13, the annual report to
shareholders) instead of the main document, so both are kept.
"""

from __future__ import annotations

import html
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{acc}.txt"
KEPT_TYPES = re.compile(r"^(10-K|10-K405|EX-13(\.\d+)?)$")
MIN_INTERVAL_S = 0.2  # <= 5 requests per second


@dataclass(frozen=True)
class Filing:
    ticker: str
    fiscal_year: int
    cik: int
    accession: str  # 0000065984-09-000044
    form: str
    report_date: str
    filing_date: str


class Client:
    """Throttled EDGAR client."""

    def __init__(self, user_agent: str | None = None, http: httpx.Client | None = None):
        user_agent = user_agent or os.environ.get("SEC_USER_AGENT", "")
        if not user_agent.strip():
            raise RuntimeError("SEC_USER_AGENT is not set (fill it in .env, run with --env-file)")
        self.http = http or httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=60,
            follow_redirects=True,
        )
        self._last = 0.0

    def get(self, url: str) -> httpx.Response:
        wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        response = self.http.get(url)
        response.raise_for_status()
        return response

    def cik_map(self) -> dict[str, int]:
        data = self.get(TICKERS_URL).json()
        return {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}

    def annual_filings(self, cik: int) -> list[dict]:
        """Every 10-K / 10-K405 of a company, recent and older pages."""
        first = self.get(SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json")).json()
        pages = [first["filings"]["recent"]]
        for extra in first["filings"].get("files", []):
            pages.append(self.get(SUBMISSIONS_URL.format(name=extra["name"])).json())
        return [row for page in pages for row in rows(page) if row["form"] in ("10-K", "10-K405")]


def rows(page: dict) -> list[dict]:
    """Column-oriented submissions page -> list of row dicts."""
    keys = ("accessionNumber", "form", "reportDate", "filingDate")
    return [
        {"accession": a, "form": f, "report_date": r, "filing_date": d}
        for a, f, r, d in zip(*(page[k] for k in keys), strict=True)
    ]


def pick_10k(filings: list[dict], fiscal_year: int) -> dict | None:
    """The original 10-K whose period of report falls in the fiscal year.

    Fallback when the period is missing: a 10-K filed in the following calendar year. The
    earliest filing wins (an amended or re-filed report comes later).
    """
    by_period = [f for f in filings if f["report_date"][:4] == str(fiscal_year)]
    if not by_period:
        next_year = str(fiscal_year + 1)
        by_period = [
            f for f in filings if not f["report_date"] and f["filing_date"][:4] == next_year
        ]
    return min(by_period, key=lambda f: f["filing_date"]) if by_period else None


DOC_RE = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S)
TAG_RE = re.compile(r"<(TYPE|FILENAME)>([^\n<]+)")
TEXT_RE = re.compile(r"<TEXT>(.*)</TEXT>", re.S)


def split_submission(text: str) -> list[dict]:
    """Complete submission file -> documents [{type, filename, body}]."""
    docs = []
    for block in DOC_RE.findall(text):
        tags = {k: v.strip() for k, v in TAG_RE.findall(block)}
        body = TEXT_RE.search(block)
        docs.append(
            {
                "type": tags.get("TYPE", ""),
                "filename": tags.get("FILENAME", ""),
                "body": body.group(1) if body else "",
            }
        )
    return docs


def kept_documents(docs: list[dict]) -> list[dict]:
    """The 10-K main document and the EX-13 exhibits, in filing order."""
    return [d for d in docs if KEPT_TYPES.match(d["type"].upper())]


def as_html(doc: dict) -> str:
    """HTML body of a document; plain-text documents (pre-2001) are wrapped in <pre>."""
    body = doc["body"].strip()
    body = re.sub(r"^<XBRL>|</XBRL>$", "", body).strip()
    if re.search(r"<(html|body|table|p|div)\b", body[:5000], re.I):
        return body
    return f"<html><body><pre>{html.escape(body)}</pre></body></html>"


def fetch_filing(client: Client, filing: Filing, out_dir: Path) -> list[Path]:
    """Download one filing and write its kept documents as HTML files. Idempotent."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.html"))
    if existing:
        return existing
    acc_nodash = filing.accession.replace("-", "")
    url = ARCHIVE_URL.format(cik=filing.cik, acc_nodash=acc_nodash, acc=filing.accession)
    docs = kept_documents(split_submission(client.get(url).text))
    if not docs:
        raise ValueError(f"no 10-K or EX-13 document in {filing.accession}")
    paths = []
    for i, doc in enumerate(docs):
        name = f"{i:02d}_{re.sub(r'[^A-Za-z0-9.-]', '_', doc['type'])}.html"
        path = out_dir / name
        path.write_text(as_html(doc), encoding="utf-8")
        paths.append(path)
    return paths
