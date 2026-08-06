# Armor Gestion - corpus and alignment log

Protocol: [`configs/protocol.yaml`](../../configs/protocol.yaml) (armor-v1, amendments A1-A2).
Numbers below come from `make armor-questions` (`python -m armor.align`, `python -m armor.questions`);
the table is [`alignment.csv`](alignment.csv).

## Corpus

`make armor-select` ranks the (ticker, fiscal year) pairs by their number of FinQA questions
(train + dev + test) and keeps the first 20 whose 10-K is on EDGAR
([`filings.csv`](../../configs/filings.csv)). MRO/2008 and MRO/2009 were skipped: Marathon Oil
is no longer in the SEC ticker table. None of the 20 filings has an EX-13 exhibit: the financial
statements are in the main 10-K document.

Each 10-K was printed to PDF by headless Chrome, then parsed by Docling (no OCR, TableFormer
accurate): 20 filings, 5,486 pages, 36,945 paragraphs and 4,220 tables, about 18 minutes on the
local GPU. Raw HTML and PDF are in `data/raw/edgar/` (sha256 in `data/MANIFEST.json`).

## Pilot (go / no-go)

On ETR/2008, C/2008 and GS/2012 (the 3 highest-ranked filings with distinct tickers), the first
rule aligned 87.1 % of the questions. A spot check found a gold table row matched to an unrelated
table: FinQA writes negatives and percents twice (`-12.0 ( 12.0 )`), so the number was counted
twice and found in a row with a label score of 0. Amendment A1 counts such cells once and
requires half of the label's tokens for a numeric match. After A1: 93.1 % aligned, 15 of 15
random table matches correct. Above the 60 % threshold: go.

## All 20 filings

| | value |
|---|---|
| questions on the 20 filings | 1,090 |
| fully aligned | 981 (0.900) |
| text facts located | 502 / 573 |
| table facts located | 1,307 / 1,353 |
| `table_cell_recall` (ingestion) | 0.840 |
| located facts with a single matching element | 1,426 / 1,809 |

- Text facts fail more than table facts: Docling splits or merges paragraphs differently from
  FinQA's sentences (median best containment of a failed text fact: 0.71), and some FinQA
  "sentences" are table captions (`amount ( in millions ) .`).
- `table_cell_recall` is a lower bound of the parser's quality: some FinQA pages come from the
  glossy annual report, not the 10-K, and their tables are absent from the 10-K or laid out
  differently (GS/2017 0.64, AWK/2018 0.65; UNP filings 0.92-0.94).
- When a fact matches several elements (the same row in two tables, for example a summary and a
  segment table), retrieval counts the fact as found if any of them is retrieved.

## Question sets (amendment A2)

| set | questions | table / table+text / text |
|---|---|---|
| evaluation (FinQA test, minus the Block 3 development questions) | 145 | 88 / 18 / 39 |
| development (FinQA train + dev), retrieval | 825 | 535 / 107 / 183 |
| development, generator and agent sample (`generation_dev`) | 100 | 65 / 13 / 22 |
| development, CI fixture (`ci`) | 30 | 20 / 3 / 7 |
