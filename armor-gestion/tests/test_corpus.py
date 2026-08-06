from armor import align, corpus, edgar


def test_rows_and_pick_10k_prefers_period_then_earliest():
    page = {
        "accessionNumber": ["a1", "a2", "a3"],
        "form": ["10-K", "10-K", "10-K"],
        "reportDate": ["2008-12-31", "2008-12-31", "2007-12-31"],
        "filingDate": ["2009-06-01", "2009-03-02", "2008-03-01"],
    }
    filings = edgar.rows(page)
    assert edgar.pick_10k(filings, 2008)["accession"] == "a2"
    assert edgar.pick_10k(filings, 2005) is None


def test_pick_10k_falls_back_to_filing_year_when_period_missing():
    filings = [{"accession": "x", "form": "10-K", "report_date": "", "filing_date": "2001-03-01"}]
    assert edgar.pick_10k(filings, 2000)["accession"] == "x"


def test_split_submission_keeps_10k_and_ex13():
    text = (
        "<SEC-DOCUMENT><DOCUMENT>\n<TYPE>10-K\n<FILENAME>main.htm\n<TEXT>\n<html>a</html>\n"
        "</TEXT>\n</DOCUMENT><DOCUMENT>\n<TYPE>EX-13.1\n<TEXT>\nplain & text\n</TEXT>\n"
        "</DOCUMENT><DOCUMENT>\n<TYPE>EX-21\n<TEXT>\nx\n</TEXT>\n</DOCUMENT>"
    )
    docs = edgar.kept_documents(edgar.split_submission(text))
    assert [d["type"] for d in docs] == ["10-K", "EX-13.1"]
    assert edgar.as_html(docs[0]) == "<html>a</html>"
    assert "<pre>plain &amp; text</pre>" in edgar.as_html(docs[1])


def test_client_requires_user_agent(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    try:
        edgar.Client()
    except RuntimeError as e:
        assert "SEC_USER_AGENT" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_rank_filings_counts_all_splits():
    recs = {
        "train": [{"filename": "A/2008/page_1.pdf"}, {"filename": "B/2009/page_2.pdf"}],
        "test": [{"filename": "B/2009/page_5.pdf"}],
    }
    assert corpus.rank_filings(recs) == [("B/2009", 2), ("A/2008", 1)]


def test_normalize_and_numbers():
    assert align.normalize("Management’s 4,273") == "management's 4273"
    assert align.tokens("management 2019s discussion") == {"management", "s", "discussion"}
    assert align.numbers(["$ ( 1,234 )", "5.5%"]) == ["1234", "5.5"]
    assert align.is_subsequence(["4273", "6392"], ["2008", "4273", "6392"])
    assert not align.is_subsequence(["6392", "4273"], ["4273", "6392"])
    assert align.is_subsequence(["5.50"], ["5.5"])


def test_locate_text_and_row():
    paragraphs = [
        {"id": "p:X:1:0", "text": "Net revenue was $1,250 million in 2018."},
        {"id": "p:X:1:1", "text": "Headcount grew."},
    ]
    ids, score = align.locate_text("net revenue was $ 1250 million in 2018 .", paragraphs)
    assert ids == ["p:X:1:0"] and score == 1.0
    assert align.locate_text("something else entirely here", paragraphs)[0] == []
    tables = [
        {
            "id": "t:X:0",
            "rows": [
                ["In millions", "2008", "2007"],
                ["Carrying amount", "$ 4,273", "$ 6,392"],
                ["Other carrying amount", "4,273", "6,392"],
            ],
        }
    ]
    ids, _ = align.locate_row(["carrying amount", "$ 4273", "$ 6392"], tables)
    assert ids == ["t:X:0:1", "t:X:0:2"]  # both rows contain every label token
    ids, _ = align.locate_row(["in millions", "2008", "2007"], tables)
    assert ids == ["t:X:0:0"]


def test_finqa_duplicated_cells_and_label_floor():
    assert align.finqa_cell("-12.0 ( 12.0 )") == "12.0"
    assert align.finqa_cell("120% ( 120 % )") == "120"
    assert align.finqa_cell("$ 4273") == "$ 4273"
    tables = [{"id": "t:X:0", "rows": [["Exercise prices", "12.0"], ["Purchased power", "(12.0)"]]}]
    ids, _ = align.locate_row(["purchased power capacity", "-12.0 ( 12.0 )"], tables)
    assert ids == ["t:X:0:1"]
    assert align.locate_row(["unrelated label", "-12.0 ( 12.0 )"], tables)[0] == []


def test_questions_build_excludes_and_samples():
    from armor import questions

    def row(qid, split, kinds):
        facts = [{"kind": k, "elements": ["x"]} for k in kinds]
        return {"qid": qid, "split": split, "filing": "A/2008", "facts": facts, "aligned": True}

    aligned = [row(f"t{i}", "test", ["table"]) for i in range(5)]
    aligned += [row(f"d{i}", "train", ["table", "text"] if i % 3 else ["text"]) for i in range(150)]
    aligned.append({**row("u", "test", ["table"]), "aligned": False})
    out = questions.build(aligned, excluded={"t0"})
    evaluation = [r for r in out if r["role"] == "evaluation"]
    assert [r["qid"] for r in evaluation] == ["t1", "t2", "t3", "t4"]
    dev = [r for r in out if r["role"] == "development"]
    assert len(dev) == 150 and sum(r["generation_dev"] for r in dev) == 100
    assert sum(r["ci"] for r in dev) == 30
    assert all(r["generation_dev"] for r in dev if r["ci"])
    assert sum(r["generation_dev"] for r in dev if r["gold_type"] == "text") == 33
