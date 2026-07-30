import json
from pathlib import Path

from ragbench import course


def notebook(*cells):
    return json.dumps({
        "cells": [{"cell_type": t, "source": s, "metadata": {}} for t, s in cells],
        "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
    })


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def make_pair(src: Path, en_code='set_lang("en")\nx = 1', fr_code='set_lang("fr")\nx = 1'):
    write(src / "en/b1/README.md", "[Français](../../fr/b1/README.md)\n# Course\n")
    write(src / "fr/b1/README.md", "[English](../../en/b1/README.md)\n# Cours\n")
    write(src / "en/b1/notebooks/n.ipynb", notebook(("markdown", "Hello"), ("code", en_code)))
    write(src / "fr/b1/notebooks/n.ipynb", notebook(("markdown", "Bonjour"), ("code", fr_code)))


def test_language_link_has_same_depth_in_sources_and_output():
    assert course.language_link(Path("b1/README.md"), "en") == "../../fr/b1/README.md"
    assert course.language_link(Path("README.md"), "fr") == "../en/README.md"


def test_valid_pair_passes(tmp_path):
    make_pair(tmp_path)
    assert course.check(tmp_path).ok


def test_missing_twin_is_reported(tmp_path):
    make_pair(tmp_path)
    write(tmp_path / "en/b1/exercises.md", "[Français](../../fr/b1/exercises.md)\n")
    report = course.check(tmp_path)
    assert any("missing in fr" in p for p in report.problems)


def test_code_must_match_apart_from_language(tmp_path):
    make_pair(tmp_path, fr_code='set_lang("fr")\nx = 2')
    report = course.check(tmp_path)
    assert any("code cell 1 differs" in p for p in report.problems)


def test_notebook_must_set_its_own_language(tmp_path):
    make_pair(tmp_path, fr_code='set_lang("en")\nx = 1')
    report = course.check(tmp_path)
    assert any("set_lang must be called once with 'fr'" in p for p in report.problems)


def test_markdown_without_twin_link_is_reported(tmp_path):
    make_pair(tmp_path)
    write(tmp_path / "fr/b1/README.md", "# Cours\n")
    report = course.check(tmp_path)
    assert any("no link to its twin" in p for p in report.problems)


def test_build_copies_markdown_and_check_built(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    write(src / "en/b1/README.md", "x")
    write(src / "fr/b1/README.md", "y")
    for lang in course.LANGS:
        course.build(lang, src=src, out=out)
    assert (out / "fr/b1/README.md").read_text() == "y"
    assert course.check_built(out, src).ok


def test_repository_course_sources_are_in_parity():
    if (course.COURSE / "src").exists():
        report = course.check()
        assert report.ok, report.problems
