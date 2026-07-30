"""Bilingual course material: build and parity check.

Layout (see docs/charter.md):

    course/src/en/<block>/...   sources, English
    course/src/fr/<block>/...   sources, French (same file names)
    course/en/<block>/...       generated: Markdown copied, notebooks executed
    course/fr/<block>/...

The two versions share their code: a French notebook has the same code cells as its English
twin, except the language passed to ``set_lang``. Only Markdown cells and Markdown files are
translated; text a cell displays comes from ``ragbench.labels``.

    python -m ragbench.course check          # parity of the sources (fast, no execution)
    python -m ragbench.course build [--lang en|fr] [--only <block>]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / "course"
LANGS = ("en", "fr")
SET_LANG = re.compile(r"""set_lang\(\s*["'](en|fr)["']\s*\)""")


def other(lang: str) -> str:
    return "fr" if lang == "en" else "en"


def source_files(src: Path, lang: str) -> set[Path]:
    """Course files of one language, relative to ``src/<lang>``."""
    base = src / lang
    return {
        p.relative_to(base)
        for p in base.rglob("*")
        if p.is_file() and ".ipynb_checkpoints" not in p.parts
    }


def normalized_code(cell_source: str) -> str:
    return SET_LANG.sub('set_lang("<lang>")', cell_source)


def cells(path: Path) -> list[dict]:
    return json.loads(path.read_text())["cells"]


def text(cell: dict) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def language_link(rel: Path, lang: str) -> str:
    """Relative link from a course Markdown file to its twin in the other language.

    The same link works in the sources (course/src/<lang>/...) and in the generated output
    (course/<lang>/...): both sit at the same depth below their language folder.
    """
    up = "../" * len(rel.parts)
    return f"{up}{other(lang)}/{rel.as_posix()}"


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)

    def add(self, msg: str) -> None:
        self.problems.append(msg)

    @property
    def ok(self) -> bool:
        return not self.problems


def check_notebook_pair(en: Path, fr: Path, rel: Path, report: Report) -> None:
    a, b = cells(en), cells(fr)
    if [c["cell_type"] for c in a] != [c["cell_type"] for c in b]:
        report.add(f"{rel}: cell types differ between en and fr")
        return
    langs = {"en": set(), "fr": set()}
    for i, (ca, cb) in enumerate(zip(a, b, strict=True)):
        if ca["cell_type"] != "code":
            continue
        langs["en"].update(SET_LANG.findall(text(ca)))
        langs["fr"].update(SET_LANG.findall(text(cb)))
        if normalized_code(text(ca)) != normalized_code(text(cb)):
            report.add(f"{rel}: code cell {i} differs between en and fr")
    for lang, found in langs.items():
        if found != {lang}:
            report.add(f"{rel} ({lang}): set_lang must be called once with {lang!r}, got {found}")


def check_markdown(path: Path, rel: Path, lang: str, report: Report) -> None:
    head = path.read_text().splitlines()[:3]
    link = language_link(rel, lang)
    if not any(f"]({link})" in line for line in head):
        report.add(f"{rel} ({lang}): no link to its twin ({link}) in the first lines")


def check(src: Path = COURSE / "src") -> Report:
    """Every file exists in both languages, notebooks share their code, files link their twin."""
    report = Report()
    files = {lang: source_files(src, lang) for lang in LANGS}
    for lang in LANGS:
        for rel in sorted(files[lang] - files[other(lang)]):
            report.add(f"{rel}: in {lang}, missing in {other(lang)}")
    for rel in sorted(files["en"] & files["fr"]):
        if rel.suffix == ".ipynb":
            check_notebook_pair(src / "en" / rel, src / "fr" / rel, rel, report)
        elif rel.suffix == ".md":
            for lang in LANGS:
                check_markdown(src / lang / rel, rel, lang, report)
    return report


def check_built(out: Path = COURSE, src: Path = COURSE / "src") -> Report:
    """The generated folders hold exactly the source files."""
    report = Report()
    for lang in LANGS:
        built = source_files(out, lang) if (out / lang).exists() else set()
        expected = source_files(src, lang)
        for rel in sorted(expected - built):
            report.add(f"{lang}/{rel}: not built")
        for rel in sorted(built - expected):
            report.add(f"{lang}/{rel}: built file without a source")
    return report


def execute_notebook(source: Path, target: Path, timeout: int = 1800) -> None:
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    nb = nbformat.read(source, as_version=4)
    ExecutePreprocessor(timeout=timeout, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(target.parent)}}
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, target)


def build(lang: str, only: str | None = None, src: Path = COURSE / "src", out: Path = COURSE):
    for rel in sorted(source_files(src, lang)):
        if only and rel.parts[0] != only:
            continue
        source, target = src / lang / rel, out / lang / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel.suffix == ".ipynb":
            print(f"execute {lang}/{rel}", flush=True)
            execute_notebook(source, target)
        else:
            shutil.copyfile(source, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ragbench.course")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    b = sub.add_parser("build")
    b.add_argument("--lang", choices=LANGS)
    b.add_argument("--only", help="build one block folder, e.g. 02-retrieval-bench")
    args = parser.parse_args(argv)

    if args.cmd == "build":
        for lang in [args.lang] if args.lang else LANGS:
            build(lang, args.only)
        report = check_built() if not args.only else Report()
    else:
        report = check()
    for p in report.problems:
        print(f"PARITY: {p}", file=sys.stderr)
    print("course: ok" if report.ok else f"course: {len(report.problems)} problem(s)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
