[Français](README.fr.md)

# Contextual Retrieval - Advanced RAG & Agentic RAG, measured

A hands-on, measured study of retrieval quality in RAG systems: dense vs hybrid (BM25 + RRF)
vs cross-encoder reranking vs Contextual Retrieval, on financial filings (FinQA). It also
looks at when to escalate from a fixed pipeline to an agentic retriever.

> **Discipline:** retrieval is evaluated separately from generation. Never judge retrieval
> by looking at the answer.

## Roadmap

| Block | Topic | Status |
|-------|-------|--------|
| [B1 - Watch](course/en/01-watch/) | Contextual Retrieval, A-RAG, advanced retrieval patterns | done |
| [B2 - Retrieval bench](course/en/02-retrieval-bench/) | Pass@k / recall / latency across 4 configs × 2 chunkings | done |
| [B3 - System design](course/en/03-system-design/) | Fixed vs agentic RAG, split evaluation, layer economics | done |
| [B4 - Reading](course/en/04-reading/) | Agentic RAG survey - taxonomy | done |
| [L2 - Armor Gestion](course/en/05-armor-gestion/) | Client case: a sourced-numbers guardrail, local 7B vs API generator ([design dossier](deliverable-2-armor-gestion/)) | done |
| [Armor Gestion on full filings](armor-gestion/) | The L2 design built and evaluated on 20 complete 10-K filings, with an API and a CI gate | done |

Each block ships a course (`README.md`), executed notebooks, a cheat-sheet and corrected
exercises, in English (`course/en/`) and French (`course/fr/`). Terminology:
[`GLOSSARY.md`](GLOSSARY.md). Results, protocols and decisions stay in English
(`blocks/*/results/`, `configs/`, ADRs).

## Setup

```bash
uv sync
make test
make course-check   # every course file exists in both languages
make course         # executes the notebooks in both languages
```

Scope, decisions and working method: [`docs/charter.md`](docs/charter.md).
