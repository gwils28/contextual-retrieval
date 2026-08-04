"""Labels shown to the reader (chart titles, axes, legends, printed sentences), in English and
French.

Notebooks never hard-code a sentence they display: they call ``t(key, **values)`` after
``set_lang("en" | "fr")``. Code identifiers that a cell prints as ``name=value`` (``grounded=``,
``pass_all@10``) and data (FinQA text, column names that are metric ids) stay as they are.

A label is a format string (``str.format``) or, for small display tables, any object; both
languages of a key must have the same type and, for strings, the same placeholders.
"""

from __future__ import annotations

import string
from typing import Any

LANGS = ("en", "fr")
_lang = "en"


def set_lang(lang: str) -> None:
    global _lang
    if lang not in LANGS:
        raise ValueError(f"unknown language {lang!r}; expected one of {LANGS}")
    _lang = lang


def get_lang() -> str:
    return _lang


def t(key: str, **values: Any) -> Any:
    """The label ``key`` in the current language, formatted with ``values`` if it is a string."""
    try:
        label = LABELS[key][_lang]
    except KeyError:
        raise KeyError(f"no label {key!r} for language {_lang!r}") from None
    return label.format(**values) if isinstance(label, str) else label


def placeholders(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


_SURVEY_ROWS = {
    "en": ["agent cardinality", "control structure", "knowledge representation",
           "knowledge dependency", "reasoning mode", "reasoning depth", "retrieval adaptivity",
           "scalability", "latency", "engineering complexity", "best-fit scenarios"],
    "fr": ["cardinalité d'agents", "structure de contrôle", "représentation des connaissances",
           "dépendance aux connaissances", "mode de raisonnement", "profondeur de raisonnement",
           "adaptativité de la recherche", "passage à l'échelle", "latence",
           "complexité d'ingénierie", "scénarios les plus adaptés"],
}

_SURVEY_TABLE = {
    "en": {
        "single-agent": ["single", "centralized", "unstructured", "low", "implicit, LLM-driven",
                         "low to moderate", "limited", "moderate", "low", "low",
                         "simple QA and routing"],
        "multi-agent": ["multiple", "flat", "unstructured or hybrid", "moderate",
                        "distributed across agents", "moderate to high", "high", "high",
                        "moderate", "moderate", "multi-domain synthesis"],
        "hierarchical / corrective": ["multiple (tiered)", "hierarchical / evaluator-based",
                                      "unstructured or hybrid", "moderate",
                                      "strategic, supervisory control", "high", "high",
                                      "moderate", "high", "high",
                                      "high-stakes, reliability-critical"],
        "graph / document-centric": ["multiple", "adaptive / structured",
                                     "graph-based or document-centric",
                                     "high, sensitive to graph quality",
                                     "relational or symbolic + LLM", "high, multi-hop", "high",
                                     "moderate", "moderate to high", "high",
                                     "knowledge-intensive, relational"],
    },
    "fr": {
        "mono-agent": ["un seul", "centralisée", "non structurée", "faible",
                       "implicite, pilotée par le LLM", "faible à modérée", "limitée",
                       "modéré", "faible", "faible", "QA simple et routage"],
        "multi-agents": ["plusieurs", "à plat", "non structurée ou hybride", "modérée",
                         "distribué entre agents", "modérée à élevée", "élevée", "élevé",
                         "modérée", "modérée", "synthèse multi-domaines"],
        "hiérarchique / correctif": ["plusieurs (par niveaux)",
                                     "hiérarchique / à évaluateur",
                                     "non structurée ou hybride", "modérée",
                                     "contrôle stratégique, supervision", "élevée", "élevée",
                                     "modéré", "élevée", "élevée",
                                     "enjeux élevés, fiabilité critique"],
        "graphe / centré document": ["plusieurs", "adaptative / structurée",
                                     "graphe ou centrée document",
                                     "élevée, sensible à la qualité du graphe",
                                     "relationnel ou symbolique + LLM",
                                     "élevée, multi-sauts", "élevée", "modéré",
                                     "modérée à élevée", "élevée",
                                     "intensif en connaissances, relationnel"],
    },
}

_OURS_ROWS = {
    "en": ["agent cardinality", "control structure", "autonomy", "knowledge representation",
           "patterns"],
    "fr": ["cardinalité d'agents", "structure de contrôle", "autonomie",
           "représentation des connaissances", "patrons"],
}

_OURS_TABLE = {
    "en": {
        "fixed": ["none (workflow)", "fixed chain", "none", "unstructured chunks", "1 LLM call"],
        "agentic": ["single", "centralized, LLM-driven", "bounded: 6 tool calls, 8,000 tokens",
                    "unstructured chunks, chunk and page granularity", "tool use"],
        "cascade": ["single, conditional", "rule-based routing", "none in the router",
                    "unstructured chunks", "routing + tool use"],
    },
    "fr": {
        "fixed": ["aucun (workflow)", "chaîne fixe", "aucune", "fragments non structurés",
                  "1 appel au LLM"],
        "agentic": ["un seul", "centralisée, pilotée par le LLM",
                    "bornée : 6 appels d'outils, 8 000 tokens",
                    "fragments non structurés, granularité fragment et page",
                    "utilisation d'outils"],
        "cascade": ["un seul, conditionnel", "routage par règles", "aucune dans le routeur",
                    "fragments non structurés", "routage + utilisation d'outils"],
    },
}

LABELS: dict[str, dict[str, Any]] = {
    # Block 1 - retrieval fundamentals
    "b1.embedding_matrix": {
        "en": "embedding matrix: {shape} | norms: {norms} ...",
        "fr": "matrice des plongements : {shape} | normes : {norms} ...",
    },
    "b1.query_tokens": {"en": "query tokens: {tokens}", "fr": "tokens de la requête : {tokens}"},
    "b1.hand_bm25": {
        "en": "hand-computed BM25(q, d4) = {total:.4f}",
        "fr": "BM25(q, d4) calculé à la main = {total:.4f}",
    },
    "b1.case": {"en": "{query} (gold = doc {gold})", "fr": "{query} (référence = doc {gold})"},
    # Block 2 - data and golden set
    "b2.corpus_size": {
        "en": "{pages} unique pages, {questions} questions, {companies} companies",
        "fr": "{pages} pages uniques, {questions} questions, {companies} entreprises",
    },
    "b2.naming_share": {
        "en": "questions naming their company: {share:.1%}",
        "fr": "questions qui nomment leur entreprise : {share:.1%}",
    },
    "b2.multi_year": {
        "en": "{multi} of {total} companies have pages from several years",
        "fr": "{multi} entreprises sur {total} ont des pages de plusieurs années",
    },
    "b2.col_mean_tokens": {"en": "mean tokens", "fr": "tokens (moyenne)"},
    "b2.col_median_tokens": {"en": "median tokens", "fr": "tokens (médiane)"},
    "b2.col_gold_sets": {"en": "gold sets / question", "fr": "ensembles de référence / question"},
    "b2.facts_cut": {
        "en": "gold facts cut across two naive chunks: {split}/{total} ({share:.1%})",
        "fr": "faits de référence coupés entre deux fragments naïfs : "
              "{split}/{total} ({share:.1%})",
    },
    "b2.rows_cut": {
        "en": "gold table rows separated from their header row: {cut}/{total} ({share:.1%})",
        "fr": "lignes de tableau de référence séparées de leur en-tête : "
              "{cut}/{total} ({share:.1%})",
    },
    "b2.headerless": {
        "en": "{n} of {total} tables are headerless",
        "fr": "{n} tableaux sur {total} n'ont pas d'en-tête",
    },
    "b2.vs_population": {"en": "vs population", "fr": "contre population"},
    # Block 2 - results
    "b2.chunking_title": {"en": "{strategy} chunking", "fr": "découpage {strategy}"},
    "b2.latency_axis": {
        "en": "median latency per query (ms, log scale)",
        "fr": "latence médiane par requête (ms, échelle log)",
    },
    "b2.pass_axis": {"en": "pass_all@10 (95 % CI)", "fr": "pass_all@10 (IC à 95 %)"},
    # Block 2 - error analysis
    "b2.share_axis": {
        "en": "share of questions (pass_all@10, main setting)",
        "fr": "part des questions (pass_all@10, réglage principal)",
    },
    "b2.rescue_question": {"en": "QUESTION   [{company}] {question}",
                           "fr": "QUESTION   [{company}] {question}"},
    "b2.rescue_found": {
        "en": "           dense found {found}/{total} gold chunks in its top 10",
        "fr": "           le dense trouve {found}/{total} fragments de référence dans son top 10",
    },
    "b2.rescue_missed": {"en": "MISSED     (BM25 rank {rank}) {text}",
                         "fr": "MANQUÉ     (rang BM25 {rank}) {text}"},
    "b2.rescue_dense_top": {"en": "DENSE #1   ({company}) {text}",
                            "fr": "DENSE n°1  ({company}) {text}"},
    "b2.no_contextual": {
        "en": "No contextual results yet: run `make b2-contextualize b2-contextual b2-report "
              "b2-analysis`.",
        "fr": "Pas encore de résultats contextuels : lancez `make b2-contextualize b2-contextual "
              "b2-report b2-analysis`.",
    },
    # Block 3 - systems
    "b3.case_good": {"en": "good", "fr": "correct"},
    "b3.case_wrong_citation": {"en": "wrong citation", "fr": "citation fausse"},
    "b3.case_no_numbers": {"en": "no numbers", "fr": "aucun nombre"},
    "b3.new_chunks": {"en": "new chunks: {n}", "fr": "nouveaux fragments : {n}"},
    "b3.agent_added": {
        "en": "gold: {gold} | chunks added by the agent: {added}",
        "fr": "référence : {gold} | fragments ajoutés par l'agent : {added}",
    },
    "b3.tolerance_case": {
        "en": "pred {pred:.5f}  gold {gold:.5f}  relative error {error:.1%}  scored correct: "
              "{correct}",
        "fr": "prédit {pred:.5f}  référence {gold:.5f}  erreur relative {error:.1%}  "
              "compté juste : {correct}",
    },
    "b3.tolerance_used": {"en": "tolerance used: {tol}", "fr": "tolérance appliquée : {tol}"},
    "b3.keep_fixed": {"en": "keep fixed", "fr": "garder le fixe"},
    "b3.kept_fixed": {"en": "kept fixed", "fr": "gardée en fixe"},
    # Block 3 - results
    "b3.usd_axis": {"en": "USD per 1,000 questions (API price)",
                    "fr": "USD pour 1 000 questions (prix API)"},
    "b3.latency_axis": {"en": "latency p50 (ms, end to end)",
                        "fr": "latence p50 (ms, de bout en bout)"},
    "b3.accuracy_axis": {"en": "exec. accuracy", "fr": "exactitude d'exécution"},
    "b3.cost_title": {
        "en": "Fixed: the cheapest system, and the highest accuracy estimate after the oracle "
              "(grey)",
        "fr": "Fixe : le système le moins cher, et la meilleure exactitude estimée après "
              "l'oracle (gris)",
    },
    # Block 4 - taxonomy and process
    "b4.survey_rows": _SURVEY_ROWS,
    "b4.survey_table": _SURVEY_TABLE,
    "b4.ours_rows": _OURS_ROWS,
    "b4.ours_table": _OURS_TABLE,
    "b4.search_new": {"en": "search, new candidates", "fr": "recherche, nouveaux candidats"},
    "b4.search_nothing": {"en": "search, nothing new", "fr": "recherche, rien de nouveau"},
    "b4.read_adds": {"en": "read, adds evidence", "fr": "lecture, ajoute des preuves"},
    "b4.read_nothing": {"en": "read, adds nothing", "fr": "lecture, n'ajoute rien"},
    "b4.invalid": {"en": "invalid", "fr": "invalide"},
    "b4.calls_axis": {"en": "tool calls (sum over questions)",
                      "fr": "appels d'outils (somme sur les questions)"},
    "b4.process_title": {
        "en": "Most reads add nothing: the agent re-reads chunks it already holds",
        "fr": "La plupart des lectures n'ajoutent rien : l'agent relit des fragments qu'il a "
              "déjà",
    },
    "b4.in_initial": {"en": "  (in the initial top-10)", "fr": "  (dans le top 10 initial)"},
    # L2 - guardrail and generators
    "l2.first_answer": {"en": "first answer   : {program}", "fr": "première réponse : {program}"},
    "l2.problems": {"en": "unsourced      : {problems}", "fr": "non sourcé      : {problems}"},
    "l2.recited": {"en": "after re-citing: {program} (citations changed: {n})",
                   "fr": "après re-citation : {program} (citations changées : {n})"},
    "l2.grounded": {"en": "grounded before / after: {before} / {after}",
                    "fr": "ancré avant / après : {before} / {after}"},
    "l2.served_axis": {"en": "answers served", "fr": "réponses servies"},
    "l2.accuracy_axis": {"en": "exec. accuracy (over all questions)",
                         "fr": "exactitude d'exécution (sur toutes les questions)"},
    "l2.wrong_axis": {"en": "wrong answers served", "fr": "réponses fausses servies"},
    "l2.gate_title": {
        "en": "The gate costs the 7B answers; the generator, not the gate, moves accuracy",
        "fr": "Le garde-fou coûte des réponses au 7B ; c'est le générateur, pas le garde-fou, qui "
              "fait l'exactitude",
    },
    "l2.example_question": {"en": "question: {question}", "fr": "question : {question}"},
    "l2.example_gold": {"en": "gold answer: {gold}", "fr": "réponse de référence : {gold}"},
    "l2.variant_outcome": {"en": "{variant:12s} -> {outcome}", "fr": "{variant:12s} -> {outcome}"},
    "l2.refused": {"en": "refused ({status})", "fr": "refusée ({status})"},
    "l2.served": {"en": "served: {program}", "fr": "servie : {program}"},
    "l2.spend": {"en": "API spend of the whole POC: {usd:.2f} USD",
                 "fr": "dépense API de tout le POC : {usd:.2f} USD"},
}
