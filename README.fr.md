[English](README.md)

# Contextual Retrieval - RAG avancé et RAG agentique, mesurés

Une étude pratique et mesurée de la qualité de la recherche dans les systèmes RAG : recherche
dense contre hybride (BM25 + RRF), contre reclassement par encodeur croisé, contre Contextual
Retrieval, sur des rapports financiers (FinQA). Elle examine aussi quand passer d'un pipeline
fixe à une recherche agentique.

> **Discipline :** la recherche est évaluée séparément de la génération. On ne juge jamais la
> recherche en regardant la réponse.

## Feuille de route

| Bloc | Sujet | État |
|------|-------|------|
| [B1 - Veille](course/fr/01-watch/) | Contextual Retrieval, A-RAG, patrons de recherche avancés | terminé |
| [B2 - Banc d'essai](course/fr/02-retrieval-bench/) | Pass@k / rappel / latence sur 4 configurations × 2 découpages | terminé |
| [B3 - Conception de système](course/fr/03-system-design/) | RAG fixe contre agentique, évaluation par étape, économie des couches | terminé |
| [B4 - Lecture](course/fr/04-reading/) | Revue sur le RAG agentique : taxonomie | terminé |
| [L2 - Armor Gestion](course/fr/05-armor-gestion/) | Cas client : garde-fou sur les chiffres sourcés, générateur local 7B contre API ([dossier de conception](deliverable-2-armor-gestion/), en anglais) | terminé |
| [Armor Gestion sur rapports complets](armor-gestion/README.fr.md) | La conception du L2 réalisée et évaluée sur 20 rapports 10-K complets, avec une API et un contrôle en CI | terminé |

Chaque bloc fournit un cours (`README.md`), des notebooks exécutés, une fiche de révision et des
exercices corrigés, en anglais (`course/en/`) et en français (`course/fr/`). Terminologie :
[`GLOSSARY.md`](GLOSSARY.md). Les résultats, protocoles et décisions restent en anglais
(`blocks/*/results/`, `configs/`, ADR).

## Installation

```bash
uv sync
make test
make course-check   # chaque fichier du cours existe dans les deux langues
make course         # exécute les notebooks dans les deux langues
```

Périmètre, décisions et méthode de travail : [`docs/charter.md`](docs/charter.md) (en anglais).
