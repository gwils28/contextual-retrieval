[English](README.md)

# Armor Gestion : des réponses sourcées sur des rapports annuels complets

Un assistant pour analystes qui répond à des questions chiffrées sur 20 rapports 10-K complets
(10 sociétés) et cite la cellule de tableau ou le paragraphe d'où vient chaque nombre. Armor Gestion
est un client fictif ; les rapports sont réels (SEC EDGAR).

## Résultats

145 questions d'évaluation issues de FinQA, exécutées une seule fois selon un protocole figé
au préalable ([`configs/protocol.yaml`](configs/protocol.yaml), en anglais).

| Question | Résultat |
|---|---|
| Toutes les preuves sont-elles dans les 20 premiers fragments ? | 82 % avec le découpage naïf, 73 % avec le découpage qui respecte les tableaux |
| La réponse est-elle juste ? | 66 % avec le pipeline fixe, 63 % avec l'agent (aucune différence démontrée) |
| La réponse est-elle servie mais fausse ? | 20 % pour le fixe, 23 % pour l'agent |
| Des nombres sans source ont-ils été servis ? | aucun |
| Combien coûtent 1 000 questions ? | 19 USD pour le fixe, 40 USD pour l'agent (prix public) |

Trois objectifs avaient été fixés avant les résultats :

| Objectif | Résultat | Atteint |
|---|---|---|
| Aucun nombre servi sans source | 0 | oui |
| Preuves complètes dans les 10 premiers fragments pour au moins 80 % des questions | 76 % | **non** |
| Latence p95 de 10 s au plus | 3.5 s à travers l'API | oui |

Un nombre sourcé n'est pas toujours le bon. Le garde-fou vérifie d'où vient chaque nombre, pas
s'il répond à la question : un analyste doit donc toujours relire les réponses.

Décisions (en anglais) : [découpage (ADR-0003)](docs/adr-0003-chunking-full-filings.md),
[agent (ADR-0004)](docs/adr-0004-agent-full-filings.md). Choix faits avant l'évaluation :
[journal de développement](results/development/README.md).

## Fonctionnement

1. **Ingestion :** chaque 10-K est imprimé en PDF, puis analysé avec Docling en paragraphes et
   tableaux.
2. **Indexation :** fragments (chunks) de 200 tokens avec un en-tête (société, année, section), dans
   Postgres avec pgvector et dans OpenSearch (BM25).
3. **Recherche :** les deux recherches sont fusionnées, puis un reclasseur (reranker) garde les 20
   meilleurs fragments sur 150.
4. **Génération :** Claude Sonnet écrit les étapes du calcul ; le code calcule le résultat.
5. **Garde-fou :** chaque nombre doit être écrit dans le fragment qu'il cite. Sinon, le code
   cherche le bon fragment, et refuse de répondre s'il n'en trouve pas.

## Utilisation

Les commandes se lancent depuis la racine du dépôt. Il faut Docker, un GPU NVIDIA et un fichier
`.env` avec `SEC_USER_AGENT` (EDGAR) et `ANTHROPIC_API_KEY` (génération).

```bash
uv sync --all-packages --all-extras
make armor-align       # télécharge, analyse et aligne les rapports
make armor-chunk
make armor-index       # démarre Postgres et OpenSearch
make armor-api         # http://127.0.0.1:8090 (appels API payants)
curl -s localhost:8090/ask -H 'content-type: application/json' \
  -d '{"question": "what was the percentage change in revenue from 2011 to 2012?", "filing": "UNP/2012"}'
```

`make armor-report` recalcule les tableaux à partir des exécutions enregistrées, sans appel API.
`make armor-gate` lance le contrôle de recherche utilisé en intégration continue.

## Ce qui n'a pas été fait

- Les contextes de fragments écrits par un LLM sur le corpus complet : abandonnés pour économiser
  environ 11 h 30 de GPU. Une comparaison partielle figure dans le journal de développement.
- La réindexation automatique des nouveaux rapports, le rapport de dérive des requêtes et un cours
  pour ce projet.
- Tout test avec de vrais analystes : le gain de temps de recherche n'a pas été mesuré.
