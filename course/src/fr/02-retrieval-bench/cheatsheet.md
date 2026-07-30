[English](../../en/02-retrieval-bench/cheatsheet.md)

# Bloc 2 - Fiche de révision

Un encadré par notion. Détails, nombres et sources : [cours](README.md).

---

### Le protocole d'abord
Écrire chaque choix (données, découpage, configs, métriques, tests), **figer le fichier, puis lancer**.
Un changement ultérieur est un *amendement* : quoi, pourquoi, et si les résultats avaient déjà été vus.
Définir les choses après avoir vu les résultats = ajuster l'histoire au résultat obtenu.

### FinQA comme benchmark de recherche
- Jeu de données de QA : une **page** de 10-K par enregistrement + faits justificatifs (`gold_inds`) + un programme de raisonnement.
- Regrouper les 380 pages de test dans un seul index → **quasi-doublons** (même entreprise, autres années).
- Les questions nomment rarement l'entreprise → l'ajouter : `"{company}: {question}"`.
- Jeu de référence au niveau du **fait**, mis en correspondance avec les fragments (chunks) **pour chaque découpage** → les deux découpages affrontent les mêmes preuves.

### Métriques avec plusieurs faits de référence
| | 1 si… |
|---|---|
| `pass_all@k` | **chaque** fait de référence est dans le top-k (une soustraction a besoin des deux nombres) |
| `pass_any@k` | au moins un fait de référence dans le top-k |
| `recall@k` | part des faits de référence dans le top-k (crédit partiel) |
| `pass_all@Ntok` | `pass_all` sur le préfixe classé qui tient dans N tokens |

**Le k égal est inéquitable entre découpages** : des fragments plus longs envoient plus de tokens. Comparer à **budget de tokens** égal.

### Intervalle de confiance par bootstrap
Rééchantillonner les requêtes avec remise 10,000×, recalculer la moyenne, prendre les quantiles 2.5 % / 97.5 %.
n = 1,147, taux ≈ 60 % → environ ±2.8 points.

### McNemar exact (apparié)
Mêmes requêtes, deux systèmes. Seules les requêtes **discordantes** comptent :
`a_only` (A gagne), `b_only` (B gagne). Sous H0, `b_only` ~ Binomiale(`a_only` + `b_only`, 0.5).
Bien plus sensible que « les intervalles se chevauchent-ils ? ».

### Correction de Holm
m tests : trier les p-valeurs, multiplier la i-ème plus petite par (m − i + 1), garder la suite monotone.
Contrôle P(au moins un faux positif) ≤ α. Toujours au moins aussi puissante que Bonferroni.
10 tests à α = 0.05 sans correction → jusqu'à 40 % de risque d'un faux positif.

### Résultats sur FinQA (`pass_all@10`, entreprise dans la requête)
| | naïf | conscient des tableaux |
|---|---|---|
| dense | 0.674 | 0.516 |
| hybride | 0.726 | 0.542 |
| + reclassement | 0.840 | 0.605 |
| + fragments contextualisés | **0.944** | **0.811** |

- Chaque couche ajoute ; **contexte ≈ reclasseur (reranker)** en gain, et coûte **0 ms** au moment de la requête.
- BM25 > dense sur les rapports financiers (postes exacts, années).
- Reclasseur ≈ 350–450 ms/requête (50 candidats) ; tout le reste < 15 ms.

### Cinq façons d'échouer (exploratoire)
`hit` · `partial` (certains faits de référence) · top-1 **autre entreprise** · top-1 même entreprise **autre page/année** · top-1 bonne page **mauvais fragment**.
Le contexte supprime presque les échecs dus à la mauvaise entreprise (39 → 2). Ce qui reste est surtout `partial`.

### Leçon sur le découpage
Un fragment **par ligne de tableau** perd (−13 à −23 pts) : les preuves d'une question sont dispersées sur
davantage de fragments, et `pass_all` a besoin de tous. Plus fin ≠ meilleur.
Essayer plutôt : un fragment par tableau, des groupes de lignes avec l'en-tête, ou **small-to-big** (rechercher une ligne, renvoyer son tableau).

### Entité : requête vs filtre
- **Filtre** sur métadonnées portant sur l'entreprise : +9.5 pts, gratuit. Extraire l'entité, filtrer dessus.
- Les fragments contextualisés placent l'entité *dans* chaque fragment → la requête peut la retrouver sans filtre.
- Les deux se recouvrent : l'essentiel du gain du contexte ici est la désambiguïsation (émetteur, année).

### Note d'exploitation (GPU de 8 GB)
Ollama garde le LLM en mémoire après la contextualisation → le modèle de plongement (embedding) manque de mémoire.
Décharger d'abord : `ollama stop <model>` ou `keep_alive: 0` dans l'API.

---

## Glossaire (FR → EN)

| Français | English | Définition |
|---|---|---|
| protocole (pré-enregistrement) | protocol (pre-registration) | chaque choix d'évaluation écrit et figé avant le premier résultat |
| amendement | amendment | changement consigné apporté à un protocole figé, avec sa raison et son moment |
| jeu de référence | golden set | questions accompagnées de leurs preuves connues |
| fait de référence | gold fact | phrase ou ligne de tableau annotée comme preuve (`gold_inds`) |
| quasi-doublon | near-duplicate | page presque identique à une autre (même entreprise, autre année) |
| granularité | granularity | taille de l'unité de recherche (le fragment) |
| découpage conscient des tableaux | table-aware chunking | découpage qui ne sépare jamais une ligne de son en-tête |
| budget de tokens | token budget | nombre maximal de tokens de contexte récupéré envoyés au LLM |
| - | `pass_all@k` | 1 si chaque fait de référence est dans le top-k |
| intervalle de confiance (IC) | confidence interval (CI) | plage qui contient la vraie valeur avec une probabilité annoncée |
| bootstrap (rééchantillonnage) | bootstrap | estimer la variabilité en rééchantillonnant les requêtes avec remise |
| test apparié | paired test | compare deux systèmes sur les mêmes requêtes |
| paire discordante | discordant pair | requête résolue par un système et pas par l'autre |
| test de McNemar | McNemar test | test binomial exact sur les paires discordantes |
| comparaisons multiples | multiple comparisons | effectuer beaucoup de tests gonfle le risque d'un faux positif |
| correction de Holm | Holm correction | ajustement séquentiel descendant des p-valeurs qui contrôle l'erreur par famille |
| taux d'erreur par famille | family-wise error rate (FWER) | probabilité d'au moins un faux positif parmi tous les tests |
| reclasseur | reranker | modèle de deuxième étape qui renote les candidats de la première étape |
| fragment contextualisé | contextual chunk | fragment précédé d'une phrase écrite par un LLM qui le situe dans son document |
| ingestion / indexation | ingestion | étape hors ligne qui découpe, enrichit et indexe les documents |
| filtre sur métadonnées | metadata filter | restreindre la recherche aux fragments ayant un attribut donné (entreprise, année) |
| mode d'échec | failure mode | catégorie de raison pour laquelle une requête a échoué |
| analyse exploratoire | exploratory analysis | analyse définie après avoir vu les résultats : décrit, ne classe jamais |
| recherche small-to-big | small-to-big retrieval | rechercher une petite unité (ligne), renvoyer son parent plus grand (tableau) |
| latence p50 / p95 | latency p50 / p95 | temps médian / au 95e percentile par requête |
