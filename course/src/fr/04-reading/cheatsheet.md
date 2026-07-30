[English](../../en/04-reading/cheatsheet.md)

# Bloc 4 - Fiche de révision

Un encadré par notion. Détails et sources : [cours](README.md) · revue : Singh et al.,
arXiv:2501.09136 v4 (2026).

---

### Carte et territoire
Une revue (état de l'art) nomme ce qui existe (la **carte**) ; les expériences disent ce qui
marche ici (le **territoire**). Pour chaque affirmation, demandez-vous : *mesurée, citée ou
simplement affirmée ?*

### Cinq paradigmes de RAG
**Naïf** (rechercher puis lire ; pour la revue : recherche par mots-clés) → **Avancé** (dense,
reclassement, multi-sauts) → **Modulaire** (hybride, outils, composants interchangeables) →
**Sur graphe** (entités + relations) → **Agentique** (des agents décident comment rechercher).
Des couches, pas des remplacements.
Piège : « RAG naïf » = BM25 pour la revue, = embedding + top-k pour la plupart des praticiens.

### Un agent
**LLM** (rôle, tâche) + **mémoire** (court / long terme) + **planification** (décomposer,
s'autocritiquer) + **outils** (recherche, API, code). Notre agent du Bloc 3 : LLM + 4 outils de
recherche + mémoire à court terme.

### Quatre patrons agentiques
**Réflexion** (critiquer et réviser) · **planification** (décomposer) · **utilisation d'outils**
(appeler des fonctions) · **multi-agents** (des spécialistes collaborent). Réflexion et utilisation
d'outils sont matures ; planification et multi-agents sont moins prévisibles.

### Cinq patrons de workflow (d'après Anthropic, *Building effective agents*)
**Chaînage de prompts** (étapes fixes) · **routage** (classer, puis aiguiller) ·
**parallélisation** (sectionnement ou vote) · **orchestrateur-exécutants** (découpage à
l'exécution) · **évaluateur-optimiseur** (générer, noter, réviser).

### Workflow ou agent
Workflow = chemins de code écrits à l'avance. Agent = le modèle choisit son chemin à l'exécution.
Les workflows sont moins coûteux, plus prévisibles, plus faciles à tester → **commencez par là**.

### Taxonomie des architectures
| | en une ligne |
|---|---|
| mono-agent (routeur) | un agent choisit la source et synthétise |
| multi-agents | coordinateur + agents de recherche spécialisés, souvent en parallèle |
| hiérarchique | des niveaux : les agents du haut priorisent et délèguent |
| correctif (CRAG) | noter les documents trouvés ; s'ils sont faibles, réécrire la requête / chercher ailleurs |
| adaptatif (Adaptive-RAG) | classifieur sur la complexité de la requête : recherche nulle / en une étape / en plusieurs étapes |
| à base de graphe (Agent-G, GeAR) | recherche sur graphe + texte, avec un critique |
| ADW | workflows documentaires avec état et règles métier |

### Les dimensions de la Table 3
cardinalité · structure de contrôle · représentation des connaissances · dépendance aux
connaissances · mode de raisonnement · profondeur de raisonnement · adaptativité de la recherche ·
passage à l'échelle · latence · complexité d'ingénierie · cas d'usage les plus adaptés.
**Des jugements, pas des mesures.** Ligne manquante qui vaut d'être ajoutée : **autonomie** (qui
décide de l'étape suivante, qu'est-ce qui la borne).

### Nos systèmes sur la carte
fixe = RAG modulaire (workflow) · agentique = mono-agent, centralisé, utilisation d'outils,
autonomie bornée, route entre des *granularités* et non des sources (A-RAG) · cascade = workflow de
routage, signal *après* la réponse (≠ Adaptive-RAG, qui route *avant* la recherche selon la
complexité de la requête).

### Les leçons, vérifiées
- 10.1 pas le choix par défaut → **confirmée** (fixe 0.28 contre agentique 0.18, 7.6× moins cher).
- 10.3 la recherche est le goulot → **contredite ici** après le Bloc 2 : 67 / 94 échecs avec contexte complet.
- 10.4 contraindre l'autonomie → **confirmée, mais insuffisante** : un budget borne le coût, pas la décision d'arrêt.
- 10.5 évaluer le processus → **confirmée** : les traces expliquent la défaite.

### Métriques de processus
Mesurer *comment* l'agent dépense son budget, à partir de ses traces : appels par outil, lectures
qui n'apportent rien (81 %), relectures de fragments (chunks) déjà en main (97 % des `chunk_read`),
recherches sans nouveau candidat (23 %), fragments ajoutés par question (1.1). Elles suggèrent des
corrections que les métriques de résultat ne peuvent pas suggérer.

### Lire une revue de façon critique
Pas d'expériences → les notes sont des opinions. Les exemples de réponses contiennent des chiffres
illustratifs : ne les citez jamais. Confrontez les affirmations aux tableaux de la revue elle-même
(latence : « reduced » en 2.5, « moderate to high » dans la Table 3).

---

## Glossaire (FR / EN)

| Français | English | Définition |
|---|---|---|
| revue (état de l'art) | survey | article qui organise un domaine sans nouvelles expériences |
| taxonomie | taxonomy | classification selon des dimensions nommées |
| RAG modulaire | modular RAG | pipeline de composants interchangeables (hybride, reclassement…) |
| RAG sur graphe | graph RAG | recherche sur des entités et des relations |
| patron agentique | agentic pattern | réflexion, planification, utilisation d'outils, multi-agents |
| patron de workflow | workflow pattern | chaînage, routage, parallélisation, orchestrateur-exécutants, évaluateur-optimiseur |
| réflexion (autocritique) | reflection | le modèle critique et révise sa propre sortie |
| planification | planning | décomposer une tâche en sous-tâches choisies |
| orchestrateur-exécutants | orchestrator-workers | un modèle central délègue des sous-tâches décidées à l'exécution |
| évaluateur-optimiseur | evaluator-optimizer | générer, noter, réviser, en boucle |
| cardinalité d'agents | agent cardinality | nombre d'agents |
| structure de contrôle | control structure | centralisée, plate, hiérarchique |
| autonomie | autonomy | qui décide de l'étape suivante, et dans quelles limites |
| RAG correctif | corrective RAG (CRAG) | note la recherche et la corrige |
| RAG adaptatif | adaptive RAG | choisit une stratégie de recherche selon la complexité de la requête |
| évaluation du processus | process-level evaluation | métriques sur la trajectoire, pas seulement sur la réponse |
| trace | trace | séquence enregistrée des actions d'un agent |
| interfaces de récupération hiérarchiques | hierarchical retrieval interfaces | outils à plusieurs granularités (A-RAG) |
