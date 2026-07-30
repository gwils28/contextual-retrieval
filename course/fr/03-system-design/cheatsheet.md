[English](../../en/03-system-design/cheatsheet.md)

# Bloc 3 - Fiche de révision

Un encadré par notion. Détails, chiffres et sources : [cours](README.md) ·
décision : [ADR-0001](/blocks/03-system-design/adr-0001-fixed-vs-agentic.md).

---

### Deux étapes, deux scores
- La **recherche** est jugée sur les fragments (chunks) transmis au générateur (`pass_all_ctx`), jamais sur la réponse.
- La **génération** est jugée sur la réponse (`exec_accuracy`, `wrong_answer_rate`, `refusal_rate`).
- Les réunir **après** l'évaluation dans une **table de diagnostic** 2×2 : hit & faux = échec de génération,
  miss & faux = échec de recherche. Ici, pipeline fixe : 67 échecs de génération contre 5 échecs de recherche.

### Trois architectures
| | fonctionnement | appels LLM |
|---|---|---|
| **fixed** (récupérer puis lire) | top-10 → un appel au générateur | 1 |
| **agentic** | top-10 → l'agent appelle des outils (recherche, lecture) → DONE → générateur | nombreux (6.3 ici) |
| **cascade** | pipeline fixe ; escalade vers l'agent si un signal peu coûteux se déclenche | 1, ou 1 + agent |
| **oracle** (non déployable) | fragments de référence → générateur : le plafond du générateur | 1 |

### Agent
Un LLM dans une boucle, qui appelle des **outils** et décide quand s'arrêter. Il lui faut un **budget**
(appels, tokens) et une **règle d'arrêt**. Ici : 6 appels d'outil ; budget épuisé → `insufficient_context`
(jamais une réponse devinée de force). Il part du top-10 du pipeline fixe, il ne pouvait donc qu'ajouter des preuves.
**Mode d'échec d'un modèle faible : il ne sait pas quand il en sait assez** (il relit, épuise son budget).

### Cascade
La voie bon marché d'abord, la voie coûteuse seulement quand un signal se déclenche. **Une cascade ne
vaut que ce que vaut son signal** : le signal doit séparer les réponses justes des fausses. Vérifiez-le
sur les données de développement avant d'aiguiller sur lui.

### Génération par programme de raisonnement
Le LLM écrit un **programme** (DSL de FinQA : `subtract(5829, 5735), divide(#0, 5735)`) ; du code
l'exécute. Le LLM ne fait jamais de calcul. `#n` = résultat de l'étape n.

### Sortie structurée
Un **schéma JSON** contraint le décodage : une énumération d'opérations, exactement deux arguments par
étape, et un identifiant de fragment pour chaque argument. Il a transformé le chaos du texte libre en
programmes valides (oracle 0.26 → 0.50 sur quatre versions du prompt).

### Contrôle d'ancrage
Chaque nombre du programme apparaît dans le fragment qu'il cite. Peu coûteux, sans besoin de la
réponse de référence. **Pas un signal de confiance ici** : juste sur 0.31 des réponses ancrées, 0.28 des
non ancrées. Piège : un programme sans nombre (`divide(#0, #1)`) est ancré par défaut.

### Correspondance numérique (règle figée)
`|pred − gold| ≤ 0.005 · max(|gold|, 1)` ; 25 et 0.25 tous deux acceptés.
Piège : sous 1, la tolérance est un 0.005 **absolu** → lâche sur les ratios. Préférez une tolérance relative.

### Refus ≠ réponse fausse
Tous deux valent 0 en exactitude. Un refus part vers un humain ; un nombre faux finit dans un rapport.
Rapportez `wrong_answer_rate` séparément. Un faible taux de réponses fausses obtenu en refusant un tiers
des questions (l'agent) n'est pas une qualité.

### Découpage développement / évaluation
Concevez prompts, outils et seuils sur les questions de **développement** ; exécutez l'**évaluation** une
seule fois, sans rien changer ensuite. **Règle d'arrêt des itérations** : arrêtez d'itérer quand le gain
est dans le bruit (v3 → v4 : +2 points sur 100 questions).

### Petits échantillons (n = 100)
IC à 95 % ≈ ±9 points. **McNemar** exact apparié (questions discordantes seulement) + **Holm** sur
l'ensemble des tests. Fixe contre agentique : 17 contre 7 discordantes, p = 0.064 → Holm 0.38. **Non
significatif = « non montré », jamais « aucune différence ».** Strates de moins de 20 questions : effectifs seulement.

### Charge de la preuve
Quand aucun écart n'est montré, choisissez l'option la moins chère : la plus coûteuse doit **mériter**
son coût. Agent : 7.6× le coût en USD, 2.7× la latence, aucun gain montré → non adopté.

### Coût par point
Gain de la couche ÷ coût de la couche. Recherche hybride 0.6 ms/point, reclasseur (reranker) 30 ms/point,
fragments contextuels 8.7 ms/point (+ ingestion unique), agent : aucun gain. Équivalent USD = tokens ×
prix API du même modèle.

### ADR (Architecture Decision Record)
Contexte · décision · preuves · alternatives · conséquences · limites · **à réexaminer quand**.
Ne cite que des chiffres issus de cibles `make`.

---

## Glossaire (FR / EN)

| Français | English | Définition |
|---|---|---|
| récupérer puis lire | retrieve-then-read | une recherche, un appel au LLM (RAG fixe) |
| RAG agentique | agentic RAG | le LLM pilote sa propre recherche avec des outils |
| appel d'outil | tool call | le LLM demande à l'environnement d'exécuter une fonction |
| boucle d'agent | agent loop | LLM → outils → LLM… jusqu'à une condition d'arrêt |
| budget | budget | nombre maximal d'appels d'outil / de tokens par question |
| règle d'arrêt | stop rule | ce qui termine la boucle, et ce que vaut alors la sortie |
| cascade | cascade | le système bon marché d'abord, le coûteux sur signal |
| signal d'escalade | escalation signal | test peu coûteux qui envoie une question vers la voie coûteuse |
| contexte oracle | oracle context | exactement les fragments de référence : plafond du générateur |
| générateur / lecteur | generator / reader | le LLM qui rédige la réponse à partir des fragments |
| programme de raisonnement | program of thought | le LLM écrit du code, le code calcule |
| langage dédié | DSL | petit langage conçu pour un usage précis (programmes FinQA) |
| sortie structurée | structured output | sortie contrainte par un schéma JSON |
| ancrage / ancré | grounding / grounded | chaque nombre est retrouvé dans le fragment qu'il cite |
| refus / abstention | refusal | `insufficient_context` |
| réponse fausse | wrong answer | a répondu, programme valide, valeur fausse |
| table de diagnostic | diagnosis table | recherche réussie/ratée × réponse juste/fausse |
| du petit au grand | small-to-big | chercher dans de petits fragments, lire la page entière |
| charge de la preuve | burden of proof | l'option la plus coûteuse doit montrer un gain |
| ADR (dossier de décision d'architecture) | ADR | trace écrite d'une décision d'architecture |
