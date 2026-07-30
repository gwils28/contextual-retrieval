[English](../../en/04-reading/README.md)

# Bloc 4 - Lecture : la revue sur le RAG agentique comme carte, confrontée à notre propre terrain

> **Objectif du bloc.** Lire la revue (état de l'art) de référence sur le RAG agentique et en faire
> une **carte mentale** : un vocabulaire pour *nommer* une architecture au lieu de dire « on va
> ajouter des agents ». Puis faire ce qu'une revue ne peut pas faire à notre place : confronter ses
> leçons aux mesures des Blocs 2 et 3.
>
> **Source.** A. Singh, A. Ehtesham, S. Kumar, T. Talaei Khoei, A. V. Vasilakos, *Agentic
> Retrieval-Augmented Generation: A Survey on Agentic RAG*, arXiv:2501.09136, **v4, 1er avril
> 2026** ([abs](https://arxiv.org/abs/2501.09136)). Les numéros de section ci-dessous renvoient à la v4.
>
> **Supports.** Ce cours · notebook : [01 taxonomie et processus](notebooks/01_taxonomy_and_process.ipynb) ·
> [fiche de révision](cheatsheet.md) · [exercices](exercises.md) · protocole des métriques de processus
> [`configs/b4_process_metrics.yaml`](/configs/b4_process_metrics.yaml) · résultats dans
> [`results/`](/blocks/04-reading/results/) · reproduire avec `make b4`.

> **Le bloc en cinq lignes**
>
> 1. La revue fournit une **carte** : cinq paradigmes de RAG, quatre patrons agentiques, cinq
>    patrons de workflow, et une taxonomie d'architectures évaluées selon onze dimensions (Table 3).
> 2. Sur cette carte, notre agent du Bloc 3 est une architecture **mono-agent, centralisée, à
>    utilisation d'outils**, avec une autonomie bornée ; la cascade est un workflow de **routage** ;
>    le pipeline fixe relève du **RAG modulaire**.
> 3. Sa leçon « agentic RAG is not always the right default » (le RAG agentique n'est pas toujours
>    le bon choix par défaut, 10.1) est **confirmée** par le Bloc 3 ; « retrieval remains the
>    primary bottleneck » (la recherche reste le principal goulot d'étranglement, 10.3) ne l'est
>    **pas** : une fois la recherche corrigée au Bloc 2, le goulot était la génération.
> 4. Son appel à une **évaluation du processus** (10.5) porte ses fruits immédiatement : 97 % des
>    appels `chunk_read` de l'agent relisent un fragment (chunk) qu'il avait déjà reçu en entier.
> 5. La revue est **qualitative** : ses notes sont des jugements, pas des mesures, et ses exemples
>    de réponses contiennent des chiffres illustratifs. Servez-vous-en pour nommer les choses, pas
>    pour choisir entre elles.

---

## 1. Pourquoi lire une revue après avoir mené les expériences

Une revue répond à « qu'est-ce qui existe et comment ça s'appelle ? ». Les expériences répondent à
« qu'est-ce qui marche *ici* ? ». Lire la revue d'abord nous aurait donné du vocabulaire ; la lire
maintenant permet aussi de **la mettre à l'épreuve**. Chaque leçon ci-dessous est marquée
*confirmée*, *contredite* ou *non testée* par nos propres chiffres.

Comment lire une revue efficacement :

- Commencez par la **taxonomie et le tableau comparatif** (ici la Table 3, section 9) : c'est la carte.
- Lisez les **leçons tirées** (section 10) : c'est l'opinion des auteurs, condensée.
- Survolez les frameworks et les applications : ils vieillissent vite.
- Pour chaque affirmation, demandez-vous : *mesurée, citée ou simplement affirmée ?*

## 2. Cinq paradigmes de RAG (section 2.3)

| paradigme | ce qu'il ajoute | exemple dans ce projet |
|---|---|---|
| **RAG naïf** (Naïve RAG) | rechercher, puis lire | - |
| **RAG avancé** (Advanced RAG) | recherche dense, reclassement neuronal, recherche multi-sauts | dense + reclasseur à encodeur croisé (Bloc 2) |
| **RAG modulaire** (Modular RAG) | hybride creux + dense, outils et API, composants interchangeables | **notre pipeline fixe** : BM25 + dense + RRF + reclasseur + fragments contextuels |
| **RAG sur graphe** (Graph RAG) | un graphe d'entités et de relations, pour le raisonnement relationnel multi-sauts | non utilisé |
| **RAG agentique** (Agentic RAG) | des agents autonomes qui décident comment rechercher, itérer et affiner | **notre agent du Bloc 3** |

**Piège : « naïf » ne veut pas dire la même chose partout.** La revue définit le RAG naïf comme
une recherche par *mots-clés* (TF-IDF, BM25) sur des données statiques. La plupart des praticiens,
et le Bloc 1, appellent « naïf » le pipeline *fragment → embedding → top-k → génération*. Dans les
termes de la revue, c'est déjà du RAG avancé. Vérifiez toujours quelle définition une source utilise.

Les paradigmes sont présentés comme une évolution, mais ce sont des **couches, pas des
remplacements**. Notre agent se place *au-dessus* d'un pipeline modulaire : il part de son top-10
et appelle la recherche BM25 et la recherche dense comme des outils.

## 3. Ce qu'est un agent (section 3)

L'agent de la revue a quatre composants :

| composant | rôle | dans notre agent du Bloc 3 |
|---|---|---|
| **LLM** avec un rôle et une tâche | moteur de raisonnement | `qwen2.5:7b-instruct`, prompt « rassemble des preuves, réponds DONE » |
| **Mémoire** (court / long terme) | contexte d'une étape à l'autre / d'une session à l'autre | court terme seulement : l'historique des messages d'une question |
| **Planification** (réflexion, autocritique) | décompose la tâche | aucune explicite : le modèle décide un appel à la fois |
| **Outils** | agir au-delà du texte | 4 outils de recherche (deux recherches, deux lectures) |

## 4. Quatre patrons agentiques (sections 3.1-3.4)

| patron | idée | prévisibilité (selon la revue) |
|---|---|---|
| **Réflexion** (autocritique) | l'agent critique sa propre sortie et la révise (Self-Refine, Reflexion, CRITIC) | mature |
| **Planification** | l'agent décompose une tâche en sous-tâches qu'il choisit | moins prévisible |
| **Utilisation d'outils** | l'agent appelle des fonctions : recherche, API, code | mature |
| **Multi-agents** | des agents spécialisés, chacun avec sa mémoire, collaborent | moins prévisible |

Notre agent n'utilise que l'**utilisation d'outils**. Notre vérification d'ancrage (Bloc 3) est un
critique *déterministe* : elle évalue la réponse, mais rien ne reboucle sur son verdict, donc ce
n'est pas de la réflexion.

## 5. Cinq patrons de workflow (section 4)

La revue les emprunte à *Building effective agents* d'Anthropic (sa référence [13]) :

| patron | forme | quand |
|---|---|---|
| **Chaînage de prompts** (Prompt chaining) | étape 1 → étape 2 → … | la tâche se découpe en sous-tâches fixes |
| **Routage** (Routing) | classer, puis envoyer vers un chemin spécialisé | des entrées de natures différentes demandent des traitements différents |
| **Parallélisation** (Parallelization) | exécuter en parallèle : *sectionnement* (sous-tâches) ou *vote* (même tâche, plusieurs sorties) | vitesse, ou confiance par accord |
| **Orchestrateur-exécutants** (Orchestrator-workers) | un modèle central découpe la tâche à l'exécution et délègue | les sous-tâches ne sont pas connues à l'avance |
| **Évaluateur-optimiseur** (Evaluator-optimizer) | générer, évaluer, réviser, en boucle | des critères d'évaluation clairs existent |

**Une distinction à retenir** (faite dans le texte d'Anthropic, brouillée dans la revue) : un
*workflow* suit des chemins de code écrits à l'avance ; un *agent* décide de son propre chemin à
l'exécution. Notre cascade est un **workflow** (routage, la règle est du code) ; notre boucle du
Bloc 3 est un **agent** (le modèle choisit les outils et le moment de s'arrêter). Les workflows
sont plus prévisibles et moins coûteux à évaluer : commencez par là.

## 6. La taxonomie des architectures de RAG agentique (section 5)

| architecture | fonctionnement | exemple de la revue |
|---|---|---|
| **Mono-agent (routeur)** | un agent choisit parmi des sources (SQL, recherche vectorielle, web…) et synthétise | support client |
| **Multi-agents** | un coordinateur répartit le travail entre des agents de recherche spécialisés, souvent en parallèle | assistant de recherche multi-domaines |
| **Hiérarchique** | des agents en niveaux : ceux du haut priorisent et délèguent, ceux du bas recherchent | analyse financière |
| **Correctif (CRAG)** | noter les documents trouvés ; s'ils sont faibles, réécrire la requête ou chercher ailleurs | assistant de recherche universitaire |
| **Adaptatif (Adaptive-RAG)** | un petit classifieur prédit la complexité de la requête : pas de recherche, une étape, ou plusieurs | support client |
| **À base de graphe** (Agent-G, GeAR) | des agents combinent recherche sur graphe et recherche textuelle, avec un critique | santé, QA multi-sauts |
| **Workflows documentaires agentiques** (ADW) | pipelines avec état, centrés sur les documents, avec des règles métier | traitement de factures |

### 6.1 Les onze dimensions (Table 3, section 9.1)

La revue évalue quatre familles d'architectures selon onze dimensions. Reproduit d'après la Table 3 :

| dimension | mono-agent | multi-agents | hiérarchique / correctif | graphe / centré document |
|---|---|---|---|---|
| cardinalité d'agents | un seul | plusieurs | plusieurs (en niveaux) | plusieurs |
| structure de contrôle | centralisée | plate | hiérarchique / fondée sur un évaluateur | adaptative / structurée |
| représentation des connaissances | non structurée | non structurée ou hybride | non structurée ou hybride | en graphe ou centrée document |
| dépendance aux connaissances | faible | modérée | modérée | forte, sensible à la qualité du graphe |
| mode de raisonnement | implicite, piloté par le LLM | réparti entre les agents | stratégique, contrôle de supervision | relationnel ou symbolique + LLM |
| profondeur de raisonnement | faible à modérée | modérée à forte | forte | forte, multi-sauts |
| adaptativité de la recherche | limitée | forte | forte | forte |
| passage à l'échelle | modéré | fort | modéré | modéré |
| latence | faible | modérée | forte | modérée à forte |
| complexité d'ingénierie | faible | modérée | forte | forte |
| scénarios les plus adaptés | QA simple et routage | synthèse multi-domaines | tâches à fort enjeu, où la fiabilité est critique | domaines riches en connaissances et en relations |

Deux remarques :

- **Ce sont des jugements, pas des mesures.** Aucune expérience de la revue ne produit un
  « modéré » ou un « fort ». Considérez le tableau comme une liste de questions à se poser, pas
  comme des résultats.
- **Le résumé annonce quatre dimensions** (cardinalité, structure de contrôle, *autonomie*,
  représentation des connaissances), mais la Table 3 n'a pas de ligne autonomie ; « adaptativité
  de la recherche » est ce qui s'en rapproche le plus. Dans un document de conception, il vaut la
  peine d'expliciter l'autonomie : *qui décide de l'étape suivante, et qu'est-ce qui la borne ?*

## 7. Nos systèmes sur la carte

| | fixe (Bloc 3) | agentique (Bloc 3) | cascade (Bloc 3) |
|---|---|---|---|
| paradigme | RAG modulaire | RAG agentique | workflow au-dessus des deux |
| workflow / agent | workflow (chaîne fixe) | agent | workflow (routage) |
| cardinalité | - (pas d'agent) | un seul | un seul, appelé sous condition |
| structure de contrôle | - | centralisée | centralisée, à base de règles |
| autonomie | aucune | bornée : 6 appels d'outils, 8,000 tokens, arrêt = DONE | aucune dans le routeur ; bornée dans l'agent |
| représentation des connaissances | fragments non structurés | fragments non structurés, plusieurs granularités | non structurée |
| patrons | - | utilisation d'outils | routage + utilisation d'outils |
| case la plus proche dans la revue | - | mono-agent (routeur) | RAG adaptatif (mais voir ci-dessous) |

Là où la carte ne colle pas :

- **Notre agent route entre des granularités, pas entre des sources.** Le routeur mono-agent de la
  revue choisit entre SQL, recherche vectorielle et web. Le nôtre cherche dans *un seul* corpus par
  mot-clé ou par sens, puis lit un fragment ou une page entière : ce sont les *interfaces de
  récupération hiérarchiques* d'A-RAG (Bloc 1). La taxonomie n'a pas de case pour cela.
- **Notre cascade n'est pas Adaptive-RAG.** Adaptive-RAG route *avant* la recherche, selon la
  complexité prédite de la requête. Notre cascade route *après* la réponse fixe, selon des signaux
  de confiance. Même patron (routage), signal différent, et le Bloc 3 a montré que tout se joue
  sur le signal.

## 8. Les leçons de la revue, confrontées à nos chiffres (section 10)

| leçon | verdict ici | éléments de preuve |
|---|---|---|
| **10.1** Le RAG agentique n'est pas toujours le bon choix par défaut | **confirmée** | exactitude : fixe 0.28 contre agentique 0.18 (écart non significatif), pour 7.6× le coût et 2.7× la latence (ADR-0001) |
| **10.2** L'architecture façonne le comportement | confirmée | même générateur et même top-10 : la boucle a fait passer les refus de 0.05 à 0.33 |
| **10.3** La qualité de la recherche reste le principal goulot d'étranglement | **contredite ici** | après le Bloc 2, le système fixe avait tous les fragments de référence pour 94 questions sur 100 et en a quand même raté 67 ; même avec uniquement les fragments de référence, le lecteur atteint 0.44 |
| **10.4** L'autonomie exige des contraintes explicites | **confirmée, mais insuffisante** | le budget a borné le coût, mais 29 questions se sont terminées en l'épuisant : borner la boucle n'apprend pas au modèle quand s'arrêter |
| **10.5** Évaluer le processus, pas seulement le résultat | **confirmée** | voir section 9 : les traces expliquent la défaite que les métriques de résultat se contentaient de montrer |
| **10.6** Les connaissances du domaine amplifient les bénéfices de l'agentique | non testée | FinQA est financier, mais notre agent n'avait ni règles métier ni connaissances structurées |
| **10.7** Un déploiement responsable exige la traçabilité | appliquée | chaque étape de l'agent est enregistrée (`trace`) et chaque chiffre cite son fragment |

**À propos de 10.3.** La leçon est juste *dans l'ordre* : la recherche d'abord. C'est exactement
ce que nous avons fait au Bloc 2, et cela a si bien marché que le goulot s'est déplacé. La leçon
générale est : **mesurez où se trouvent les échecs avant de choisir quoi ajouter.** Un agent
améliore la collecte de preuves ; il ne peut pas corriger un lecteur qui lit mal des preuves
complètes.

## 9. L'évaluation du processus, en pratique (leçon 10.5)

La revue réclame des « process-level metrics capturing reasoning efficiency [and] tool usage
patterns » (des métriques de processus qui capturent l'efficacité du raisonnement et les schémas
d'utilisation des outils). Nous avions les traces ; `make b4` les mesure (protocole figé avant le
calcul, exploratoire car les traces avaient déjà été lues). Sur les 100 questions d'évaluation
(`results/process_metrics.csv`) :

| | toutes | arrêt = DONE | arrêt = budget épuisé |
|---|---|---|---|
| questions | 100 | 71 | 29 |
| appels d'outils par question | 4.9 | 4.5 | 6.0 |
| recherches (mot-clé + sémantique) | 193 | 124 | 69 |
| … avec au moins un nouveau candidat | 77 % | 77 % | 78 % |
| lectures (fragment + page) | 296 | 191 | 105 |
| … n'ajoutant rien aux preuves | **81 %** | 77 % | 87 % |
| `chunk_read` d'un fragment déjà fourni en entier | **97 %** | 97 % | 97 % |
| fragments ajoutés par question | 1.1 | 1.2 | 0.7 |

Ce que le processus montre et que le résultat cachait :

- **La recherche fonctionne, la lecture ne suit pas.** La plupart des recherches font apparaître de
  nouveaux candidats, mais l'agent lit ensuite des fragments de son top-10 initial, dont le texte
  complet figurait déjà dans son tout premier prompt. Il vérifie ce qu'il a déjà au lieu d'aller
  chercher ce qu'il a trouvé.
- **Le budget est dépensé en relectures.** Sur les 29 questions qui l'épuisent, 87 % des lectures
  n'ajoutent rien. La règle d'arrêt les transforme alors en refus.
- **Cela indique une correction que les métriques de résultat ne pouvaient pas suggérer :** une
  couche d'outils qui refuse (ou signale) la lecture de fragments déjà présents dans le contexte,
  ou un prompt qui liste ce qui est déjà en main. C'est une hypothèse de conception pour un
  nouveau cycle de développement, pas un résultat.

## 10. Une lecture critique : ce que la revue est, et ce qu'elle n'est pas

**Ce qu'elle est :** une carte bien organisée d'un domaine fragmenté, avec un vocabulaire utile,
un ensemble de leçons sensé (10.1, 10.4 et 10.5 résistent à nos données), et des pointeurs vers
les systèmes d'origine (CRAG, Adaptive-RAG, Agent-G, GeAR).

**Ce qu'elle n'est pas :**

- **Pas une comparaison empirique.** Aucune architecture n'est exécutée face à une autre. Les
  notes de la Table 3, et des affirmations comme « high accuracy » (haute exactitude) pour le RAG
  agentique (Table 1), sont affirmées, pas mesurées.
- **Certaines affirmations contredisent son propre tableau et nos données.** La section 2.5 dit
  que le RAG agentique « reduce[s] latency through optimized workflows » (réduit la latence grâce
  à des workflows optimisés) ; la Table 3 note sa latence de faible à forte selon l'architecture ;
  le Bloc 3 a mesuré 2.7× la latence du système fixe.
- **Les exemples de réponses sont des illustrations.** Les « integrated responses » (réponses
  intégrées) des cas d'usage contiennent des chiffres (« a 20 % reduction in greenhouse gas
  emissions », « 15 % growth over the past quarter ») qui ne sont les résultats d'aucun système.
  Ne les citez jamais.
- **La finance est peu traitée.** Le cas d'usage financier porte sur des sinistres d'assurance
  automobile (une démo LlamaCloud), et la liste des benchmarks ne contient aucun jeu de données de
  raisonnement numérique sur tableaux (FinQA, TAT-QA). Beaucoup de références sont des billets de
  blog et des tutoriels.

Rien de tout cela n'en fait une mauvaise revue : les revues d'un domaine jeune sont des cartes,
pas des verdicts. Cela en fait le mauvais outil pour choisir une architecture : c'était le rôle du
protocole du Bloc 3.

## 11. Défis ouverts (section 12), et où ce projet les rencontre

| défi | le propos de la revue | dans ce projet |
|---|---|---|
| coordination et comportement émergent | les systèmes multi-agents sont difficiles à prévoir | un seul agent |
| évaluation au-delà de la qualité de la sortie | il manque des benchmarks qui tiennent compte du processus | section 9 : un premier petit pas |
| gestion de la mémoire | une mémoire persistante peut dériver | non utilisée |
| coût et efficacité | la recherche itérative coûte en latence et en tokens | mesuré au Bloc 3 : 6.3 appels au LLM par question |
| sécurité, confiance, gouvernance | tracer les responsabilités, supervision humaine | traces, citations, refus plutôt que deviner ; L2 ajoute AMF/RGPD |
| généralisation | les systèmes sont réglés pour un seul domaine | un benchmark, un modèle : nos conclusions sont locales |

## 12. Écarts par rapport au plan

- La charte prévoyait une « synthèse pédagogique, pas un audit ligne à ligne ». La synthèse est
  complétée par une **confrontation à nos propres chiffres** et une petite **mesure du processus**
  (`make b4`), car un bloc de lecture qui ignorerait les preuves du projet enseignerait moins.
- Les métriques de processus sont **exploratoires** : définies après la lecture des traces du Bloc 3.

## 13. Ce qu'il faut dire à un client

- **Nommez l'architecture.** « Un agent unique utilisant des outils, avec un budget de 6 appels,
  sur un index hybride » est une conception ; « on va ajouter des agents » n'en est pas une.
- **Le workflow avant l'agent.** Le routage, le chaînage et les boucles d'évaluation écrits sous
  forme de code sont moins coûteux, plus prévisibles et plus faciles à tester qu'une boucle autonome.
- **Mesurez avant de monter dans la taxonomie.** Chaque échelon supplémentaire (multi-agents,
  hiérarchique) ajoute de la latence et de la complexité d'ingénierie ; exigez des preuves que le
  niveau actuel est bien le goulot d'étranglement.
- **Journalisez le processus.** Les appels d'outils, ce que chacun a apporté, pourquoi la boucle
  s'est arrêtée. Sans cela, vous verrez que l'agent perd, jamais pourquoi.
