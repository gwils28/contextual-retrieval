[English](../../en/03-system-design/README.md)

# Bloc 3 - Conception du système : RAG fixe ou agentique, mesuré étape par étape

> **Objectif du bloc.** Le bloc 2 mesurait la recherche seule. Ce bloc ajoute le générateur et pose
> une question d'architecture : le modèle doit-il lire une seule fois les fragments (chunks) récupérés
> (**fixed**), piloter lui-même sa recherche avec des outils (**agentic**), ou n'appeler l'agent que
> lorsqu'un signal peu coûteux indique que la réponse fixe est douteuse (**cascade**) ? La recherche
> et la génération sont évaluées **séparément**, et chaque option reçoit un coût par requête. Le
> résultat est un dossier de décision, pas un classement.
>
> **Supports.** Ce cours · notebooks : [01 les systèmes](notebooks/01_systems.ipynb),
> [02 résultats](notebooks/02_results.ipynb) · [fiche de révision](cheatsheet.md) ·
> [exercices](exercises.md) · dossier de décision [ADR-0001](/blocks/03-system-design/adr-0001-fixed-vs-agentic.md) · protocole
> [`configs/b3_system_protocol.yaml`](/configs/b3_system_protocol.yaml) · résultats dans
> [`results/evaluation/`](/blocks/03-system-design/results/evaluation/) · journal de développement
> [`results/development/`](/blocks/03-system-design/results/development/README.md) · reproduire avec `make b3`.

> **Les résultats en cinq lignes** (100 questions de test, générateur `qwen2.5:7b-instruct`,
> correspondance exacte de la réponse exécutée) :
>
> 1. **Le pipeline fixe est le système le moins cher et a l'estimation d'exactitude la plus haute : 0.28**,
>    un appel au LLM, 3.2 s, 1.2 $ pour 1,000 questions. Agentique : 0.18, 6.3 appels, 8.8 s, 9.0 $. Cascade : 0.21.
> 2. **Aucune différence n'est significative après Holm** (fixe contre agentique : −10 points, Holm p = 0.38).
>    L'agent n'est pas adopté parce qu'il coûte 7.6× plus cher sans montrer de gain, et non parce qu'une
>    perte serait prouvée.
> 3. **La génération est le goulot d'étranglement.** Le pipeline fixe a tous les fragments de référence
>    dans son contexte pour 94 questions et en rate 67. Même avec exactement les fragments de référence
>    (oracle), le modèle 7B n'atteint que 0.44.
> 4. **L'agent échoue sur sa règle d'arrêt :** 29 questions épuisent les 6 appels d'outil et finissent
>    en refus ; quand il s'arrête de lui-même, il fait jeu égal avec le pipeline fixe (0.25 contre 0.24).
> 5. **Le signal principal de la cascade ne fonctionne pas :** le contrôle d'ancrage se déclenche sur la
>    moitié des réponses et ne sépare pas les bonnes des mauvaises (0.31 contre 0.28), si bien que 65 %
>    des questions partent vers l'agent, plus faible.

---

## 1. De la recherche aux réponses : ce qui change

Au bloc 2, une question était réussie si ses fragments de référence figuraient dans le top-k.
Personne ne les lisait. Désormais un **générateur** (un LLM) lit les fragments et doit produire un
nombre. Deux nouvelles choses peuvent mal tourner :

- les bons fragments sont là, mais le modèle les **lit mal** (mauvaise ligne, mauvaise année,
  mauvaise opération) ;
- le modèle **répond** alors qu'il aurait dû dire « je ne sais pas », ou l'inverse.

Un système RAG a deux étapes, et une exactitude de bout en bout les mélange. Un score de 0.28 ne dit
rien de l'*origine* des 72 échecs. La règle de ce projet s'applique donc ici aussi : **la recherche
est jugée sur les fragments transmis au générateur, jamais sur la réponse ; la génération est jugée
sur la réponse.** Les deux ne sont réunies qu'après coup, dans une table de diagnostic (section 6.3).

## 2. Trois architectures

```
fixed      question ──► retrieve top-10 ──► generator ──► program ──► execute ──► answer
                         (Block 2 best)       (1 call)

agentic    question ──► retrieve top-10 ──► agent loop ──────────────► generator ──► ...
                                            │ keyword_search  ▲         (on the evidence pool)
                                            │ semantic_search │
                                            │ chunk_read      │  ≤ 6 tool calls
                                            └ page_read ──────┘  then DONE, or budget out

cascade    question ──► fixed ──► signal fires? ── no ──► fixed answer
                                       └── yes ─► agentic answer (pays for both)
```

### 2.1 Fixe : récupérer puis lire

La conception RAG par défaut : une recherche, un appel au LLM. Le moteur de recherche est le gagnant
du bloc 2, `contextual_hybrid_rerank` (BM25 + dense fusionnés par RRF, reclassés par un encodeur croisé,
sur des fragments qui portent un contexte rédigé par un LLM), avec un découpage naïf en fragments de
200 tokens. Top 10 fragments, environ 2,500 tokens.

### 2.2 Agentique : le modèle pilote la recherche

Un **agent** est un LLM placé dans une boucle, qui peut appeler des **outils** et décide lui-même
quand s'arrêter. Le nôtre suit le schéma A-RAG : le modèle reçoit des outils de recherche et de
lecture sur le même corpus, à plusieurs granularités.

| outil | ce qu'il renvoie |
|---|---|
| `keyword_search(query)` | 5 identifiants de fragments + le début de chaque fragment (BM25) |
| `semantic_search(query)` | 5 identifiants de fragments + le début de chaque fragment (dense) |
| `chunk_read(chunk_id)` | le fragment complet, ajouté aux éléments de preuve |
| `page_read(chunk_id)` | tous les fragments de cette page, dans l'ordre, ajoutés aux éléments de preuve (*small-to-big*, du petit au grand) |

Trois choix de conception, tous figés dans le protocole avant toute exécution :

- **Il part du top-10 du pipeline fixe.** L'agent peut seulement *ajouter* des éléments de preuve,
  jamais partir de moins. Toute perte face au pipeline fixe vient donc de la boucle elle-même, pas
  d'un moins bon départ.
- **L'agent rassemble, il ne répond pas.** Quand il répond `DONE`, c'est le *même* générateur que
  pour le pipeline fixe qui répond à partir des éléments réunis. Fixe et agentique ne diffèrent alors
  que par le contexte qu'ils transmettent.
- **Budget : 6 appels d'outil, 8,000 tokens. Un budget épuisé donne `insufficient_context`**, jamais
  une réponse devinée de force. En finance, un nombre deviné est pire qu'un « je ne sais pas » honnête.

La boucle est un petit graphe écrit avec LangGraph (`ragbench.agent`) :

```
START ─► agent ──(tool calls)──► tools ──(budget left)──► agent
           └──(no tool call: DONE)──► END     └──(budget exhausted)──► END
```

### 2.3 Cascade : ne payer l'agent que si nécessaire

Un agent coûte plusieurs appels au LLM. Une **cascade** exécute d'abord le système bon marché et
n'escalade que lorsqu'un signal peu coûteux indique que la réponse est douteuse. La nôtre escalade si
**l'un** des trois signaux se déclenche sur la sortie du pipeline fixe :

1. le pipeline fixe a refusé (`insufficient_context`) ;
2. la réponse du pipeline fixe échoue au **contrôle d'ancrage** (section 3.3) ;
3. le score top-1 du reclasseur (reranker) est sous un seuil, fixé sur les questions de développement
   comme le score qui signale les 20 % de questions les moins sûres (0.8886, figé dans
   `configs/b3_cascade.yaml`).

Une question escaladée reçoit la réponse de l'agent (même un refus) et paie les deux étapes.

### 2.4 Oracle : le plafond du générateur

L'**oracle** n'est pas un système déployable. Il reçoit exactement les fragments de référence de
chaque question (environ 260 tokens), si bien que son score mesure le générateur seul, avec une
recherche parfaite. L'écart entre le pipeline fixe et l'oracle est ce qu'une meilleure recherche ou un
meilleur contexte pourrait encore apporter.

## 3. Le générateur : des programmes, pas des nombres

### 3.1 Le LLM ne fait jamais de calcul

Les LLM sont peu fiables en arithmétique, et un modèle 7B encore moins. FinQA fournit chaque réponse
avec un **programme** écrit dans un tout petit langage (DSL), par exemple :

```
subtract(5829, 5735), divide(#0, 5735)        # percentage change: (5829 − 5735) / 5735
```

`#0` est le résultat de la première étape. Le générateur écrit donc le programme et `ragbench.program`
l'exécute. La réponse est juste si la valeur exécutée correspond à celle de FinQA à 0.5 % près
(`|pred − gold| ≤ 0.005 · max(|gold|, 1)` ; 25 et 0.25 sont tous deux acceptés, car FinQA mélange
pourcentages et fractions).

**Piège : la tolérance est lâche sur les petites réponses.** À cause de `max(|gold|, 1)`, toute
réponse inférieure à 1 (la plupart des ratios et des taux de croissance) reçoit une tolérance
*absolue* de 0.005. Un taux de croissance de 0.0117 face à une référence de 0.0120 (2.7 % d'erreur
relative) est compté juste ; le notebook 01 en montre un cas réel. La règle a été figée avant les
exécutions et elle est la même pour tous les systèmes, mais les exactitudes absolues sont optimistes,
et un système dont les quasi-réussites tombent plus près de la référence pourrait être favorisé (non
mesuré). Une tolérance relative serait un meilleur choix la prochaine fois.

### 3.2 Sortie structurée : chaque nombre porte sa citation

Le générateur renvoie du JSON contraint par un **schéma JSON** (Ollama l'impose pendant le décodage) :

```json
{"status": "answer",
 "steps": [{"op": "subtract", "arg1": "5829", "arg1_chunk": 2, "arg2": "5735", "arg2_chunk": 2},
           {"op": "divide",   "arg1": "#0",   "arg1_chunk": 0, "arg2": "5735", "arg2_chunk": 2}]}
```

Chaque étape comporte une opération (une énumération du schéma) et exactement deux arguments, et
chaque argument indique de quel fragment il a été copié. Ce format est le fruit de quatre versions
du prompt sur les questions de développement (exactitude de l'oracle 0.26 → 0.38 → 0.48 → 0.50) :
le texte libre laissait le modèle 7B imbriquer les opérations et inventer des identifiants de
fragments ; intégrer la citation à chaque argument a corrigé les deux problèmes.

### 3.3 Le contrôle d'ancrage

Une réponse est **ancrée** si chaque nombre de son programme apparaît, après normalisation
(« $ 5,829 » → 5829), dans le fragment qu'il cite. C'est un contrôle peu coûteux et déterministe, qui
n'a pas besoin de la réponse de référence : il ressemble donc à un signal de confiance naturel pour la
cascade. La section 7.4 montre pourquoi il n'en est pas un.

**Piège.** Un programme sans aucun nombre (`divide(#0, #1)`, qui renvoie à des étapes inexistantes)
est ancré par défaut : il n'y a rien à vérifier. Ancré ne veut pas dire valide.

## 4. Protocole : des décisions figées avant la première réponse

Tout le contenu de `configs/b3_system_protocol.yaml` a été figé le 2026-07-23, avant toute génération :

- **Deux ensembles disjoints de 100 questions de test**, stratifiés par type de référence (tableau /
  texte / tableau+texte). L'ensemble de **développement** sert à concevoir les prompts, les outils et
  le seuil. L'ensemble d'**évaluation** est exécuté **une seule fois**, à la fin, sans rien changer
  après l'avoir vu.
- Systèmes, budgets, règle d'arrêt, signaux d'escalade, métriques, statistiques, strates.
- Un amendement (A1), la table des prix d'API, rempli avant l'exécution d'évaluation.

Pourquoi 100 questions et pas 1,147 ? Chaque question coûte jusqu'à 8 appels au LLM pour l'agent. Le
propriétaire du projet a accepté des intervalles plus larges (environ ±9 points sur un taux proche de
0.5) pour garder des exécutions courtes. Conséquence : seules les grandes différences peuvent être
montrées, et un écart non significatif est rapporté comme **« non montré »**, jamais comme « aucune
différence ».

### 4.1 Ce que l'ensemble de développement a appris (et pourquoi on s'est arrêté)

Le développement est la phase où l'on a le droit de regarder et de modifier. Le journal se trouve dans
[`results/development/README.md`](/blocks/03-system-design/results/development/README.md). Deux leçons :

- **Une règle d'arrêt des itérations vous protège de vous-même.** Le prompt v4 a modifié l'exactitude
  de 2 points par rapport à v3, dans le bruit de 100 questions. Continuer à itérer aurait ajusté le
  prompt à ces 100 questions.
- **La faiblesse de l'agent était visible dès le développement** (29 budgets épuisés, 0.25 contre 0.31
  pour le pipeline fixe). Modifier alors la règle d'arrêt figée aurait ajusté le protocole au résultat.
  Elle a été conservée, et l'évaluation a confirmé le phénomène sur de nouvelles questions.

## 5. Métriques

**Étape de recherche** (uniquement les fragments vus par le générateur) :

| métrique | signification |
|---|---|
| `pass_all_ctx` | tous les fragments de référence sont dans le contexte transmis au générateur |
| `pass_any_ctx` | au moins un y est |
| `context_tokens` | taille de ce contexte |

**Étape de génération** (uniquement la sortie) :

| métrique | signification |
|---|---|
| `exec_accuracy` | le programme exécuté correspond à la réponse de référence |
| `program_valid` | le programme s'analyse et s'exécute |
| `grounded` | chaque nombre apparaît dans le fragment qu'il cite |
| `refusal_rate` | `insufficient_context` |
| `wrong_answer_rate` | a répondu avec un programme valide, et c'est faux : **l'erreur coûteuse en finance** |

Un refus et une réponse fausse valent tous deux 0 en exactitude, mais ce n'est pas le même échec : un
refus renvoie la question à un humain, un nombre faux finit dans un rapport.

**Coût :** appels au LLM, tokens de prompt et de complétion (comptés par Ollama), appels d'outil,
latence de bout en bout p50/p95 avec une taille de lot de 1, et un **équivalent en USD** : tokens × le
prix du même modèle sur une API (Together AI, Qwen2.5 7B Instruct Turbo, 0.30 $ par million de tokens
en entrée comme en sortie). Il permet de comparer une exécution locale à un déploiement.

## 6. Statistiques sur 100 questions

Les outils sont ceux du bloc 2 (intervalles bootstrap, McNemar exact, Holm) ; ce qui change, c'est la
taille de l'échantillon.

### 6.1 Les intervalles sont larges

Avec n = 100 et un taux proche de 0.3, l'intervalle bootstrap à 95 % couvre environ ±9 points. Le 0.28
du pipeline fixe donne [0.19, 0.37] ; le 0.18 de l'agent donne [0.11, 0.26]. Les intervalles se
chevauchent, mais cela seul ne tranche rien : les tests appariés sont plus sensibles.

### 6.2 Tests appariés et Holm

Tous les systèmes répondent aux **mêmes** questions ; on les compare donc avec le test exact de
McNemar, qui ne compte que les questions **discordantes**. Fixe contre agentique : le pipeline fixe est
seul à avoir juste sur 17 questions, l'agent seul sur 7. Sous l'hypothèse « aucune différence », 17
contre 7 sur 24 donne p = 0.064.

Six tests sont menés (trois paires × exactitude et réponses fausses). La **correction de Holm** tient
compte du fait d'en mener six : la plus petite p-valeur est multipliée par 6, la suivante par 5, et
ainsi de suite. 0.064 devient 0.38. Rien n'est significatif.

**Comment lire un résultat non significatif.** Il ne veut pas dire que les systèmes sont égaux. Il
veut dire que 100 questions ne permettent pas de trancher : un véritable écart de 10 points demande
plus de données pour être montré. La décision repose alors sur autre chose, ici le coût (section 8).

### 6.3 La table de diagnostic : réunir les étapes après l'évaluation

Chaque question tombe dans une case :

| | réponse juste | réponse fausse |
|---|---|---|
| **tous les fragments de référence dans le contexte** | succès | **échec de génération** |
| **un fragment de référence manquant** | chance (ou autre preuve valable) | **échec de recherche** |

Pour le pipeline fixe : 27 / **67** / 1 / 5. Soixante-sept échecs de génération contre cinq échecs de
recherche : améliorer encore la recherche ne peut pas corriger ce système.

### 6.4 Strates

Les résultats sont aussi découpés par nombre de fragments de référence (1 contre 2+), par type de
référence, et selon que la recherche fixe a tout trouvé ou non (hit contre miss, connu grâce au
bloc 2). Une strate de moins de 20 questions ne reçoit que des effectifs, sans intervalle. La strate
miss compte 6 questions : trop peu pour dire si l'agent aide là où la recherche a échoué, ce qui est
précisément la question à laquelle un agent est censé répondre.

## 7. Résultats

### 7.1 La table principale

| système | toute la référence dans le contexte | exactitude d'exécution [IC 95 %] | réponse fausse | refus | appels LLM | latence p50 | USD / 1000 q |
|---|---|---|---|---|---|---|---|
| oracle | 1.00 | 0.44 [0.34, 0.54] | 0.34 | 0.12 | 1.0 | 1.1 s | 0.35 |
| **fixed** | 0.94 | **0.28** [0.19, 0.37] | 0.40 | 0.05 | 1.0 | 3.2 s | 1.18 |
| agentic | 0.98 | 0.18 [0.11, 0.26] | 0.31 | 0.33 | 6.3 | 8.8 s | 8.95 |
| cascade | 0.98 | 0.21 [0.13, 0.29] | 0.32 | 0.21 | 5.1 | 9.7 s | 7.02 |

Source : `results/evaluation/summary.csv` (`make b3-report`).

### 7.2 Plus de preuves, de moins bonnes réponses

L'agent fait passer `pass_all_ctx` de 0.94 à 0.98 : il trouve bien des fragments manquants. Pourtant
l'exactitude baisse. La recherche n'était pas le problème (section 6.3), donc davantage de preuves ne
pouvait pas aider, et la boucle ajoute une nouvelle façon d'échouer. Notez aussi que le taux de
réponses fausses plus bas de l'agent (0.31 contre 0.40) n'est pas une qualité : il vient du refus
d'un tiers des questions.

### 7.3 Pourquoi l'agent perd : la règle d'arrêt

Découpage selon la façon dont la boucle s'est terminée (`results/evaluation/exploratory.csv`) :

| arrêt de l'agent | questions | exactitude de l'agent | exactitude du pipeline fixe, mêmes questions |
|---|---|---|---|
| a répondu DONE | 71 | 0.25 | 0.24 |
| budget d'outils épuisé | 29 | 0.00 | 0.38 |

Quand il s'arrête de lui-même, l'agent fait jeu égal avec le pipeline fixe. Sinon, il obtient 0 par
construction, sur des questions que le pipeline fixe réussit souvent. Les traces de développement
montrent pourquoi : le modèle 7B continue d'appeler `chunk_read` sur des fragments qu'il a déjà, au
lieu de répondre `DONE`. Un modèle faible ne sait pas quand il en sait assez.

*Ce découpage est exploratoire : il a été défini après avoir vu les résultats. Il explique le
résultat ; il ne classe jamais les systèmes.*

### 7.4 Pourquoi la cascade ne le sauve pas : un signal qui ne sépare pas

Une cascade ne vaut que ce que vaut son signal. Le signal devrait se déclencher sur les réponses
fausses et rester silencieux sur les justes. Sur les 95 questions auxquelles le pipeline fixe a répondu :

| réponse du pipeline fixe | questions | exactitude du pipeline fixe |
|---|---|---|
| ancrée | 45 | 0.31 |
| non ancrée | 50 | 0.28 |

Le contrôle se déclenche sur la moitié des réponses, et les réponses justes et fausses y échouent
presque autant (en développement, les échecs étaient surtout de mauvaises *citations*, pas des nombres
inventés). La cascade escalade donc 65 questions, sur lesquelles l'agent obtient 0.15 là où le
pipeline fixe obtenait 0.26. Elle remplace des réponses par de moins bonnes et paie les deux.

**Leçon :** avant d'utiliser un signal pour aiguiller le trafic, vérifiez sur les données de
développement qu'il sépare réellement le juste du faux. Ici cette vérification a été faite, le signal
y a échoué, et la règle figée a tout de même été conservée : rapporter une mauvaise conception
préenregistrée vaut mieux qu'une bonne conception a posteriori.

### 7.5 Strates

Points saillants descriptifs (`results/evaluation/strata.csv`) :

- **2+ fragments de référence** (20 questions) : agentique 0.25 contre fixe 0.20, la seule strate où
  l'agent est devant, et celle où sa recherche devrait compter. Intervalles [0.10, 0.45] et
  [0.05, 0.40] : rien n'est montré.
- **Échec de la recherche fixe** (6 questions) : trop peu pour conclure.

## 8. Économie des couches : coût par point gagné

Chaque couche est comparée au système sans elle (`results/evaluation/layer_economics.csv`) :

| couche | gain | latence p50 ajoutée | latence par point | coût unique |
|---|---|---|---|---|
| hybride (dense → hybride) | +5.2 pts `pass_all@10` | +3 ms | 0.6 ms | index BM25 (CPU) |
| reclasseur | +11.3 pts | +345 ms | 30 ms | aucun |
| fragments contextuels | +10.5 pts | +91 ms | 8.7 ms | 1,702 appels LLM |
| boucle agentique | −10 pts d'exactitude | +5.6 s, +25,900 tokens | - | aucun |

Les gains de recherche viennent du bloc 2 (1,147 questions) ; celui de l'agent, de ce bloc. Les
couches de recherche achètent des points contre des millisecondes. L'agent coûte des secondes et des
milliers de tokens par question, et n'achète rien de mesurable ici. **Les fragments contextuels sont
les moins chers par point au moment de la requête** : leur coût est payé une fois, à l'ingestion.

## 9. La décision

Voir [ADR-0001](/blocks/03-system-design/adr-0001-fixed-vs-agentic.md). En bref : **le pipeline fixe
est l'option par défaut ; l'agent et la cascade ne sont pas adoptés avec ce générateur ; le prochain
effort porte sur le lecteur.** Un ADR (*Architecture Decision Record*, dossier de décision
d'architecture) consigne le contexte, la décision, les preuves, les alternatives et, ce qui sert le
plus par la suite, **quand la réexaminer** : un générateur plus fort, des questions couvrant plusieurs
documents, ou un signal de confiance dont l'efficacité est démontrée.

## 10. Écarts par rapport au plan et limites

- **Pas d'exécution de référence avec Claude** (décision du propriétaire) : chaque nombre provient d'un
  seul modèle ouvert 7B. La conclusion porte sur ce générateur, pas sur le RAG agentique en général.
  Un modèle plus fort pourrait s'arrêter de lui-même et tirer parti des preuves supplémentaires.
- **100 questions :** intervalles larges, petites strates.
- **FinQA favorise le pipeline fixe :** les questions demandent un ou deux faits d'une page que la
  recherche fixe trouve déjà dans 94 % des cas. Les agents sont faits pour une recherche ouverte, en
  plusieurs sauts, que ce benchmark demande rarement.
- **Le développement et l'évaluation partagent certaines pages**, si bien que les prompts peuvent être
  légèrement ajustés à ces pages.
- **Latence :** mesurée sur un GPU de portable (RTX 5070, 8 GB) avec une taille de lot de 1 ; le coût de
  la contextualisation n'a été compté qu'en appels au LLM (ses tokens n'ont pas été enregistrés au
  bloc 2).
- **Correspondance numérique lâche pour les réponses inférieures à 1** (section 3.1) : les exactitudes
  absolues sont optimistes ; la règle est commune à tous les systèmes, mais son effet sur chacun n'a pas
  été mesuré.
- **Les tables exploratoires** (`exploratory.csv`) ont été ajoutées après avoir vu les résultats ; elles
  expliquent, elles ne classent pas.

## 11. Ce qu'il faut dire à un client

- **Commencez par récupérer puis lire.** Mesurez-le étape par étape avant d'ajouter un agent.
- **Trouvez d'abord le goulot d'étranglement.** Si le modèle échoue sur un contexte complet, une
  meilleure recherche n'aidera pas ; travaillez sur le lecteur (modèle, taille et ordre du contexte,
  format de sortie).
- **Un agent doit mériter son coût.** Plusieurs appels au LLM par question, des secondes de latence, et
  un nouveau mode d'échec (ne pas savoir quand s'arrêter). Exigez un gain mesuré sur vos propres
  questions.
- **Testez les signaux d'escalade avant d'aiguiller sur eux.** Un signal qui ne sépare pas les réponses
  justes des fausses envoie le trafic vers la voie la plus chère pour rien.
- **Suivez les réponses fausses séparément des refus.** En finance, elles ne coûtent pas la même chose.
