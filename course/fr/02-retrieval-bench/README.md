[English](../../en/02-retrieval-bench/README.md)

# Bloc 2 - Mesurer la recherche : dense vs hybride vs reclassement vs contextuel, sur FinQA

> **Objectif du bloc.** Chiffrer chaque couche de recherche du bloc 1, sur des rapports financiers,
> avec un protocole figé avant le premier résultat et des intervalles de confiance sur chaque nombre.
> **Recherche uniquement** : aucune réponse n'est générée, aucune réponse n'est jugée.
>
> **Supports.** Ce cours · notebooks : [01 données et jeu de référence](notebooks/01_data_and_golden_set.ipynb),
> [02 résultats](notebooks/02_results.ipynb), [03 analyse des erreurs](notebooks/03_error_analysis.ipynb) ·
> [fiche de révision](cheatsheet.md) · [exercices](exercises.md) · protocole
> [`configs/b2_retrieval_protocol.yaml`](/configs/b2_retrieval_protocol.yaml) · résultats dans
> [`results/`](/blocks/02-retrieval-bench/results/) · reproduire avec `make b2`.

> **Les résultats en cinq lignes** (1,147 questions, `pass_all@10`, nom de l'entreprise dans la requête) :
>
> 1. **Chaque couche rapporte, et les gains s'additionnent.** Avec le découpage naïf : dense 0.674 → hybride
>    0.726 → + reclasseur (reranker) 0.840 → + fragments (chunks) contextualisés **0.944**. Toutes les étapes sont significatives après Holm.
> 2. **Les fragments contextualisés valent autant que le reclasseur** (+10.5 points en plus de lui) et ne coûtent
>    rien au moment de la requête. Ils éliminent presque les succès sur la mauvaise entreprise (39 → 2).
> 3. **Le découpage conscient des tableaux perd** (0.811 contre 0.944 avec toutes les couches), même à
>    budget de tokens égal. Un fragment par ligne disperse les preuves d'une question sur davantage de fragments, et `pass_all`
>    a besoin de tous.
> 4. **Le reclasseur est la couche coûteuse** : ~350–450 ms par requête contre ~10 ms pour l'hybride.
> 5. **La recherche dense seule est l'option la plus faible sur des rapports financiers** : BM25 la bat avec le découpage naïf,
>    et rattrape 148 de ses échecs.


---

## 1. Pourquoi un protocole avant le premier nombre

Un benchmark comporte beaucoup de choix libres : quelles requêtes, quel k, quelle métrique, ce qui compte comme un succès,
quels hyperparamètres. Si vous les faites *après* avoir vu les résultats, vous choisirez inconsciemment
ceux qui racontent l'histoire que vous attendiez. Le remède est ennuyeux et efficace : **écrire chaque choix,
figer le fichier, puis lancer.** Les changements faits ensuite sont listés comme *amendements*, chacun avec sa
raison et son moment par rapport aux résultats.

Notre protocole ([`b2_retrieval_protocol.yaml`](/configs/b2_retrieval_protocol.yaml)) fixe :

- le corpus, les requêtes et le sha256 des fichiers bruts ;
- les deux découpages et leur correspondance exacte avec les faits de référence ;
- les configurations, leurs hyperparamètres (aucun réglé sur les requêtes de test) et la profondeur du reclasseur ;
- les métriques, les valeurs de k, les tests statistiques et la correction pour comparaisons multiples.

Trois amendements ont été faits pendant l'implémentation, tous **avant qu'aucune métrique ne soit lue**. Un quatrième
(A4, après les résultats) ne fait qu'abandonner la contextualisation de référence prévue avec Claude.

| | Ce qui a changé | Pourquoi |
|---|---|---|
| A1 | un fait de référence correspond à un *ensemble* de fragments acceptables | avec le découpage conscient des tableaux, une ligne d'en-tête de référence est répétée dans chaque fragment de ligne |
| A2 | rapporter aussi `pass_all` à **budget de tokens** fixe | les fragments naïfs sont 2× plus longs et fusionnent des faits, ce qui les avantage à k égal |
| A3 | détecter les tableaux dont la première ligne est une donnée | trouvé lors de l'audit manuel : un faux en-tête polluait chaque ligne de 38 tableaux |

A3 a aussi impliqué de jeter une première exécution qui avait été arrêtée avant qu'aucune métrique ne soit lue. C'est
ce que coûte « le protocole d'abord » en pratique, et c'est pourquoi cela en vaut la peine.

## 2. Transformer FinQA en benchmark de recherche

FinQA (Chen et al., EMNLP 2021) est un jeu de données de *question-réponse* : 8k questions demandant un raisonnement
numérique sur des rapports financiers, chacune avec des **faits justificatifs** annotés (`gold_inds`) et un
**programme de raisonnement** (`subtract(5829, 5735)`). Il n'a pas été construit pour la recherche, et cela se voit de trois façons.

### 2.1 Des pages, pas des rapports

Chaque enregistrement contient **une page** d'un 10-K : les phrases avant le tableau, le tableau, les phrases après.
Notre corpus est constitué des 380 pages uniques du split de test (100 entreprises), regroupées dans un seul index. Il est
plus petit qu'une vraie base documentaire mais possède la propriété qui compte : des **quasi-doublons**. 71 des
100 entreprises ont des pages de plusieurs années, avec les mêmes tableaux et les mêmes formulations.

### 2.2 Des questions écrites pour une page

Seules **7.6 %** des questions nomment leur entreprise. *« What is the percentage change in rental expense
from 2015 to 2016? »* est une bonne question quand on a la page sous les yeux, et une question désespérée dans un
index commun : des dizaines de pages y répondent. Mesurer si un système de recherche trouve *la* page reviendrait à
mesurer l'ambiguïté de la question.

Le protocole rétablit ce qu'un analyste sait toujours, **quel émetteur**, en préfixant le nom de l'entreprise :
`"Global Payments: what percentage of lease payments will be paid out in the first year?"`. Pas
l'année : l'année du dossier FinQA n'est pas de façon fiable l'exercice fiscal du rapport. Deux réglages annexes
encadrent l'effet :

- **question brute** : pas de préfixe. Mesure le plafond d'ambiguïté.
- **filtre entreprise** : restreindre la recherche aux fragments de l'entreprise (un pré-filtre sur métadonnées). C'est
  l'alternative de production au fait de mettre l'entité dans la requête.

### 2.3 Le fragment de référence dépend du découpage

Un fait de référence est une phrase ou une ligne de tableau. Le **fragment** qui le contient dépend de la façon dont la page a été coupée.
Le jeu de référence est donc défini au **niveau du fait** et mis en correspondance avec les fragments pour chaque stratégie (§3). Ainsi,
les deux découpages sont évalués sur les mêmes preuves.

## 3. Découpage : là où vit le problème des tableaux

| | naïf | conscient des tableaux |
|---|---|---|
| Règle | page linéarisée, fenêtres fixes de 200 tokens | phrases regroupées jusqu'à 200 tokens, jamais à travers le tableau ; un fragment par ligne de tableau |
| Ligne de tableau | `2015 net revenue \| $ 5829` (en-têtes peut-être dans un autre fragment) | `2015 net revenue \| amount ( in millions ): $ 5829` |
| Fragments | 1,702 | 4,024 |
| Tokens / fragment | 178 en moyenne | 80 en moyenne, 43 en médiane |
| Correspondance avec la référence | fragment contenant la plus grande part du fait | exacte |

Mesuré sur les preuves de référence avec le découpage naïf :

- **9.9 %** des faits de référence sont **coupés entre deux fragments** ;
- **27 %** des lignes de tableau de référence tombent dans un fragment **sans leur ligne d'en-tête**. Une cellule perd alors son
  unité (« in millions ») et sa colonne (quelle année).

C'est l'échec d'Armor Gestion (« le pilote naïf hallucinait des chiffres ») résumé en deux nombres.

### Le piège du k égal

Les fragments naïfs sont deux fois plus longs et contiennent souvent plusieurs faits de référence à la fois (1.22 ensembles de référence par
question contre 1.59). À **k égal**, le découpage naïf *paraît* donc meilleur sur `pass_all@k` : il envoie deux fois
plus de tokens et a besoin de moins de succès. Comparer des découpages à k égal revient à comparer deux tailles de
prompt différentes. La comparaison équitable se fait à **budget de tokens** égal : prendre les fragments dans l'ordre du classement jusqu'à
utiliser 1,000 (ou 2,000) tokens, et vérifier si tous les faits de référence y figurent. C'est aussi la vraie
contrainte : la fenêtre de contexte du LLM et le coût par token.

## 4. Les configurations

| Config | Étape 1 | Étape 2 |
|---|---|---|
| `bm25` | BM25 (k1 = 1.5, b = 0.75), scores positifs uniquement | - |
| `dense` | cosinus sur `bge-base-en-v1.5`, recherche exacte, préfixe de requête BGE | - |
| `hybrid` | RRF (k = 60) du top-100 dense et du top-100 BM25 | - |
| `hybrid_rerank` | top-50 hybride | `bge-reranker-v2-m3` (fp16) note les 50 paires (requête, fragment) |
| `contextual_*` | mêmes systèmes de recherche sur des **fragments contextualisés** : contexte écrit par un LLM + fragment, pour les deux index | |

Chaque configuration renvoie un classement de 50 fragments, ce qui suffit pour la métrique à budget de tokens.

### Le reclassement par encodeur croisé, concrètement

Le bi-encodeur compare deux vecteurs calculés séparément. L'encodeur croisé (cross-encoder) lit
`[CLS] query [SEP] chunk [SEP]` en une seule passe et produit un score de pertinence. Chaque token de la requête
porte son attention sur chaque token du fragment, il peut donc vérifier que « 2015 » dans la requête correspond à la *colonne 2015*
de la ligne, et pas seulement que les deux textes mentionnent des années. Rien ne peut être précalculé, donc le coût est
**une passe avant par candidat et par requête**. C'est pourquoi il ne voit que le top-50 d'une première
étape bon marché.

## 5. Métriques

Une question a un ou plusieurs faits de référence (les opérandes de son calcul). Pour une liste classée :

| Métrique | Définition | Pourquoi |
|---|---|---|
| **`pass_all@k`** (principale) | 1 si **chaque** fait de référence est dans le top-k | une soustraction a besoin des deux nombres ; un seul ne suffit pas |
| `pass_any@k` | 1 si au moins un fait de référence est dans le top-k | comparable au Pass@k du cookbook |
| `recall@k` | fraction des faits de référence dans le top-k | crédit partiel |
| `mrr@10` | 1 / rang du premier fragment de référence | la preuve arrive-t-elle *en premier* ? |
| `pass_all@{1000,2000}tok` | `pass_all` sur le plus long préfixe tenant dans le budget de tokens | équitable entre découpages (§3) |
| latence p50 / p95 | temps réel par requête, recherche seule, modèles chauds, lot de 1 | le prix de chaque couche |

## 6. Statistiques : quelle est notre certitude ?

### 6.1 Intervalles de confiance par bootstrap

Les 1,147 requêtes sont un *échantillon* des questions que des analystes pourraient poser. Relancer sur un autre échantillon
donnerait d'autres nombres. Le **bootstrap par percentiles** estime cette variabilité : rééchantillonner les
requêtes avec remise 10,000 fois, recalculer la moyenne à chaque fois, et prendre les quantiles 2.5 % et 97.5 %.
Avec n = 1,147 et un taux autour de 60 %, l'intervalle à 95 % fait environ ±2.8 points.

### 6.2 Tests appariés : comparer les systèmes sur les mêmes requêtes

Deux configurations sont évaluées sur les **mêmes** requêtes. La plupart des requêtes sont faciles pour les deux ou difficiles
pour les deux ; elles ne disent rien sur le meilleur système. Seules les requêtes **discordantes** comptent :

| | B réussit | B échoue |
|---|---|---|
| **A réussit** | (aucune information) | `a_only` |
| **A échoue** | `b_only` | (aucune information) |

Sous l'hypothèse « aucune différence », une requête discordante a autant de chances de favoriser A que B, donc `b_only` suit une
Binomiale(`a_only` + `b_only`, 0.5). C'est le **test exact de McNemar**. Il est bien plus sensible
que de vérifier si deux intervalles de confiance se chevauchent, car il retire la difficulté commune des requêtes.

### 6.3 Comparaisons multiples : Holm

Nous effectuons 10 tests appariés : 3 le long de la chaîne de couches pour chaque découpage (dense → hybrid → hybrid_rerank →
contextual_hybrid_rerank), et naïf vs conscient des tableaux pour 4 configs. À α = 0.05, tester 10 hypothèses nulles vraies
donnerait au moins un faux positif avec une probabilité allant jusqu'à 1 − 0.95¹⁰ ≈ 40 %.
La **correction de Holm** trie les p-valeurs et multiplie la plus petite par 10, la suivante par 9, et ainsi de suite (en gardant la suite monotone). Elle
contrôle la probabilité d'*un quelconque* faux positif à 5 %, et est uniformément plus puissante que la simple
correction de Bonferroni.

## 7. Résultats

Tous les nombres ci-dessous sont lus dans [`results/summary.csv`](/blocks/02-retrieval-bench/results/summary.csv) et
[`results/paired_tests.csv`](/blocks/02-retrieval-bench/results/paired_tests.csv) (`make b2-report`). Réglage principal : nom de
l'entreprise préfixé à la question. Entre crochets : intervalle bootstrap à 95 %. Notebook :
[02 résultats](notebooks/02_results.ipynb).

| Config | naïf `pass_all@10` | conscient des tableaux `pass_all@10` | latence p50 (naïf) |
|---|---|---|---|
| `bm25` | 0.735 [0.709, 0.760] | 0.480 [0.452, 0.509] | 4 ms |
| `dense` | 0.674 [0.646, 0.701] | 0.516 [0.486, 0.545] | 6 ms |
| `hybrid` | 0.726 [0.700, 0.752] | 0.542 [0.514, 0.571] | 9 ms |
| `hybrid_rerank` | 0.840 [0.818, 0.860] | 0.605 [0.576, 0.633] | 355 ms |
| `contextual_bm25` | 0.874 [0.854, 0.893] | 0.734 [0.708, 0.759] | 4 ms |
| `contextual_dense` | 0.853 [0.831, 0.873] | 0.783 [0.759, 0.806] | 6 ms |
| `contextual_hybrid` | 0.892 [0.874, 0.909] | 0.790 [0.765, 0.813] | 9 ms |
| `contextual_hybrid_rerank` | **0.944** [0.930, 0.957] | **0.811** [0.788, 0.833] | 446 ms |

### 7.1 Ce que rapporte chaque couche (tests appariés)

| Comparaison | Δ `pass_all@10` | `a_only` | `b_only` | p de Holm |
|---|---|---|---|---|
| naïf : dense → hybrid | +5.2 pts | 36 | 96 | < 10⁻⁴ |
| naïf : hybrid → hybrid_rerank | +11.3 pts | 11 | 141 | < 10⁻⁴ |
| naïf : hybrid_rerank → contextual_hybrid_rerank | +10.5 pts | 11 | 131 | < 10⁻⁴ |
| conscient des tableaux : dense → hybrid | +2.6 pts | 34 | 64 | 0.003 |
| conscient des tableaux : hybrid → hybrid_rerank | +6.3 pts | 28 | 100 | < 10⁻⁴ |
| conscient des tableaux : hybrid_rerank → contextual_hybrid_rerank | +20.6 pts | 23 | 259 | < 10⁻⁴ |

Lisez les colonnes discordantes : en passant de hybrid à hybrid + reclasseur avec le découpage naïf, 141
questions sont nouvellement résolues et 11 sont perdues. Une couche n'est jamais exempte de régressions, mais ici le
bilan est très déséquilibré.

Trois leçons :

- **L'hybride aide moins que le reclasseur.** RRF ne peut que réordonner ce que BM25 et la recherche dense ont déjà trouvé.
  Le reclasseur lit la requête et le fragment ensemble et corrige l'ordre *à l'intérieur* de la liste de candidats.
- **Les fragments contextualisés aident chaque système de recherche, la recherche dense plus que tout** : +17.9 points pour dense avec le découpage naïf,
  +26.7 avec le découpage conscient des tableaux. Une phrase de contexte (« This chunk provides receivables from the money pool
  for Entergy Gulf States Louisiana as of December 31 for 2011–2008 ») donne au plongement (embedding)
  l'entreprise, l'année et le tableau qui lui manquaient.
- **Seules les étapes de la chaîne ci-dessus ont été testées.** Par exemple, `contextual_hybrid` →
  `contextual_hybrid_rerank` avec le découpage conscient des tableaux (+2.1 points) ne figurait pas dans le protocole, donc nous ne
  le revendiquons pas comme un gain.

## 8. Découpage : la surprise du découpage conscient des tableaux

Nous nous attendions à ce que le découpage conscient des tableaux gagne : il ne sépare jamais une ligne de son en-tête. Il perd, avec
chaque configuration, et les tests appariés sont tous significatifs (−13 à −23 points).

### 8.1 Pas un artefact du k égal

Le §3 prévenait que le k égal favorise le découpage naïf (fragments plus longs, plus de tokens envoyés). À **budget de tokens** égal,
l'écart se réduit, mais reste :

| `pass_all` @ 2,000 tokens | naïf | conscient des tableaux |
|---|---|---|
| `hybrid_rerank` | 0.840 | 0.657 |
| `contextual_hybrid_rerank` | 0.926 | 0.848 |

### 8.2 Granularité : les preuves sont dispersées

Répartition par nombre de faits de référence par question, `contextual_hybrid_rerank`
([`results/pass_by_n_gold.csv`](/blocks/02-retrieval-bench/results/pass_by_n_gold.csv)) :

| fragments de référence par question | naïf : n | naïf `pass_all@10` | conscient des tableaux : n | conscient des tableaux `pass_all@10` |
|---|---|---|---|---|
| 1 | 912 | 0.981 | 607 | 0.952 |
| 2 | 224 | 0.808 | 427 | 0.719 |
| 3+ | 11 | 0.636 | 113 | 0.398 |

Deux effets s'additionnent. Le découpage conscient des tableaux transforme beaucoup de questions à un seul fragment en questions à plusieurs fragments (540
questions avec 2+ fragments de référence, contre 235), et chaque fragment de référence supplémentaire est une chance de plus de le manquer.
`pass_any@10` reste élevé pour le découpage conscient des tableaux (0.958) : il atteint la bonne page, puis manque l'une
des lignes. Avant la contextualisation, une ligne isolée était aussi difficile à trouver tout court (0.865 même avec un
seul fait de référence) ; le contexte comble l'essentiel de cette partie de l'écart.

**Conséquence pratique.** « Conscient des tableaux » n'est pas un choix de conception unique. Un fragment *par ligne* est trop
fin pour des questions qui combinent des lignes. Alternatives à tester (non faites ici) : un fragment par tableau,
ou par groupe de lignes avec l'en-tête, ou rechercher une ligne puis l'étendre à tout son tableau
(recherche small-to-big).

## 9. Forme de la requête : l'entité dans la requête, ou l'entité comme filtre

`pass_all@10` par réglage :

| | question brute | entreprise dans la requête (principal) | filtre entreprise |
|---|---|---|---|
| naïf `hybrid_rerank` | 0.813 | 0.840 | 0.935 |
| naïf `contextual_hybrid_rerank` | 0.873 | 0.944 | 0.970 |
| conscient des tableaux `hybrid_rerank` | 0.616 | 0.605 | 0.761 |
| conscient des tableaux `contextual_hybrid_rerank` | 0.717 | 0.811 | 0.851 |

- **Filtrer sur les métadonnées est le levier isolé le plus puissant** quand l'entité est connue : +9.5 points
  pour la recherche naïve simple, sans coût. En production, extrayez l'entreprise (et idéalement
  l'exercice fiscal) de la question et filtrez dessus.
- **Fragments contextualisés + entreprise dans la requête (0.944) bat le filtre sans contexte (0.935).**
  Le contexte place le nom de l'entreprise dans chaque fragment, la requête peut donc le retrouver.
- Contexte et filtre se recouvrent : avec le filtre, la contextualisation n'ajoute que 3.5 points avec le découpage naïf.
  Une grande partie de sa valeur ici est la désambiguïsation entre émetteurs et entre années.

## 10. Analyse des erreurs

Notebook : [03 analyse des erreurs](notebooks/03_error_analysis.ipynb). Fichiers écrits par
`make b2-analysis`.

### 10.1 Cinq façons d'échouer

Pour chaque échec à k = 10, nous regardons ce qui n'a pas marché. Cette taxonomie est **exploratoire** : elle a été
définie après avoir vu les résultats, elle décrit donc les échecs mais ne classe jamais les configurations.

| Mode (effectifs sur 1,147) | naïf `hybrid_rerank` | naïf + contexte | conscient des tableaux `hybrid_rerank` | conscient des tableaux + contexte |
|---|---|---|---|---|
| succès | 963 | 1,083 | 694 | 930 |
| partiel (certains faits de référence, pas tous) | 94 | 46 | 253 | 169 |
| top-1 d'**une autre entreprise** | 39 | 2 | 77 | 3 |
| top-1 même entreprise, **autre page** (année) | 25 | 9 | 47 | 18 |
| top-1 bonne page, mauvais fragment | 26 | 7 | 76 | 27 |

Les fragments contextualisés suppriment presque tous les échecs dus à la mauvaise entreprise et la plupart de ceux dus à la mauvaise année. Ce qui reste est
`partial` : le système de recherche a trouvé le bon endroit mais pas tous les nombres dont la question a besoin.

### 10.2 Les échecs de la recherche dense que BM25 rattrape

[`results/bm25_rescues.csv`](/blocks/02-retrieval-bench/results/bm25_rescues.csv) liste les questions où BM25 trouve chaque
fait de référence dans le top 10 et la recherche dense non : **148** avec le découpage naïf (réglage principal), 66 avec le
découpage conscient des tableaux. Un cas typique, Adobe :

> *« The combined amount of accrued interest and penalties related to tax positions … was what
> percent of the total ending balance as of November 28 2008? »*

Le fragment de référence est le tableau FIN 48 des avantages fiscaux non comptabilisés. BM25 le classe 2e : la question
partage avec lui des tokens rares (« tax positions », « ending balance », « 2008 »). La recherche dense classe en premier un
tableau de charges de restructuration tiré des mêmes notes : même entreprise, même registre de langue, mauvais
tableau. La recherche dense capte le *sujet* ; elle brouille les postes exacts. Les questions financières en sont pleines,
c'est pourquoi BM25 seul bat la recherche dense avec le découpage naïf (0.735 contre 0.674).

## 11. Coûts et limites

**Coûts** (cette machine : RTX 5070 Laptop, 8 GB) :

- **Contextualisation** : 5,726 fragments avec `qwen2.5:7b-instruct` sur le GPU local, environ 0.9–1.1
  fragment/s, soit environ 1.5 heure-GPU. Elle s'exécute **une fois par fragment à l'ingestion**, n'ajoute rien à la
  latence des requêtes, et est mise en cache. Les contextes générés sont versionnés dans
  [`data/contexts/`](/data/contexts/) : `make b2` les réutilise au lieu de relancer le LLM,
  dont la sortie n'est pas reproductible au bit près d'un matériel ou d'une version à l'autre.
- **Reclasseur** : une passe d'encodeur croisé sur 50 candidats par requête, 355 ms en médiane (naïf). Le contexte
  allonge les fragments, donc le reclasseur ralentit : 446 ms.
- Dense, BM25 et RRF restent sous les 15 ms.

**Limites** (lisez les nombres en les gardant à l'esprit) :

- **Petit corpus.** 380 pages regroupées dans un seul index. Une vraie base documentaire contient bien plus de distracteurs ;
  les scores absolus seraient plus bas, et la valeur des filtres et du contexte probablement plus élevée.
- **Contextualiseur local.** Les contextes viennent d'un modèle ouvert de 7B. Une exécution de référence avec un modèle de la classe
  Claude Haiku était prévue, puis abandonnée (amendement A4) : nous ne savons pas ce qu'un LLM plus puissant
  apporterait.
- **Recherche uniquement.** Un fragment de référence récupéré ne garantit pas une réponse correcte. La génération est
  mesurée dans un bloc ultérieur.
- **Une seule conception consciente des tableaux.** « Un fragment par ligne » a perdu ; d'autres conceptions conscientes des tableaux n'ont pas été testées.
- **Hyperparamètres fixes.** Rien n'a été réglé sur les requêtes de test (fenêtre, k de RRF, profondeur du reclasseur),
  par conception. Un système réglé pourrait faire mieux, et aurait besoin d'un jeu de développement séparé pour rester honnête.

## 12. Que dire à un client

1. **Ne livrez pas de recherche dense seule sur des documents financiers.** Ajoutez BM25 (hybride) : c'est presque
   gratuit et cela attrape les postes exacts.
2. **Mettez l'entité dans la recherche** : un filtre sur métadonnées portant sur l'entreprise (et l'année) si la question
   la nomme, des fragments contextualisés sinon. La plupart des échecs sur des corpus multi-entreprises sont des succès sur la mauvaise entreprise
   ou la mauvaise année.
3. **Contextualisez à l'ingestion** si le budget permet une passe LLM unique sur le corpus : +10 à
   +20 points ici, aucun coût en latence.
4. **Ajoutez un reclasseur** quand ~400 ms par requête sont acceptables ; c'est le plus gros gain isolé sans
   contexte.
5. **Testez le découpage sur vos propres questions** avant de croire une étiquette « conscient des tableaux » : le découpage
   le plus fin n'est pas le meilleur quand les questions combinent plusieurs chiffres.
