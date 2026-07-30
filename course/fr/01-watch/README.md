[English](../../en/01-watch/README.md)

# Bloc 1 - Veille : du RAG naïf à la recherche contextuelle, hybride et agentique

> **Objectif du bloc.** Comprendre, à partir des principes de base, *pourquoi* le RAG naïf échoue,
> et connaître les trois familles de réponses vers lesquelles le domaine a convergé : **corriger la
> représentation** (Contextual Retrieval), **corriger le classement** (recherche hybride +
> reclassement) et **laisser le modèle piloter la recherche** (recherche agentique, A-RAG). Aucun
> chiffre de benchmark issu de nos propres mesures ici : ils arrivent au Bloc 2.
>
> **Prérequis.** Être à l'aise avec Python et les bases du ML (vecteurs, produits scalaires,
> train/test). Aucune connaissance préalable en recherche d'information (RI) n'est supposée.
>
> **Supports.** Ce cours · [notebook](notebooks/01_retrieval_fundamentals.ipynb) (exécuté, corpus
> jouet) · [fiche de révision](cheatsheet.md) · [exercices](exercises.md) · code dans
> [`src/ragbench/lexical.py`](/src/ragbench/lexical.py) et
> [`src/ragbench/fusion.py`](/src/ragbench/fusion.py).

## Sources

| # | Source | Pourquoi elle compte |
|---|--------|----------------------|
| S1 | Anthropic, [*Introducing Contextual Retrieval*](https://www.anthropic.com/engineering/contextual-retrieval) (2024) | La technique de référence, chiffrée : plongements contextuels + BM25 contextuel + reclassement |
| S2 | Du et al., [*A-RAG: Scaling Agentic RAG via Hierarchical Retrieval Interfaces*](https://arxiv.org/abs/2602.03442) (arXiv 2602.03442, février 2026) | La frontière : donner au modèle des outils de recherche au lieu d'un pipeline fixe |
| S3 | Young Gao, [*RAG Is Not Dead: Advanced Retrieval Patterns That Actually Work in 2026*](https://dev.to/young_gao/rag-is-not-dead-advanced-retrieval-patterns-that-actually-work-in-2026-2gbo) (dev.to, mars 2026) | La boîte à outils du praticien, avec du code : recherche hybride, reclassement, transformation de requête, boucle agentique |

---

## 1. Ce qu'est le RAG, et ce que signifie « qualité de la recherche »

### 1.1 Le problème que résout le RAG

Un modèle de langage ne connaît que ce qui figurait dans ses données d'entraînement, figées à une
date limite, et il ne peut pas citer l'origine d'un fait. La **génération augmentée par recherche
(Retrieval-Augmented Generation, RAG)** ajoute une étape : avant de répondre, on récupère des
passages pertinents dans *vos* documents et on les place dans le prompt. Le modèle répond alors *à
partir de* ces passages, et peut les citer.

S1 ajoute une première règle utile : **si toute votre base de connaissances tient dans le prompt
(moins de ~200,000 tokens, environ 500 pages), passez-vous du RAG.** Mettez tout dans le contexte
et utilisez la mise en cache du prompt. Le RAG sert aux corpus trop volumineux pour cela, comme les
milliers de documents réglementaires d'un gérant d'actifs.

### 1.2 Le pipeline naïf

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (once)"]
        D[Documents] --> C[Split into chunks] --> E[Embed each chunk] --> V[(Vector index)]
    end
    subgraph Query["Query time (every request)"]
        Q[Question] --> QE[Embed question] --> S[Top-k by cosine similarity]
        V --> S
        S --> P[Stuff k chunks into prompt] --> G[LLM generates answer]
    end
```

Quatre étapes : **découper en fragments (chunks) → calculer les plongements → top-k → générer**.
N'importe qui peut le construire en un après-midi, et c'est tout l'intérêt du mini-plan : c'est un
produit banalisé. La valeur est de le rendre *fiable*.

### 1.3 Deux étapes, deux types d'échec

Une réponse fausse a l'une de deux causes, et elles demandent des corrections opposées :

| Échec | Ce qui s'est passé | La correction se trouve dans |
|---|---|---|
| **Échec de recherche** | Le passage contenant la réponse n'était pas dans le top-k | le découpage, la représentation, le classement |
| **Échec de génération** | Le bon passage était là, mais le modèle l'a mal lu, ignoré ou contredit | le prompt, le modèle, les contrôles d'ancrage |

Si l'on ne regarde que les réponses finales, on ne peut pas les distinguer, et l'on finit par
« améliorer le prompt » alors que le bon fragment n'a jamais atteint le modèle. **Tout ce projet
mesure la recherche isolément**, en posant une seule question : *le fragment de référence a-t-il été
retrouvé ?*

### 1.4 Les métriques de recherche nécessaires dès maintenant

Supposons que chaque question de test ait un seul **fragment de référence** connu (celui qui
contient la réponse).

- **Pass@k** (aussi appelé *hit rate@k*, taux de succès@k) : la proportion de questions dont le
  fragment de référence apparaît dans les k premiers résultats. Avec un seul fragment de référence
  par question, Pass@k est égal au **recall@k** (rappel@k).
- **recall@k** en général : la proportion de *tous* les fragments pertinents qui figurent dans le
  top-k, moyennée sur les questions. Il diffère de Pass@k quand une question nécessite plusieurs
  fragments.
- **Taux d'échec@k = 1 − recall@k**. C'est la métrique que rapporte S1, à k = 20.
- **Réduction relative** : si le taux d'échec passe de 5.7 % à 2.9 %, la réduction vaut
  (5.7 − 2.9) / 5.7 = **49 %**. Attention : elle est *relative*. En valeur absolue, c'est 2.8
  points.

> **Pourquoi k compte.** Un k plus grand augmente le rappel (plus de chances d'inclure le fragment
> de référence) mais envoie plus de texte au LLM : plus de coût, plus de latence et plus de
> distracteurs. S1 a trouvé k = 20 meilleur que 5 ou 10 pour leur configuration. Le bon k se
> mesure.

---

## 2. Les fondamentaux : recherche dense et lexicale

### 2.1 Plongements et similarité cosinus (recherche dense)

Un **modèle de plongement (embedding)** transforme un morceau de texte en un vecteur de quelques
centaines de nombres (384 pour `bge-small`, 768 pour `bge-base`). Il est entraîné pour que des
textes de sens proche se retrouvent proches les uns des autres. La recherche devient alors de la
géométrie : on classe les fragments par **similarité cosinus** avec le vecteur de la requête.

$$\cos(q, d) = \frac{q \cdot d}{\lVert q \rVert\,\lVert d \rVert}$$

Avec des vecteurs normalisés L2 (norme 1), c'est simplement un produit scalaire : noter un million
de fragments revient à une seule multiplication matrice-vecteur.

Cette architecture s'appelle un **bi-encodeur** (bi-encoder) : la requête et le document sont
encodés *séparément*, si bien que les vecteurs des documents peuvent être calculés une seule fois, à
l'ingestion. C'est ce qui la rend rapide. C'est aussi ce qui la limite : la requête ne « voit »
jamais le document, et toute la nuance d'un passage doit être comprimée dans un seul vecteur.

**Points forts :** paraphrases et synonymes (« share buyback » ↔ « repurchased shares »).
**Points faibles :** identifiants rares (`KX-4417` vs `KX-4471`, `ASC 842`), nombres exacts,
acronymes que le modèle a rarement vus. Le vecteur d'un code inconnu est souvent proche de celui
d'un code *d'apparence similaire*.

> **Piège.** Les modèles BGE attendent un préfixe d'instruction fixe côté *requête*
> (`"Represent this sentence for searching relevant passages: "`). L'oublier ne fait rien planter.
> La recherche devient simplement moins bonne, sans bruit.

### 2.2 BM25 (recherche lexicale)

**BM25** classe les documents selon les mots qu'ils partagent littéralement avec la requête. Il
affine TF-IDF avec deux idées. Pour une requête $q$ et un document $d$ :

$$\text{BM25}(q,d)=\sum_{t\in q}\text{IDF}(t)\cdot\frac{tf(t,d)\,(k_1+1)}{tf(t,d)+k_1\left(1-b+b\,\dfrac{|d|}{\text{avgdl}}\right)}$$

Lisons-la terme par terme :

| Élément | Signification | Intuition |
|---|---|---|
| $tf(t,d)$ | nombre d'occurrences du terme $t$ dans $d$ | plus de mentions → plus pertinent… |
| $k_1$ (≈ 1.2–2.0) | **saturation** | …mais la 10e mention apporte bien moins que la 1re |
| $\lvert d \rvert / \text{avgdl}$ | longueur du document rapportée à la moyenne | les longs documents contiennent plus de mots par hasard |
| $b$ (≈ 0.75) | force de la **normalisation par la longueur** | $b=1$ : pénaliser pleinement la longueur ; $b=0$ : l'ignorer |
| $\text{IDF}(t)=\ln\frac{N-n_t+0.5}{n_t+0.5}$ | rareté de $t$ parmi les $N$ documents ($n_t$ le contiennent) | les mots rares sont informatifs ; « the » ne l'est pas |

Deux conséquences comptent pour la finance :

- **Un token rare domine.** Dans le notebook, la requête `KX-4417 borrowing limit` est découpée en
  `kx`, `4417`, `borrowing`, `limit`. `4417` n'apparaît que dans un seul document et apporte
  l'essentiel du score. BM25 sépare `KX-4417` de `KX-4471` d'un facteur d'environ 2.4, là où la
  recherche dense les sépare de 0.04 en cosinus.
- **Pas de correspondance littérale, pas de score.** `share buyback` obtient un score **nul** face à
  « repurchased 2.1 million shares » : « buyback » n'apparaît jamais, et notre tokenizer ne
  ramène pas « shares » à la racine « share ».

### 2.3 Un détail à connaître : le plancher de l'IDF

Quand un terme apparaît dans plus de la moitié des documents, son IDF brut est **négatif** : il
*abaisserait* le score des documents qui le contiennent. `rank-bm25` (et notre implémentation, qui
la reproduit exactement) remplace les IDF négatifs par $\varepsilon \times \text{IDF moyen}$
($\varepsilon=0.25$). Sur de vrais corpus, ce plancher est un petit nombre positif. Sur de minuscules
corpus jouets où la plupart des termes sont fréquents, la moyenne elle-même peut être négative, et
le plancher aussi. Notre suite de tests fixe ce comportement
(`test_idf_floor_can_be_negative_on_tiny_corpora`). C'est un bon exemple du principe « vérifier
l'implémentation de référence, pas seulement la formule du manuel ».

### 2.4 Dense contre lexical, côte à côte

| | Dense (bi-encodeur) | BM25 |
|---|---|---|
| Fait correspondre | le sens | les tokens exacts |
| Gagne sur | paraphrases, synonymes, questions vagues | codes, tickers, nombres, références juridiques, noms rares |
| Perd sur | identifiants rares, acronymes inconnus | synonymes, flexions, paraphrases |
| Index | vecteurs (index GPU/ANN) | index inversé (peu coûteux) |
| Réglages | choix du modèle, préfixe, découpage | $k_1$, $b$, tokenizer, racinisation |

Ils échouent sur des requêtes *différentes*. C'est tout l'argument en faveur de leur combinaison.

---

## 3. Pourquoi le RAG naïf échoue

S3 liste quatre modes d'échec. Nous ajoutons celui qui est au cœur de S1 :

1. **Le découpage casse le sens.** Une fenêtre fixe de 512 tokens coupe les paragraphes, sépare une
   question de sa réponse et, point crucial en finance, **tranche les tableaux** si bien qu'une
   cellule perd ses en-têtes de ligne et de colonne.
2. **Les fragments perdent leur contexte** (le point central de S1). Prenons *« The company's
   revenue grew by 3 % over the previous quarter. »* Quelle entreprise ? Quel trimestre ? Le
   fragment est exact mais n'est plus *trouvable* : une requête sur « ACME Q2 2023 revenue » ne
   partage avec lui ni le nom ni la période.
3. **Similarité ≠ pertinence.** Un fragment peut être sémantiquement proche de la question sans y
   répondre.
4. **Le top-k est grossier.** Les k fragments les plus *similaires* ne sont pas forcément les k plus
   *utiles*.
5. **Aucune compréhension de la requête.** La question brute de l'utilisateur part directement vers
   la recherche vectorielle, avec ses fautes de frappe, son ambiguïté et ses sous-questions
   multiples.

Chacune des sections suivantes corrige un ou plusieurs de ces points.

---

## 4. Contextual Retrieval (S1) : corriger la représentation

### 4.1 L'idée

Avant l'indexation, on demande à un LLM d'écrire un **court contexte (≈ 50–100 tokens) qui situe
chaque fragment dans son document**, et on le place en tête du fragment. On construit ensuite les
*deux* index sur le texte contextualisé :

- **Contextual Embeddings** (plongements contextuels) : calculer le plongement de
  `context + chunk` au lieu de `chunk`.
- **Contextual BM25** (BM25 contextuel) : indexer `context + chunk` dans BM25.

```mermaid
flowchart LR
    Doc[Whole document] --> LLM
    Ch[Chunk] --> LLM["LLM: situate this chunk<br/>within the document"]
    LLM --> Ctx["Context (50–100 tokens)"]
    Ctx --> Cat["context + chunk"]
    Ch --> Cat
    Cat --> Emb[Embedding index]
    Cat --> BM[BM25 index]
```

Avant : *« The company's revenue grew by 3 % over the previous quarter. »*
Après : *« This chunk is from ACME Corp's SEC filing on Q2 2023 performance; the previous quarter's
revenue was $314 million. The company's revenue grew by 3 % over the previous quarter. »*

Désormais, « ACME », « Q2 2023 » et « revenue » figurent dans le texte indexé. Le fragment peut être
trouvé à la fois par le moteur dense et par le moteur lexical.

### 4.2 Le prompt

S1 utilise Claude 3 Haiku avec ce prompt (reproduit en substance) :

```text
<document>
{{WHOLE_DOCUMENT}}
</document>
Here is the chunk we want to situate within the whole document
<chunk>
{{CHUNK_CONTENT}}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the
purposes of improving search retrieval of the chunk. Answer only with the succinct context and
nothing else.
```

Le **document entier** est envoyé à chaque appel. Ce serait d'un coût prohibitif sans l'astuce
suivante.

### 4.3 Pourquoi la mise en cache du prompt le rend abordable

Tous les fragments d'un même document partagent le même long préfixe (le document). Avec la **mise
en cache du prompt**, ce préfixe est traité une seule fois puis réutilisé pour chaque fragment du
document. Seule la courte partie « fragment » change. L'estimation de S1, avec des fragments de
800 tokens, des documents de 8k tokens, 50 tokens d'instructions et 100 tokens de sortie : **environ
$1.02 par million de tokens de document, payé une seule fois à l'ingestion.**

C'est le contraste économique clé pour le Bloc 3 :

- **Contextual Retrieval** : coût payé **une fois par fragment à l'ingestion**, repayé seulement en
  cas de réindexation.
- **Reclassement** : coût payé **à chaque requête**.

### 4.4 Les résultats, lus attentivement

Configuration de S1 : plusieurs domaines (bases de code, fiction, articles arXiv, articles
scientifiques), plusieurs modèles de plongement, métrique **1 − recall@20** (taux d'échec sur le
top-20).

| Configuration | Taux d'échec @20 | Réduction relative |
|---|---|---|
| Plongements de base | 5.7 % | - |
| + Contextual Embeddings | 3.7 % | −35 % |
| + Contextual BM25 (hybride) | 2.9 % | **−49 %** |
| + Reclassement (top-150 → top-20, Cohere) | 1.9 % | **−67 %** |

Comment le lire :

- Les fameux **49 %** et **67 %** sont des réductions *relatives* d'un taux d'échec déjà bas
  (5.7 %). En valeur absolue : −2.8 et −3.8 points.
- Les couches **s'additionnent** : le contexte aide les plongements, la correspondance lexicale sur
  des fragments contextualisés aide davantage, le reclassement aide encore plus.
- La contextualisation a aidé **tous** les modèles de plongement testés. Gemini et Voyage en ont le
  plus profité.

### 4.5 Les conseils pratiques de S1

- **Le découpage compte toujours** : taille, frontières et chevauchement changent tous le résultat.
- **Adaptez le prompt** à votre domaine. Par exemple, incluez un glossaire des termes définis
  ailleurs dans la base de connaissances. (Dans le notebook, un contexte mentionnant « CECL »
  aurait sauvé la requête que les deux moteurs ont manquée.)
- **Plus de fragments n'est pas gratuit** : plus de contexte augmente le rappel mais peut distraire
  le modèle.
- **Lancez toujours des évaluations** sur vos propres données.

S3 présente une variante moins chère : le LLM ne voit que les **2,000 premiers caractères** du
document au lieu du document entier. Cela coûte moins, mais le contexte sera plus pauvre pour les
fragments situés loin dans un long document. C'est un compromis à mesurer plutôt qu'à supposer.

---

## 5. Recherche hybride, RRF et reclassement (S1, S3) : corriger le classement

### 5.1 Recherche hybride

On lance la recherche dense **et** la recherche BM25, puis on fusionne les deux listes classées.
Chacune rattrape ce que l'autre manque (§2.4). La fusion est la partie délicate : les scores BM25
ne sont pas bornés (de 0 à 30+) et les similarités cosinus vivent dans [−1, 1]. Les additionner n'a
pas de sens sans normalisation, et la normalisation est fragile.

### 5.2 Reciprocal Rank Fusion (RRF)

RRF contourne complètement les scores et utilise les **rangs** :

$$\text{RRF}(d)=\sum_{\text{lists }L} \frac{1}{k+\text{rank}_L(d)}\qquad(k=60\text{ by convention, Cormack et al., 2009})$$

- Un document bien classé dans les **deux** listes cumule deux contributions.
- $k$ atténue le haut du classement : avec $k=60$, le rang 1 vaut $1/61$ et le rang 10 vaut $1/70$,
  seulement 1.15× moins. Le consensus compte plus qu'une première place isolée. Avec $k=0$, le
  rang 1 vaut 10× le rang 10.
- L'exemple de S3 : un document classé 1er et 3e bat un document classé 2e et 2e, mais de très peu
  (0.032266 contre 0.032258). Nos tests vérifient exactement cela.

Implémentation : [`ragbench.fusion.rrf_fuse`](/src/ragbench/fusion.py), une dizaine de lignes.

> **Piège observé dans le notebook.** Si BM25 attribue un score nul à *tous* les documents, son
> « classement » n'est que l'ordre du corpus, et le fournir à RRF injecte du bruit. Ne transmettez
> que les documents de score positif.

S3 utilise plutôt l'`EnsembleRetriever` de LangChain avec des poids 0.6 (vecteur) / 0.4 (BM25).
C'est du RRF pondéré. Les poids sont un hyperparamètre de plus à valider, pas une constante
universelle.

### 5.3 Reclassement par encodeur croisé

Un **encodeur croisé** (cross-encoder) lit la requête **et** un passage candidat *ensemble* en une
seule passe avant, et produit un score de pertinence. Comme chaque token de la requête peut porter
son attention sur chaque token du passage, il juge la pertinence bien plus finement qu'un
bi-encodeur comparant deux vecteurs indépendants.

Le prix : rien ne peut être précalculé. Noter N candidats demande N passes avant **par requête**.
D'où le **schéma en deux étapes** :

```mermaid
flowchart LR
    Q[Query] --> R1["Stage 1 - cheap, high recall<br/>hybrid: dense + BM25 + RRF<br/>→ top-N candidates"]
    R1 --> R2["Stage 2 - expensive, high precision<br/>cross-encoder scores (query, chunk) pairs<br/>→ top-k"]
    R2 --> LLM[LLM]
```

| Source | Étape 1 → Étape 2 |
|---|---|
| S1 | top-150 → top-20 (reclasseur (reranker) Cohere) |
| S3 | top-20 → top-5 (Cohere `rerank-english-v3.0`) |
| Notre Bloc 2 | top-50 → top-k (`BAAI/bge-reranker-v2-m3`, GPU local) |

Le reclasseur ne peut que réordonner ce que l'étape 1 a trouvé. **L'étape 1 doit maximiser le
rappel ; l'étape 2 maximise la précision.** S3 mentionne aussi **ColBERT v2** (interaction tardive,
un vecteur par token) comme compromis : une qualité proche de l'encodeur croisé pour une vitesse
proche du bi-encodeur.

---

## 6. Les techniques côté requête (S3)

Au lieu d'améliorer l'index, on améliore la requête :

- **HyDE** : le LLM écrit une *réponse hypothétique*, dont on calcule le plongement pour chercher.
  Les réponses ressemblent davantage à des documents que les questions.
- **Expansion multi-requêtes** : générer 3+ reformulations, chercher avec chacune, dédupliquer.
- **Step-back prompting** : chercher aussi avec une version plus générale de la question.

Les trois coûtent un appel au LLM **par requête** et ajoutent de la latence. Elles ne font pas
partie de notre benchmark mais ont leur place dans la boîte à outils.

---

## 7. Recherche agentique : laisser le modèle piloter la recherche

### 7.1 Du workflow à l'agent

Tout ce qui précède est un **workflow fixe** : les mêmes étapes de recherche s'exécutent pour chaque
question. Le **RAG agentique** donne au LLM des **outils** de recherche et le laisse décider quoi
chercher, juger si les résultats suffisent, et chercher à nouveau sinon.

S3 présente la boucle agentique la plus simple, sous forme de machine à états LangGraph :

```mermaid
flowchart LR
    A[retrieve] --> B{grade:<br/>enough context?}
    B -- no --> C[rewrite query] --> A
    B -- yes --> D[generate]
```

### 7.2 A-RAG (S2) : des interfaces de recherche hiérarchiques

A-RAG pousse l'idée plus loin : plus aucun workflow prédéfini, seulement **trois outils à des
granularités différentes**, et le modèle décide comment les combiner.

| Outil | Entrée | Renvoie | Niveau |
|---|---|---|---|
| `keyword_search` | mots-clés de 1 à 3 mots, `top_k` (5 par défaut, 20 max) | identifiants de fragments + phrases correspondantes en extraits | mot-clé |
| `semantic_search` | requête en langage naturel, `top_k` | identifiants de fragments + phrases les plus proches en extraits | phrase |
| `chunk_read` | identifiants de fragments | texte complet du fragment (peut aussi lire les voisins ±1) | fragment |

Détails de conception à remarquer :

- **Divulgation progressive.** Les recherches renvoient des *extraits*, pas des fragments complets.
  Le modèle ne lit un fragment complet que si un extrait semble prometteur. Cela garde le contexte
  réduit.
- **`semantic_search` travaille au niveau de la phrase** : chaque phrase a son plongement et pointe
  vers son fragment parent (fragments de ≈ 1,000 tokens). Le score d'un fragment est celui de sa
  meilleure phrase.
- **`keyword_search` n'est pas BM25.** C'est une correspondance exacte, insensible à la casse,
  calculée au moment de la requête et notée par *occurrences × longueur du mot-clé*. Il n'y a aucun
  index à construire.
- **Suivi du contexte.** Relire un fragment déjà lu renvoie une courte notification au lieu du
  texte.
- **Boucle.** De style ReAct (raisonner → un appel d'outil → observer). Elle s'arrête quand le
  modèle répond sans appeler d'outil, ou quand le budget d'étapes est épuisé (il doit alors répondre
  avec ce qu'il a).

### 7.3 Ce que montre A-RAG (et ce qu'il ne montre pas)

Sur des benchmarks de questions-réponses multi-sauts (MuSiQue, HotpotQA, 2WikiMultiHopQA,
GraphRAG-Bench), A-RAG (Full) bat le RAG naïf et les méthodes à base de graphes sur la plupart des
colonnes, surtout avec un modèle de raisonnement puissant. Avec GPT-5-mini, il atteint 74.1 %
d'LLM-accuracy sur MuSiQue contre 52.8 % pour le RAG naïf. Autres résultats :

- **La divulgation progressive est ce qui le rend économique.** A-RAG (Naive), qui n'a qu'un outil
  de plongement et pas d'extraits, consomme 4–10× plus de tokens récupérés.
- **Mise à l'échelle.** Un budget d'étapes plus grand (5 → 20) et un effort de raisonnement plus
  élevé améliorent tous deux l'exactitude. La méthode est conçue pour des modèles de raisonnement
  capables d'utiliser des outils.
- **Les modes d'échec se déplacent.** Pour le RAG naïf, environ la moitié des erreurs viennent de la
  recherche. Pour A-RAG, la plupart des erreurs deviennent des erreurs de *raisonnement* (82 % sur
  MuSiQue), souvent des confusions d'entités. Une meilleure recherche déplace le goulot
  d'étranglement ; elle ne le supprime pas.

### 7.4 Quand escalader (aperçu du Bloc 3)

La recherche agentique coûte plus de tokens et a une **latence imprévisible** (nombre d'étapes
variable). Le choix par défaut reste le pipeline fixe. On escalade quand les questions sont
**multi-sauts**, quand la première recherche est souvent insuffisante, ou quand les sources sont
hétérogènes. Il faut toujours **borner la boucle** et définir la condition d'arrêt : *« contexte
insuffisant → le dire ou escalader »*, jamais *« inventer quelque chose »*.

---

## 8. Comment ce bloc prépare le Bloc 2

| Notion de ce bloc | Devient au Bloc 2 |
|---|---|
| Fragment de référence, Pass@k, recall@k | Le banc d'évaluation (`eval_retrieval`) sur FinQA |
| Bi-encodeur dense | `retrieve_dense` avec `bge-base-en-v1.5` |
| BM25 | `retrieve_bm25` avec `ragbench.lexical.BM25` |
| RRF | `rrf_fuse` (déjà écrit et testé) |
| Encodeur croisé, deux étapes | `rerank` avec `bge-reranker-v2-m3`, top-50 → top-k |
| Contextual Retrieval | 4e configuration : fragments contextualisés par un LLM local, puis Claude |
| Le découpage casse les tableaux | Découpage naïf contre découpage respectant les tableaux, comparés directement |
| Marges denses minces sur les identifiants | Recherche de vraies requêtes FinQA où BM25 rattrape la recherche dense |

---

## 9. Écarts par rapport au plan

Le plan d'étude résumait ces sources. Leur lecture intégrale a fait apparaître ces différences :

1. **Métrique.** Le plan mentionne Pass@k sur 248 requêtes. C'est la configuration du *cookbook*
   Claude. L'*article* (S1) rapporte **1 − recall@20** sur plusieurs domaines. Même famille de
   métrique, configuration différente : les chiffres 49 % / 67 % sont des réductions du taux d'échec
   au recall@20. Les chiffres du cookbook (par ex. ~92 % de Pass@10) n'ont pas été revérifiés dans ce
   bloc ; le Bloc 3 les traitera comme des hypothèses.
2. **« 49 % » et « 67 % » sont relatifs.** Depuis un taux d'échec de base de 5.7 %, cela fait −2.8 et
   −3.8 points. C'est toujours important, mais cela compte quand on le présente à un client.
3. **Le budget de tokens d'A-RAG.** Le plan dit qu'A-RAG gagne « à budget de calcul comparable ou
   inférieur ». Le tableau des tokens de l'article montre moins de tokens récupérés que le RAG naïf
   sur 2 des 5 benchmarks (HotpotQA, 2Wiki) et un peu plus sur les 3 autres. A-RAG n'est pas non plus
   le meilleur sur toutes les colonnes : avec GPT-4o-mini, HippoRAG2 le bat sur l'LLM-accuracy de
   HotpotQA.
4. **L'outil par mots-clés d'A-RAG n'est pas BM25.** C'est une correspondance exacte pondérée par la
   longueur du mot-clé, sans index. Notre POC L2 peut tout de même utiliser BM25 derrière un outil
   `keyword_search`, mais ce sera *notre* choix de conception, pas celui d'A-RAG.
5. **S3 ne précise pas la constante de RRF.** Nous utilisons k = 60, la valeur de l'article
   original sur RRF.
6. **La démonstration « la recherche dense rate, BM25 rattrape ».** Sur notre corpus jouet de 12
   phrases, la recherche dense n'a jamais classé le mauvais *identifiant* en premier. Elle avait
   raison sur `KX-4417`, simplement avec une marge de 0.04. Les échecs nets que nous avons trouvés
   étaient une paraphrase (BM25 la rate) et un acronyme inconnu (les deux le ratent). L'affirmation
   « la recherche dense rate les termes exacts » porte donc sur des **corpus volumineux contenant des
   quasi-doublons**, et le Bloc 2 doit la démontrer sur FinQA plutôt que la supposer.
