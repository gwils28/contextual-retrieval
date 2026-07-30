[English](../../en/02-retrieval-bench/exercises.md)

# Bloc 2 - Exercices

Essayez chaque question avant d'ouvrir les réponses en bas de page. E1–E3 se font **sur papier** ; E4–E5
utilisent `ragbench` et les fichiers de [`results/`](/blocks/02-retrieval-bench/results/).

## Questions de contrôle

**Q1.** Pourquoi le protocole est-il figé *avant* le premier résultat ? Donnez un choix concret de ce bloc
qui aurait pu sinon être ajusté au résultat.

**Q2.** FinQA a été construit pour la question-réponse. Citez deux propriétés qui le rendent peu commode comme
benchmark de recherche, et la façon dont le protocole traite chacune.

**Q3.** Pourquoi le jeu de référence est-il défini au niveau du *fait* et non au niveau du fragment (chunk) ?

**Q4.** Une question a besoin de deux nombres. Pourquoi `pass_all@k` est-il la métrique principale plutôt que
`pass_any@k` ?

**Q5.** Le découpage naïf paraît meilleur que le découpage conscient des tableaux à k égal. Pourquoi cette comparaison est-elle inéquitable,
et qu'utilise le protocole à la place ?

**Q6.** Deux configs ont des intervalles à 95 % de [0.818, 0.860] et [0.846, 0.884]. Ils se chevauchent. La
différence peut-elle quand même être significative ? Pourquoi ?

**Q7.** Dans un test de McNemar, pourquoi les requêtes que les deux systèmes résolvent n'apportent-elles aucune information ?

**Q8.** Les fragments contextualisés et le reclasseur (reranker) donnent des gains similaires. Pourquoi leurs coûts sont-ils si différents ?

**Q9.** Pourquoi la contextualisation aide-t-elle davantage la recherche *dense* que BM25 ?

**Q10.** Le filtre entreprise apporte +9.5 points gratuitement. Quand ne *pouvez*-vous pas l'utiliser en production ?

**Q11.** Avec le découpage conscient des tableaux, `pass_any@10` vaut 0.958 mais `pass_all@10` vaut 0.811. Que vous apprend cet écart,
et qu'essaieriez-vous ensuite ?

**Q12.** Pourquoi la taxonomie des modes d'échec est-elle étiquetée « exploratoire », et que ne devez-vous *pas* en faire ?

## Exercices

### E1 - McNemar à la main

En passant de `hybrid` à `hybrid_rerank` sur 20 requêtes, vous observez `a_only` = 1 et `b_only` = 7.

1. Sous H0, quelle est la loi de `b_only` ?
2. Calculez la p-valeur exacte bilatérale.
3. Le gain est-il significatif à α = 0.05 ?

### E2 - Holm à la main

Quatre tests appariés donnent p = 0.001, 0.030, 0.012, 0.040. Appliquez Holm à α = 0.05. Lesquels sont
significatifs ? Comparez avec Bonferroni.

### E3 - Budget de tokens

Un classement renvoie des fragments de longueurs 180, 175, 190, 160, 170 tokens ; les faits de référence sont dans les fragments 2
et 5 (indexés à partir de 1). Budget : 700 tokens.

1. Quels fragments tiennent dans le budget ?
2. Que vaut `pass_all@700tok` ? Et `pass_all@5` ?
3. Même question avec des fragments conscients des tableaux de longueurs 40, 45, 50, … (+5 à chaque fois), référence dans les fragments 3 et
   12. Quel découpage gagne à budget égal ? À k = 5 égal ?

### E4 - Lire les résultats

À l'aide de [`results/summary.csv`](/blocks/02-retrieval-bench/results/summary.csv) :

1. Quelle config a le meilleur `pass_all@10` rapporté à la latence ? Est-ce celle que vous livreriez ?
2. Trouvez le réglage `company_filter` pour `hybrid_rerank` (naïf). Comparez avec
   `contextual_hybrid_rerank` dans le réglage principal. Qu'en concluez-vous ?

### E5 - Examiner un rattrapage

Chargez [`results/bm25_rescues.csv`](/blocks/02-retrieval-bench/results/bm25_rescues.csv) et choisissez une question naïve / réglage principal. À l'aide de
`ragbench.b2.load_bench()` et de `per_query_plain.parquet`, affichez le fragment de référence et le top-1 de la recherche dense.
Quels tokens de la question apparaissent dans le fragment de référence mais pas dans le top-1 dense ?

---

## Réponses

**A1.** Sinon, les choix de métriques dérivent vers l'histoire que vous attendiez. Exemples : les valeurs de k, le
choix entre `pass_all` et `pass_any`, la taille de fenêtre, la profondeur du reclasseur, les comparaisons
testées. Les amendements A1–A3 ont tous été faits avant qu'aucune métrique ne soit lue, et consignés.

**A2.** (a) Des pages, pas des rapports : nous regroupons les 380 pages de test, ce qui crée aussi des quasi-doublons
(même entreprise, plusieurs années). (b) Les questions nomment rarement l'entreprise (7.6 %) : le réglage principal
préfixe le nom de l'entreprise ; `raw_question` et `company_filter` encadrent l'effet. (Aussi : pas
d'étiquettes de recherche au niveau du fragment → mettre `gold_inds` en correspondance avec les fragments.)

**A3.** Le fragment qui contient un fait dépend du découpage. Définir la référence au niveau du fait et
la mettre en correspondance pour chaque stratégie évalue les deux découpages sur les mêmes preuves, et résiste à tout
nouveau découpage.

**A4.** Avec un seul des deux nombres, le calcul échoue. `pass_any` compterait cela comme un
succès et surestimerait la qualité de la recherche.

**A5.** Les fragments naïfs sont ~2× plus longs et contiennent souvent plusieurs faits de référence, donc à k égal ils envoient
plus de tokens et ont besoin de moins de succès. Le protocole ajoute `pass_all` à **budget de tokens** fixe (1,000
et 2,000 tokens), qui est aussi la vraie contrainte (fenêtre de contexte, coût).

**A6.** Oui. Des intervalles qui se chevauchent n'impliquent pas « aucune différence » : les intervalles ignorent que les deux
systèmes tournent sur les *mêmes* requêtes. Un test apparié retire la difficulté commune des requêtes et est
bien plus sensible.

**A7.** Elles sont résolues par les deux (ou échouées par les deux) quel que soit le meilleur système : elles ne permettent pas de
départager les systèmes. Seules les requêtes discordantes apportent des preuves sur la différence.

**A8.** Le contexte est calculé **une fois par fragment à l'ingestion** (≈ 1.5 heure-GPU ici, puis mis en cache) ;
le temps de requête est inchangé. Le reclasseur fait tourner un encodeur croisé sur 50 paires (requête, fragment) **pour chaque
requête** (≈ 350–450 ms).

**A9.** Une ligne de tableau comme `2015 | revenue: 1,234` ne contient aucun mot sur l'entreprise, le tableau ou le sujet : son plongement (embedding)
est proche de milliers de lignes similaires. Le contexte ajoute exactement ces mots. BM25 trouvait déjà les
tokens exacts dont il disposait ; le contexte l'aide aussi (+13.9 points avec le découpage naïf), mais la recherche dense gagne davantage (+17.9).

**A10.** Quand la question ne nomme pas l'entité (« lequel de nos clients… », comparaisons entre
entreprises), quand l'extraction de l'entité se trompe, ou quand les métadonnées manquent ou ne sont pas fiables (ici,
l'année du dossier FinQA n'est pas l'exercice fiscal).

**A11.** La bonne page est presque toujours atteinte, mais toutes les lignes de référence n'entrent pas dans le top 10. Le
problème est la granularité, pas la localisation. Ensuite : des fragments de tableau plus grossiers (un par tableau, groupes de
lignes avec l'en-tête) ou la recherche small-to-big (rechercher une ligne, renvoyer tout son tableau).

**A12.** Elle a été définie après avoir vu les résultats. On peut s'en servir pour *décrire* les échecs,
pas pour classer des configurations ni pour revendiquer un gain. Un classement doit utiliser une métrique pré-enregistrée.

**E1.**
1. `b_only` ~ Binomiale(8, 0.5).
2. P(X ≥ 7) = (C(8,7) + C(8,8)) / 2⁸ = 9 / 256 ≈ 0.035 ; p bilatérale = 2 × 0.035 ≈ 0.070.
3. Non : p ≈ 0.07 > 0.05. Sept victoires contre une semblent convaincantes, mais 8 requêtes discordantes, c'est trop peu.
   Vérification : `from ragbench.evaluation import mcnemar_exact`.

**E2.** Triées : 0.001, 0.012, 0.030, 0.040. Holm : 0.001 × 4 = 0.004 ; 0.012 × 3 = 0.036 ;
0.030 × 2 = 0.060 ; 0.040 × 1 = 0.040 → monotone : 0.060. Significatives : les deux premières (0.001,
0.012). Bonferroni (× 4) : 0.004, 0.048, 0.120, 0.160 → les deux mêmes ici, mais les valeurs ajustées de Holm ne sont
jamais plus grandes. Vérification : `from ragbench.evaluation import holm`.

**E3.**
1. 180 + 175 + 190 = 545 ; + 160 = 705 > 700 → les fragments 1–3 tiennent.
2. `pass_all@700tok` = 0 (le fragment 5 est exclu). `pass_all@5` = 1.
3. Les longueurs 40, 45, …, 95 des fragments 1–12 totalisent 810 > 700 ; les fragments 1–11 totalisent 715 > 700 ; les fragments
   1–10 totalisent 625 → les fragments 1–10 tiennent, le fragment 12 non : `pass_all@700tok` = 0. À k = 5, c'est 0
   aussi. Les deux échouent à 700 tokens ; à k = 5, le découpage naïf « gagne » uniquement parce que chacun de ses fragments est 3–4×
   plus long. C'est le piège du k égal.

**E4.**
1. `contextual_hybrid` (0.892 à 9 ms) avec le découpage naïf. Le livrer tel quel ou ajouter le reclasseur
   (+5.2 points, ~440 ms) dépend du budget de latence ; notez que ce gain précis ne faisait pas
   partie des tests pré-enregistrés.
2. `company_filter` / `hybrid_rerank` / naïf : 0.935. Principal / `contextual_hybrid_rerank` : 0.944.
   Le contexte dans les fragments atteint le niveau du filtre sans avoir besoin d'extraire l'entité ; avec
   les deux, 0.970.

**E5.** Question ouverte. Sur l'exemple Adobe du cours, le fragment de référence contient « tax positions »,
« ending balance », « 2008 » et « fin 48 » ; le top-1 dense (un tableau de restructuration) non.
