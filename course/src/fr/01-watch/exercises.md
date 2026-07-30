[English](../../en/01-watch/exercises.md)

# Bloc 1 - Exercices

Essayez chaque question avant d'ouvrir les réponses en bas de page. Les exercices E1–E3 sont prévus
pour être faits **avec un papier et un crayon** ; vous pouvez ensuite vérifier avec `ragbench`
(extraits de code dans les réponses).

## Questions de contrôle

**Q1.** L'assistant RAG d'un client donne un chiffre faux. Nommez les deux causes possibles et,
pour chacune, une chose que vous changeriez.

**Q2.** Pourquoi ce projet évalue-t-il la recherche *sans* regarder la réponse générée ?

**Q3.** Avec un seul fragment (chunk) de référence par question, quel lien y a-t-il entre Pass@k et
recall@k ? Quand diffèrent-ils ?

**Q4.** Anthropic rapporte une réduction de 49 % des échecs de recherche. En partant d'un taux
d'échec de 5.7 %, quel est le nouveau taux d'échec ? Combien de points *absolus* cela représente-t-il ?

**Q5.** Pourquoi les moteurs de recherche dense sont-ils rapides au moment de la requête, et
qu'est-ce que cette même conception les empêche de bien faire ?

**Q6.** Dans BM25, que contrôlent $k_1$ et $b$ ? Que se passe-t-il avec $b = 0$ ?

**Q7.** La requête est `share buyback` ; le bon document dit « repurchased 2.1 million shares ».
Quel moteur le trouve, lequel ne le trouve pas, et pourquoi ?

**Q8.** Qu'est-ce qui est exactement ajouté en tête d'un fragment dans Contextual Retrieval, et à
quels index est-ce appliqué ?

**Q9.** Pourquoi Contextual Retrieval n'est-il abordable qu'avec la mise en cache du prompt ?

**Q10.** Pourquoi RRF utilise-t-il des rangs plutôt que des scores ?

**Q11.** Pourquoi ne reclasser que les N premiers candidats et pas tout le corpus ? Quel est le
risque si N est trop petit ?

**Q12.** Dans A-RAG, qu'est-ce que la « divulgation progressive », et que montre l'article quand
on s'en passe ?

## Exercices

### E1 - BM25 à la main

Corpus (déjà découpé en tokens, $N = 4$, $k_1 = 1.5$, $b = 0.75$) :

| doc | tokens | longueur |
|---|---|---|
| d0 | goodwill impairment recorded | 3 |
| d1 | revenue grew revenue grew strongly this year | 7 |
| d2 | goodwill unchanged | 2 |
| d3 | tax rate fell | 3 |

1. Calculez avgdl.
2. Calculez IDF(`goodwill`), IDF(`impairment`), IDF(`revenue`).
3. Calculez BM25(`goodwill impairment`, d0).
4. Calculez BM25(`revenue`, d1). Notez que `revenue` apparaît deux fois.
5. Qu'y a-t-il de surprenant dans la contribution de `goodwill`, et pourquoi ?

### E2 - RRF à la main

Classement dense : `A, B, C, D`. Classement BM25 : `C, A, E, B`.

1. Calculez le classement fusionné par RRF avec $k = 60$.
2. Même chose avec $k = 0$. L'ordre change-t-il ?
3. `E` n'apparaît que dans une liste, au rang 3 ; `D` dans une seule liste, au rang 4. Expliquez
   leur ordre.

### E3 - De combien de requêtes avez-vous besoin ?

Une configuration atteint Pass@5 = 80 % sur un jeu de référence de $n$ requêtes.

1. Avec l'approximation normale, donnez la demi-largeur de l'intervalle de confiance (IC) à 95 %
   pour $n = 25$ et $n = 300$.
2. Une nouvelle configuration obtient 83 %. Avec quel $n$ pouvez-vous affirmer qu'elle est
   meilleure à partir de ces seuls intervalles ? Quel meilleur test la charte prévoit-elle, et
   pourquoi est-il plus puissant ?

---

## Réponses

<details>
<summary>Q1–Q12</summary>

**Q1.** *Échec de recherche* : le fragment contenant le bon chiffre n'a pas été retrouvé. On corrige
le découpage (garder les tableaux intacts), la représentation (fragments contextualisés) ou le
classement (recherche hybride, reclasseur).
*Échec de génération* : le fragment était là, mais le modèle l'a mal lu ou a inventé un chiffre. On
corrige le prompt, le modèle, ou on ajoute après la génération un contrôle d'ancrage qui rejette les
nombres sans source.

**Q2.** Parce qu'une réponse fausse mêle deux causes. Mesurer la recherche seule (le fragment de
référence était-il dans le top-k ?) indique quelle étape corriger. Juger la recherche d'après les
réponses conduit à « améliorer le prompt » alors que le bon fragment n'a jamais atteint le modèle.

**Q3.** Ils sont égaux. Ils diffèrent quand une question a plusieurs fragments pertinents : Pass@k
compte un succès dès qu'*un* fragment est trouvé, recall@k mesure la *proportion* trouvée.

**Q4.** 5.7 × (1 − 0.49) ≈ 2.9 %. Cela fait −2.8 points absolus.

**Q5.** Les vecteurs des documents sont calculés une seule fois à l'ingestion : une requête coûte
donc un plongement plus un produit matrice-vecteur. Mais la requête et le document n'interagissent
jamais : tout le passage doit être comprimé dans un seul vecteur, si bien que les distinctions fines
(codes rares, nombres exacts) s'estompent.

**Q6.** $k_1$ contrôle la saturation de la fréquence des termes (à quelle vitesse les occurrences
répétées cessent d'ajouter du score). $b$ contrôle la normalisation par la longueur. Avec $b = 0$,
la longueur du document est ignorée : un document long et un document court ayant le même tf
obtiennent le même score.

**Q7.** La recherche dense le trouve (elle fait correspondre le sens : buyback ≈ repurchase). BM25
ne le trouve pas : « buyback » n'apparaît jamais, et sans racinisation « share » ≠ « shares », donc
chaque document obtient 0.

**Q8.** Un court contexte écrit par un LLM (≈ 50–100 tokens) qui situe le fragment dans son
document (entreprise, période, section…). Il est appliqué **à la fois** à l'index de plongements
(embeddings) et à l'index BM25.

**Q9.** Le prompt contient le **document entier** pour chaque fragment. Sans cache, un document de
8k tokens découpé en 10 fragments serait payé 10 fois. Avec le cache, le préfixe du document est
traité une fois puis réutilisé ; seule la partie « fragment » change. S1 estime le coût à
≈ $1.02 par million de tokens de document.

**Q10.** Les scores BM25 et les similarités cosinus vivent sur des échelles incompatibles, qui
dépendent de la requête. Les rangs sont comparables d'une liste à l'autre sans aucune normalisation.

**Q11.** Un encodeur croisé nécessite une passe avant par couple (requête, candidat), sans rien de
précalculé. Noter tout un corpus à chaque requête est trop lent et trop coûteux. Si N est trop
petit, le fragment de référence peut ne pas figurer parmi les candidats, et le reclasseur ne peut
pas le récupérer : **l'étape 1 borne le rappel de tout le système**.

**Q12.** Les outils de recherche renvoient de courts **extraits** ; le modèle ne lit les fragments
complets qu'à la demande. La variante qui s'en passe (A-RAG Naive, un seul outil de plongement
renvoyant des fragments complets) a consommé environ 4–10× plus de tokens récupérés que le RAG naïf.
</details>

<details>
<summary>E1 - BM25</summary>

1. avgdl = (3 + 7 + 2 + 3) / 4 = **3.75**.
2. - `goodwill` est dans 2 documents : IDF = ln((4 − 2 + 0.5)/(2 + 0.5)) = ln(1) = **0**.
   - `impairment` est dans 1 document : IDF = ln(3.5/1.5) = **0.8473**.
   - `revenue` est dans 1 document : **0.8473**.
3. Seul `impairment` contribue (l'IDF de goodwill vaut 0). Pour d0 : tf = 1, |d| = 3.
   Dénominateur : 1 + 1.5 × (1 − 0.75 + 0.75 × 3/3.75) = 1 + 1.5 × 0.85 = 2.275.
   Score = 0.8473 × 1 × 2.5 / 2.275 = **0.9311**.
4. d1 : tf = 2, |d| = 7. Dénominateur : 2 + 1.5 × (0.25 + 0.75 × 7/3.75) = 2 + 1.5 × 1.65 = 4.475.
   Score = 0.8473 × 2 × 2.5 / 4.475 = **0.9467**. Deux occurrences donnent à peine plus qu'une seule
   dans un document plus court : la saturation **et** la normalisation par la longueur sont à
   l'œuvre.
5. `goodwill` apparaît dans exactement la moitié des documents, donc son IDF vaut **exactement
   zéro** : il est traité comme non informatif et ne contribue en rien, alors qu'il est dans la
   requête et dans d0. Sur un vrai corpus de milliers de fragments, il serait rare et très
   informatif. L'IDF dépend du corpus, pas du mot.

Vérification :

```python
from ragbench.lexical import BM25, tokenize
docs = ["goodwill impairment recorded", "revenue grew revenue grew strongly this year",
        "goodwill unchanged", "tax rate fell"]
bm25 = BM25([tokenize(d) for d in docs])
print(bm25.get_scores(tokenize("goodwill impairment")))  # [0.9311, 0, 0, 0]
print(bm25.get_scores(["revenue"]))                       # [0, 0.9467, 0, 0]
```
</details>

<details>
<summary>E2 - RRF</summary>

1. $k = 60$ :
   - A : 1/61 + 1/62 = 0.03252
   - C : 1/63 + 1/61 = 0.03227
   - B : 1/62 + 1/64 = 0.03175
   - E : 1/63 = 0.01587
   - D : 1/64 = 0.01563

   Ordre : **A, C, B, E, D**.
2. $k = 0$ : A = 1 + 1/2 = 1.5, C = 1/3 + 1 = 1.333, B = 1/2 + 1/4 = 0.75, E = 1/3 = 0.333,
   D = 1/4 = 0.25. **Même ordre** ici, mais les écarts sont bien plus grands : avec $k = 0$, une
   seule première place pèse autant qu'une deuxième et une troisième place réunies. Les classements
   *peuvent* s'inverser selon k quand un document est premier dans une liste et absent de l'autre.
3. Chacun n'apparaît que dans une liste, il reçoit donc une seule contribution. Le rang de E (3) est
   meilleur que celui de D (4).

```python
from ragbench.fusion import rrf_fuse
rrf_fuse([["A", "B", "C", "D"], ["C", "A", "E", "B"]], k=60)
```
</details>

<details>
<summary>E3 - Taille d'échantillon</summary>

1. Erreur type = √(p(1 − p)/n).
   - n = 25 : √(0.8 × 0.2 / 25) = 0.080 → demi-largeur 1.96 × 0.080 ≈ **±15.7 points**.
   - n = 300 : √(0.16/300) = 0.0231 → **±4.5 points**.
2. Avec n = 25, 80 % [64, 96] et 83 % [68, 98] se recouvrent presque entièrement : aucune
   affirmation possible. Même avec n = 300 ([75.5, 84.5] contre [78.7, 87.3]), les intervalles se
   recouvrent. Comparer deux intervalles indépendants est très conservateur. La charte prévoit un
   **test apparié** (par ex. McNemar, ou un bootstrap apparié) sur les *mêmes* requêtes. Les deux
   configurations affrontent exactement la même difficulté, donc seules comptent les requêtes où
   elles sont *en désaccord*, ce qui élimine l'essentiel du bruit. C'est pourquoi le jeu de
   référence contient ~300 requêtes dérivées automatiquement en plus des 25 auditées à la main.
</details>
