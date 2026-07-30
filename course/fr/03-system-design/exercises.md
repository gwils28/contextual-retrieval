[English](../../en/03-system-design/exercises.md)

# Bloc 3 - Exercices

Essayez chaque question avant d'ouvrir les réponses en bas de page. E1–E3 se font **sur papier** ; E4–E5
utilisent `ragbench` et les fichiers de [`results/evaluation/`](/blocks/03-system-design/results/evaluation/).

## Questions de contrôle

**Q1.** Pourquoi la recherche est-elle évaluée sur les fragments (chunks) transmis au générateur, et
jamais sur la réponse ? Que perdriez-vous en ne rapportant que l'exactitude de bout en bout ?

**Q2.** L'agent part du top-10 du pipeline fixe et ne peut qu'ajouter des preuves. Pourquoi ce choix
de conception est-il important pour interpréter une perte de l'agent face au pipeline fixe ?

**Q3.** Pourquoi le générateur écrit-il un programme plutôt que le nombre final ?

**Q4.** Le taux de réponses fausses de l'agent (0.31) est inférieur à celui du pipeline fixe (0.40).
L'agent est-il le système le plus sûr ? Pourquoi ?

**Q5.** Fixe contre agentique : −10 points, Holm p = 0.38. Rédigez la conclusion correcte en une
phrase, et une conclusion incorrecte que l'on écrit souvent.

**Q6.** Si aucun écart n'est significatif, sur quelle base l'ADR peut-il tout de même choisir le
pipeline fixe ?

**Q7.** Quelle propriété un signal d'escalade doit-il avoir pour qu'une cascade soit utile ? Quel
chiffre de ce bloc montre que le contrôle d'ancrage ne l'a pas ?

**Q8.** En développement, l'agent perdait déjà à cause de sa règle d'arrêt. Pourquoi la règle n'a-t-elle
pas été modifiée avant l'exécution d'évaluation ?

**Q9.** Pourquoi l'oracle est-il utile alors qu'il ne peut pas être déployé ?

**Q10.** Donnez deux raisons pour lesquelles FinQA peut favoriser le pipeline fixe par rapport à un agent.

## Exercices

**E1 - Table de diagnostic (sur papier).** Un système répond à 100 questions. Tous les fragments de
référence sont dans le contexte pour 90 d'entre elles ; il répond juste à 40 de ces 90 et à 2 des 10
autres. Remplissez la table de diagnostic 2×2. Où doit porter le prochain effort d'ingénierie ?

**E2 - McNemar à la main.** Deux systèmes sur les mêmes 100 questions : tous deux justes sur 20, seul A
juste sur 9, seul B juste sur 2, tous deux faux sur le reste. (a) Quelles questions apportent de
l'information ? (b) Sous l'hypothèse « aucune différence », quelle loi suit le nombre de victoires de
B seul ? (c) Calculez la p-valeur exacte bilatérale, puis sa valeur ajustée par Holm si c'est la plus
petite de 6 p-valeurs.

**E3 - Arithmétique de la cascade.** Le pipeline fixe coûte 1 appel au LLM par question ; l'agent en
coûte 6 de plus. Une cascade escalade une part *e* des questions. (a) Nombre moyen d'appels au LLM en
fonction de *e*. (b) Avec *e* = 0.65, comparez au 5.1 mesuré dans ce bloc. (c) Pour quelle valeur de
*e* la cascade coûte-t-elle la moitié de l'exécution systématique de l'agent (7 appels : le pipeline
fixe n'est pas exécuté d'abord) ?

**E4 - Le signal vaut-il quelque chose ? (code).** À partir de `results/evaluation/fixed.jsonl`,
calculez l'exactitude du pipeline fixe sur les questions auxquelles il a répondu, découpée selon
`grounded`. Faites ensuite de même avec un signal de votre choix : `context_tokens` au-dessus ou
au-dessous de sa médiane. L'un des deux sépare-t-il les réponses justes des fausses ? (Exploratoire :
c'est une analyse, pas un nouveau résultat du bloc.)

**E5 - Le piège de la tolérance (code).** Avec `ragbench.program.answers_match`, trouvez une valeur
prédite qui s'écarte de 3 % d'une réponse de référence de 0.012 et qui correspond quand même, et une
qui s'écarte de 3 % d'une référence de 120 et ne correspond pas. Expliquez la différence à partir de
la règle.

---

## Réponses

**Q1.** Mélanger les étapes masque l'origine des échecs. Une exactitude de 0.28 peut venir de ratés de
la recherche ou d'un lecteur qui lit mal un bon contexte ; le remède est opposé dans chaque cas. Ici,
le découpage montre 67 échecs de génération contre 5 échecs de recherche pour le pipeline fixe : une
meilleure recherche n'aiderait pas.

**Q2.** Comme l'agent ne part jamais de moins que le pipeline fixe, une perte ne peut pas être imputée
à un moins bon départ. Elle vient forcément de la boucle elle-même : la règle d'arrêt, le contexte
supplémentaire, ou les deux.

**Q3.** Les LLM, surtout les petits, sont peu fiables en arithmétique. Un programme est exécuté
exactement par du code ; le LLM n'a qu'à choisir les nombres et les opérations. Cela rend aussi chaque
nombre vérifiable (une citation par argument).

**Q4.** Non. Il refuse 33 % des questions ; moins de réponses fausses viennent du fait de répondre
moins, pas de répondre mieux. Son exactitude est plus basse (0.18 contre 0.28). La sûreté exige peu de
réponses fausses *à un taux de réponse utile*, et une règle d'abstention testée sur les données de
développement.

**Q5.** Correcte : « Une différence entre le pipeline fixe et l'agent n'est pas montrée sur 100
questions (Holm p = 0.38). » Incorrecte : « Le pipeline fixe et l'agent ont les mêmes performances »
ou « le pipeline fixe est significativement meilleur ».

**Q6.** La charge de la preuve : l'agent coûte 7.6× plus cher par question et 2.7× plus de latence. Une
option plus coûteuse doit montrer un gain pour être adoptée ; ce n'est pas le cas.

**Q7.** Il doit séparer les réponses justes des fausses : se déclencher surtout sur les fausses. Le
pipeline fixe est juste sur 0.31 des réponses ancrées et 0.28 des non ancrées : le contrôle les sépare
à peine, et se déclenche sur la moitié des réponses.

**Q8.** Modifier une règle figée après avoir vu les résultats ajuste le protocole au résultat ;
l'évaluation ne testerait alors plus une conception fixée à l'avance. Le problème est rapporté à la
place, et l'ADR le cite comme raison de réexaminer la décision.

**Q9.** Il mesure le générateur seul, avec une recherche parfaite. Il donne le plafond du lecteur (0.44
ici) et l'écart qu'un meilleur contexte pourrait encore apporter (0.28 → 0.44).

**Q10.** Les questions demandent un ou deux faits d'une seule page, et la recherche fixe les trouve déjà
tous pour 94 % des questions : il reste peu de chose à trouver pour un agent. Les agents sont conçus
pour une recherche ouverte, en plusieurs sauts, sur plusieurs documents.

**E1.**

| | juste | faux |
|---|---|---|
| toute la référence dans le contexte (90) | 40 | 50 |
| référence manquante (10) | 2 | 8 |

50 échecs de génération contre 8 échecs de recherche : travaillez sur le lecteur (modèle, contexte, format).

**E2.** (a) Seulement les 11 questions discordantes (9 pour A seul, 2 pour B seul). (b) Binomiale(11, 0.5).
(c) P(X ≤ 2) = (1 + 11 + 55) / 2048 = 67 / 2048 ≈ 0.0327 ; p bilatérale ≈ 0.065. Holm, plus petite des
6 : 6 × 0.065 ≈ 0.39, non significatif. (C'est la comparaison fixe contre cascade du bloc.)

**E3.** (a) 1 + 6*e*. (b) 1 + 6 × 0.65 = 4.9, proche du 5.1 mesuré (la moyenne réelle de l'agent,
6.3 appels en comptant sa réponse finale, diffère un peu de 6). (c) 1 + 6*e* = 3.5 → *e* ≈ 0.42.

**E4.** Esquisse :

```python
import pandas as pd
df = pd.read_json("results/evaluation/fixed.jsonl", lines=True)
ans = df[df.status == "answer"]
print(ans.groupby("grounded").correct.agg(["size", "mean"]))
ans = ans.assign(long=ans.context_tokens > ans.context_tokens.median())
print(ans.groupby("long").correct.agg(["size", "mean"]))
```

Ancrées : 45 à 0.31, non ancrées : 50 à 0.28 (comme dans `exploratory.csv`). Un signal utile
montrerait un grand écart ; vérifiez de la même façon votre découpage par longueur de contexte. Quoi
que vous trouviez, ce signal a été choisi après avoir vu les données : il faudrait de nouvelles
questions de développement pour s'y fier.

**E5.** `answers_match(0.01164, "0.012")` vaut True (|diff| = 0.00036 ≤ 0.005) ;
`answers_match(116.4, "120")` vaut False (|diff| = 3.6 > 0.005 × 120 = 0.6). Sous 1, la tolérance
`0.005 · max(|gold|, 1)` est un 0.005 fixe en valeur absolue, c'est-à-dire une grande erreur relative
sur les petites valeurs ; au-dessus de 1, c'est une véritable tolérance relative de 0.5 %.
