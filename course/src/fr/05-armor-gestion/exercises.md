[English](../../en/05-armor-gestion/exercises.md)

# L2 - Exercices

Essayez chaque question avant d'ouvrir les réponses en bas de page. Les chiffres viennent de
[`results/evaluation/`](/deliverable-2-armor-gestion/results/evaluation/) (`make l2`).

## Questions de contrôle

**Q1.** Le client demande « zéro chiffre non sourcé ». Expliquez pourquoi un système peut satisfaire
cette exigence et servir quand même des chiffres faux. Donnez le chiffre de L2 qui le montre.

**Q2.** Pourquoi le protocole calcule-t-il les quatre variantes du garde-fou à partir d'une seule
passe de génération plutôt que de quatre exécutions ? Donnez deux raisons.

**Q3.** La re-citation change l'identifiant de fragment (chunk) d'un opérande, jamais sa valeur.
Pourquoi peut-on le faire sans interroger le modèle ? Dans quel cas ce serait risqué ?

**Q4.** Avec qwen, `gate_recite` a une exactitude d'exécution inférieure de 3 points à celle de
`fixed`. Quelles sont ces 3 questions, et la barrière devrait-elle les servir ?

**Q5.** Les prompts n'ont pas été réajustés pour Claude. Qu'apporte ce choix, et que coûte-t-il
dans l'interprétation des chiffres du modèle API ?

**Q6.** Pourquoi l'adaptateur Claude utilise-t-il la mise en cache du prompt pour la boucle d'agent
mais pas pour le pipeline fixe ?

**Q7.** La version v3 du prompt de régénération a servi neuf réponses de plus sur les questions de
développement, et l'exactitude d'exécution n'a pas bougé. Expliquez, et dites pourquoi cela plaide
contre la régénération en finance.

**Q8.** Dans l'étude B, l'agent sonnet fait 0.09 appel d'outil par question ; l'agent qwen du
bloc 3 en faisait 4.9. Aucun des deux ne montre de gain par rapport au pipeline fixe. Ces deux
résultats « sans gain » s'expliquent-ils de la même façon ?

## Exercices

**E1 (à la main).** Un contexte comporte deux fragments : le fragment 1 « Net revenue was $ 1,250
million in 2018 and $ 1,100 million in 2017. » et le fragment 2 « Headcount grew 4 % in 2018. ». Le
modèle répond `subtract(1250, 1100)` en citant le fragment 2 pour 1250 et le fragment 1 pour 1100,
puis `divide(#0, 1100)` et `multiply(#1, 100)` avec `100` cité au fragment 0. Appliquez les étapes 1
et 2. La réponse est-elle ancrée après re-citation ? Que dirait la v1 du retour de régénération ?

**E2 (code).** Avec `ragbench.guardrail`, reproduisez E1 : construisez la réponse JSON, appelez
`recite` et `problems`, et vérifiez avec `generation.is_grounded`.

**E3 (lecture des résultats).** À partir de `summary.csv`, calculez pour qwen le nombre de réponses
servies par `gate_refuse` et par `gate_recite`, puis la part des refus de la barrière que la
re-citation récupère.

**E4 (coût).** Le client prévoit 5,000 questions par mois. Avec le coût mesuré pour 1,000
questions, comparez le coût mensuel de génération de `gate_recite` avec sonnet et celui du système
agentique. Dites ensuite quel chiffre compte davantage pour le client que cette facture.

**E5 (conception).** Proposez un signal, calculable sans la réponse de référence, qui pourrait
signaler les réponses sourcées mais fausses. Dites comment vous le testeriez sans biaiser
l'évaluation.

---

## Réponses

**A1.** La barrière vérifie la provenance (le nombre est écrit dans le fragment cité), pas
l'exactitude (le programme calcule la valeur de référence). Une réponse peut utiliser de vrais
nombres issus des documents et pourtant choisir les mauvais ou mal les combiner. Avec sonnet
derrière la barrière, 0 chiffre non sourcé est servi et le taux de réponses fausses reste de
0.19-0.20.

**A2.** (1) La comparaison est appariée : chaque variante voit exactement les mêmes premières
réponses, les différences viennent donc de la barrière seule, et non d'un autre échantillon des
sorties du modèle (l'API n'est pas déterministe). (2) Le coût : une passe de génération et au plus
une régénération par question, au lieu de quatre exécutions complètes.

**A3.** La valeur est inchangée et l'on vérifie qu'elle est bien écrite dans le nouveau fragment ;
le seul changement porte sur un pointeur que le modèle s'est trompé à donner. Ce serait risqué si
le même nombre apparaissait dans plusieurs fragments avec des sens différents (par exemple 120 comme
chiffre d'affaires 2017 et 120 comme effectif) : le premier fragment qui le contient n'est peut-être
pas celui qu'utilisait le modèle. Le POC prend le premier fragment dans l'ordre du contexte, et la
localisation de la citation rend ce choix visible pour l'analyste.

**A4.** Trois réponses avec la bonne valeur mais dont le nombre ne figure dans aucun fragment du
contexte (le modèle le connaissait ou l'a reconstruit). La barrière les refuse, et elle a raison :
un bon chiffre sans source est exactement ce que le client interdit, parce que l'analyste ne peut
pas le vérifier.

**A5.** Ce choix isole le générateur : l'écart de 38 points ne peut pas venir d'un travail sur les
prompts fait pour un seul modèle. Le coût : les chiffres du modèle API sont une borne inférieure ;
un prompt écrit pour lui pourrait faire mieux.

**A6.** La mise en cache est rentable quand le même préfixe est relu peu après. Dans la boucle
d'agent, chaque tour renvoie toute la conversation, le préfixe en cache est donc relu à chaque tour.
Dans le pipeline fixe, chaque question est un seul appel avec ses propres fragments : une écriture
en cache coûterait 25 % de plus en entrée et ne serait jamais relue.

**A7.** La v3 a amené qwen à abandonner le `100` littéral, si bien que des réponses que la barrière
refusait sont devenues sourcées et ont été servies, mais elles étaient fausses : la barrière
refusait des réponses fausses. Transformer un refus en réponse fausse échange une issue peu coûteuse
(un analyste fait la recherche) contre l'issue coûteuse (un chiffre faux dans une réponse au
client).

**A8.** Non. L'agent qwen cherchait beaucoup et perdait des réponses à cause de sa règle d'arrêt
(29 budgets épuisés, puis `insufficient_context`). L'agent sonnet cherche à peine : il juge le
top-10 fixe suffisant, ce qui est vrai pour 94 % des questions. Même conclusion, mécanisme
différent.

**A9 (E1).** L'étape 1 échoue : 1250 n'est pas dans le fragment 2, et 100 ne cite aucun fragment.
L'étape 2 déplace 1250 vers le fragment 1 (il y est écrit) ; 100 n'est dans aucun fragment, il reste
donc tel quel. La réponse n'est toujours pas ancrée. Retour v1 : `- 100 cites no chunk`. (Le prompt
demande de s'arrêter à la division : la réponse est le ratio, 0.136 ; écrire `const_100` serait
aussi ancré.)

**A10 (E2).**

```python
import json
from ragbench import generation as G, guardrail as GR

texts = ["Net revenue was $ 1,250 million in 2018 and $ 1,100 million in 2017.",
         "Headcount grew 4 % in 2018."]
raw = json.dumps({"status": "answer", "steps": [
    {"op": "subtract", "arg1": "1250", "arg1_chunk": 2, "arg2": "1100", "arg2_chunk": 1},
    {"op": "divide", "arg1": "#0", "arg1_chunk": 0, "arg2": "1100", "arg2_chunk": 1},
    {"op": "multiply", "arg1": "#1", "arg1_chunk": 0, "arg2": "100", "arg2_chunk": 0}]})
recited, changed = GR.recite(raw, texts)
print(changed, GR.problems(recited, texts), G.is_grounded(G.parse_answer(recited), texts))
# 1 ['- 100 cites no chunk'] False
```

**A11 (E3).** `gate_refuse` sert 49 réponses, `gate_recite` 83. La barrière simple refuse 47 réponses ;
34 reviennent grâce à la re-citation : 34 / 47 = 72 %.

**A12 (E4).** 5,000 questions : `gate_recite` avec sonnet 5 × 13.90 = 69.5 USD par mois ; agentique
5 × 26.20 = 131 USD, sans gain montré. Ce qui compte davantage : le temps que les analystes passent
à repérer les ~19 % de réponses sourcées mais fausses, et le temps gagné sur les autres (l'objectif
de -40 %).

**A13 (E5).** Exemples : le programme utilise un opérande issu d'un fragment portant sur une autre
entreprise ou une autre année que la question ; le score du reclasseur (reranker) pour le fragment
cité est faible ; deux générations sont en désaccord. Testez-le uniquement sur les questions de
développement (sépare-t-il les réponses justes des fausses ?), figez le seuil, puis mesurez-le une
seule fois sur les questions d'évaluation. La cascade du bloc 3 a montré qu'un signal qui semble
raisonnable peut ne rien séparer du tout.
