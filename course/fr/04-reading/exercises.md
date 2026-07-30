[English](../../en/04-reading/exercises.md)

# Bloc 4 - Exercices

Essayez chaque question avant d'ouvrir les réponses en bas de page. E1 à E3 se font **sur papier** ;
E4 utilise `ragbench` et [`results/process_metrics.csv`](/blocks/04-reading/results/process_metrics.csv).

## Questions de contrôle

**Q1.** Citez les cinq paradigmes de RAG de la revue (état de l'art), et dites auquel appartient
notre pipeline fixe.

**Q2.** Un collègue appelle « RAG naïf » un pipeline qui calcule les embeddings des fragments
(chunks) et prend les 5 premiers. Est-ce du RAG naïf au sens de la revue ? Pourquoi est-ce
important ?

**Q3.** Quelle est la différence entre un *workflow* et un *agent* ? Classez la cascade du Bloc 3
et la boucle du Bloc 3.

**Q4.** Quels sont les deux patrons agentiques que la revue juge moins prévisibles, et pourquoi
est-ce important pour une banque ?

**Q5.** Notre vérification d'ancrage évalue chaque réponse. Est-ce de la *réflexion* ? Qu'est-ce
qui la transformerait en boucle évaluateur-optimiseur ?

**Q6.** Pourquoi notre agent du Bloc 3 entre-t-il mal dans la case « routeur mono-agent » de la
revue ?

**Q7.** Adaptive-RAG et notre cascade font tous deux du routage. Sur quoi routent-ils, et à quel
moment ?

**Q8.** La leçon 10.3 dit que la recherche reste le principal goulot d'étranglement. Donnez le
chiffre du Bloc 3 qui la contredit ici, et expliquez pourquoi la leçon reste utile.

**Q9.** Que révèle l'évaluation du processus sur l'agent du Bloc 3 que son exactitude (0.18) ne
montrait pas ?

**Q10.** Donnez deux raisons de ne pas choisir une architecture à partir de la seule Table 3 de la
revue.

## Exercices

**E1 - Nommer l'architecture (sur papier).** Pour chaque conception, donnez la case de la revue la
plus proche et le ou les patrons de workflow :
(a) un classifieur envoie les questions portant sur des chiffres à un moteur Text-to-SQL et le
reste à la recherche vectorielle ; (b) un modèle rédige une réponse, un second modèle note ses
citations, et le brouillon est révisé jusqu'à ce que la note soit suffisante ou que 3 tours aient
été utilisés ; (c) un agent de niveau supérieur découpe « comparer les marges 2023 de cinq
concurrents » en cinq sous-questions traitées par cinq agents de recherche, puis fusionne.

**E2 - Ajouter la dimension manquante.** Rédigez la ligne *autonomie* de la Table 3 pour nos trois
systèmes du Bloc 3 : qui décide de l'étape suivante, et qu'est-ce qui la borne ?

**E3 - Corriger le processus, sur papier.** À partir des métriques de processus (97 % des
`chunk_read` relisent le top-10 initial ; 77 % des recherches font apparaître un nouveau candidat),
proposez deux modifications de la couche d'outils ou du prompt. Pour chacune, dites ce que vous
mesureriez sur les questions de *développement* pour l'accepter, et pourquoi il ne faut pas
l'essayer sur les questions d'évaluation.

**E4 - Métriques de processus sur une autre exécution (code).** Appliquez
`ragbench.b4.process_metrics` aux traces de développement de
`blocks/03-system-design/results/development/history/` (prompts d'agent v1 et v2). La v2 (« most
questions need no tool », la plupart des questions ne demandent aucun outil) a-t-elle changé la
part des lectures vides ? Comparez avec la conclusion du journal de développement (la v2 relisait
encore plus).

---

## Réponses

**Q1.** Naïf, avancé, modulaire, sur graphe, agentique. Le système fixe relève du **RAG
modulaire** : recherche hybride BM25 + dense, fusion RRF, un reclasseur, des fragments contextuels,
autant de composants interchangeables.

**Q2.** Non : pour la revue, le RAG naïf utilise une recherche par *mots-clés* (TF-IDF, BM25) ; la
recherche dense relève déjà du « RAG avancé ». C'est important parce que deux personnes peuvent
s'accorder sur « naïf » tout en décrivant des systèmes différents ; définissez toujours le terme.

**Q3.** Un workflow suit des chemins de code écrits à l'avance ; un agent décide de son propre
chemin à l'exécution. La cascade est un workflow (routage par une règle codée) ; la boucle est un
agent (le modèle choisit les outils et le moment de s'arrêter).

**Q4.** La planification et la collaboration multi-agents. Une banque a besoin d'un comportement
prévisible et auditable ; les patrons moins prévisibles sont plus difficiles à tester, à expliquer
à un régulateur et à borner en coût.

**Q5.** Non : la réflexion signifie que l'agent critique *et révise*. Notre vérification se
contente de signaler. Renvoyer son verdict au générateur (« operand 5735 is not in chunk 2, fix
the citation ») et régénérer, dans une limite de tours, en ferait une boucle
évaluateur-optimiseur.

**Q6.** Le routeur de la revue choisit entre des *sources* (SQL, base vectorielle, web). Le nôtre
cherche dans un seul corpus et choisit une *granularité* (extraits de recherche, un fragment, une
page entière) : ce sont les interfaces de récupération hiérarchiques d'A-RAG, pour lesquelles la
taxonomie n'a pas de case.

**Q7.** Adaptive-RAG route **avant** la recherche, selon la *complexité* prédite de la requête.
Notre cascade route **après** la réponse fixe, selon des signaux de *confiance* (refus, ancrage,
score du reclasseur).

**Q8.** Le système fixe avait tous les fragments de référence pour 94 questions sur 100 et en a
raté 67 (oracle : 0.44). La leçon reste utile comme *ordre* : corriger d'abord la recherche (c'est
ce qu'a fait le Bloc 2), puis mesurer à nouveau, car le goulot se déplace.

**Q9.** *Pourquoi* il perd : il relit des fragments déjà présents dans son prompt (97 % des
`chunk_read`), 81 % des lectures n'apportent rien, et le budget s'épuise en relectures, alors que
ses recherches trouvent bien de nouveaux candidats. L'exactitude dit seulement qu'il perd.

**Q10.** Ses notes sont des jugements des auteurs, pas des mesures ; et elles sont génériques,
alors que le bon choix dépend de vos données, de vos questions, de votre modèle et de vos coûts,
ce que seul un protocole appliqué à vos propres questions permet de mesurer.

**E1.** (a) Routeur mono-agent (ou RAG adaptatif si le classifieur porte sur la complexité) ;
workflow de **routage**. (b) Correctif / fondé sur un évaluateur ; boucle
**évaluateur-optimiseur** avec un budget de tours. (c) Hiérarchique (ou multi-agents avec un
coordinateur) ; **orchestrateur-exécutants** avec **parallélisation** (sectionnement).

**E2.** Fixe : personne ne décide, la chaîne est figée dans le code. Agentique : le LLM décide de
chaque appel d'outil et du moment de s'arrêter ; borné par 6 appels d'outils et 8,000 tokens, un
budget épuisé → refus. Cascade : une règle codée décide de l'escalade (pas d'autonomie dans le
routeur) ; après l'escalade, l'autonomie bornée de l'agent s'applique.

**E3.** Exemples : (1) faire en sorte que `chunk_read` réponde « déjà dans vos preuves » pour les
fragments déjà dans le pool, sans consommer de budget, ou ne pas le proposer pour eux ; (2) lister
à chaque tour de l'agent les identifiants déjà en main et les nouveaux candidats trouvés par la
dernière recherche. Mesurer sur les questions de développement : part des lectures vides,
épuisements du budget et, la vraie cible, exactitude et refus par rapport au système fixe.
L'essayer sur les questions d'évaluation ajusterait la conception au jeu de test ; leur unique
exécution a déjà été utilisée.

**E4.** Esquisse :

```python
import json
from pathlib import Path
from ragbench import b4

H = Path("blocks/03-system-design/results/development/history")
for f in sorted(H.glob("agentic__*.jsonl")):
    qs = []
    for row in map(json.loads, f.open()):
        initial = row["context"][: len(row["context"]) - row["added_chunks"]]
        qs.append(b4.process_metrics(row["trace"], initial))
    s = b4.summarize(qs)
    print(f.name, round(s["empty_read_share"], 3), round(s["reread_of_initial_share"], 3))
```

Attendu : les lectures vides passent de 0.83 (v1) à 0.87 (v2), et les appels `chunk_read` de 232
à 309, tandis que les lectures de page tombent de 56 à 14. Même constat que dans le journal de
développement (224 des 232 `chunk_read` inutiles avec la v1, 278 des 309 avec la v2) : demander
au modèle de s'arrêter plus tôt ne l'a pas empêché de relire ; il a seulement lu moins de pages.
(Exploratoire : données de développement.)
