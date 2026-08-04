[English](../../en/05-armor-gestion/README.md)

# L2 - Armor Gestion : un garde-fou pour des chiffres sourcés, avec un générateur local et un générateur API

> **Objectif du bloc.** Un client de la gestion d'actifs veut « zéro chiffre non sourcé » : chaque
> nombre utilisé par une réponse doit citer sa provenance. Ce bloc construit cette règle sous la
> forme d'un **garde-fou** placé devant le pipeline du bloc 3, mesure ce qu'il coûte, et se demande
> quelle part de ce coût dépend du **générateur** : un modèle local de 7B ou un modèle API
> (`claude-sonnet-5-5`). Il repose aussi la question du bloc 3, fixe ou agentique, avec le
> générateur le plus fort.
>
> **Supports.** Ce cours · notebook :
> [01 garde-fou et générateurs](notebooks/01_guardrail_and_generators.ipynb) ·
> [fiche de révision](cheatsheet.md) · [exercices](exercises.md) · dossier de conception
> [`deliverable-2-armor-gestion/`](/deliverable-2-armor-gestion/README.md) ·
> [ADR-0002](/deliverable-2-armor-gestion/adr-0002-sourced-numbers-guardrail.md) · protocole
> [`configs/l2_poc_protocol.yaml`](/configs/l2_poc_protocol.yaml) · résultats dans
> [`results/evaluation/`](/deliverable-2-armor-gestion/results/evaluation/) · journal de développement
> [`results/development/`](/deliverable-2-armor-gestion/results/development/README.md) ·
> reproduire avec `make l2`.

> **Les résultats en cinq lignes** (100 nouvelles questions de test FinQA, exécutées une seule fois) :
>
> 1. **Sans barrière, le modèle 7B sert un chiffre non sourcé dans 47 % des questions ; le modèle API
>    dans 2 %.** La barrière ramène les deux à 0, par construction.
> 2. **Ce que coûte la barrière dépend du générateur.** La barrière simple (vérifier, refuser) divise
>    par deux les réponses du 7B (0.96 → 0.49 servies). La re-citation déterministe en récupère la
>    plupart (0.83 servies), gratuitement. Pour le modèle API, la barrière ne coûte presque rien
>    (0.95 → 0.94).
> 3. **La régénération n'a rien apporté.** Quelle que soit la version du prompt essayée, elle n'a
>    jamais transformé une réponse refusée en réponse juste ; une version n'a fait que transformer
>    des refus en réponses fausses.
> 4. **Le générateur est le levier :** 0.37 → 0.75 d'exactitude d'exécution derrière la barrière,
>    la seule différence que montrent les tests appariés (p_holm < 1e-8), pour 14 USD au lieu
>    d'environ 1 pour 1,000 questions.
> 5. **L'agent n'apporte toujours rien** avec le générateur fort (0.74 contre 0.75) : il s'arrête
>    tout de suite, parce que le top-10 fixe contient déjà les preuves. L'ADR-0001 tient.

## 1. Le problème du client : provenance n'est pas exactitude

Le pilote RAG naïf d'Armor Gestion servait des chiffres inventés. En finance, un chiffre faux dans
une réponse au client est pire qu'une absence de réponse. La règle du client, « chaque chiffre cite
sa cellule ou sa phrase », est une exigence de **provenance** : elle dit *d'où* vient un chiffre,
pas si la réponse est juste.

Gardez les deux séparées dès le départ :

- La **provenance** se vérifie mécaniquement : le chiffre est-il écrit dans le fragment (chunk) que
  la réponse cite ? Ce bloc l'impose avec une barrière.
- L'**exactitude** exige la réponse de référence : le programme a-t-il calculé la bonne valeur ?
  FinQA la fournit, on peut donc mesurer combien de fois une réponse sourcée reste fausse.

Un système peut être sourcé à 100 % et faux à 25 %. La section 6 montre que c'est exactement ce qui
se passe avec un générateur faible.

## 2. Le garde-fou, étape par étape

Le générateur est celui du bloc 3 : il lit 10 fragments numérotés et renvoie les **étapes d'un
programme**, chaque nombre étant copié depuis un fragment avec l'identifiant de ce fragment (bloc 3,
section 3). Du code exécute le programme. Le garde-fou s'applique à cette sortie, en quatre étapes :

```
réponse ──> 1 vérifier ──ancrée──────────────────────────────────────────> servir
              │ non ancrée
              ▼
           2 re-citer (sans LLM) ──ancrée──────────────────────────────────> servir
              │ toujours non ancrée
              ▼
           3 régénérer (1 appel LLM, nombres en échec signalés) ──ancrée──> servir
              │ toujours non ancrée                     └─refuse───────> refus du modèle
              ▼
           4 refuser : "unsourced_refusal", aucun chiffre servi, transmis à un analyste
```

1. **Vérifier.** Le contrôle d'ancrage du bloc 3 : chaque nombre littéral et chaque libellé de
   ligne de tableau du programme doit apparaître dans le fragment qu'il cite.
2. **Re-citer.** Un échec fréquent est un bon nombre avec un mauvais identifiant de fragment. Si le
   nombre est écrit dans *un autre* fragment du contexte, la citation est déplacée vers le premier
   fragment de ce type. C'est déterministe : aucun appel au modèle, aucun nouveau nombre, seul le
   pointeur change.
3. **Régénérer.** Toujours en échec : le même générateur reçoit un appel de plus, avec sa réponse et
   la liste des nombres en échec (« 5735 is not in chunk 2 »). Sa nouvelle réponse repasse par les
   étapes 1-2.
4. **Refuser.** Toujours en échec : rien n'est servi. La question part vers un analyste.

Le protocole compare quatre **variantes**, construites à partir de sous-ensembles de ces étapes :

| variante | étapes | ce qu'elle représente |
|---|---|---|
| `fixed` | aucune | le pipeline sans barrière (le pilote, sans l'abîmage des tableaux) |
| `gate_refuse` | 1 + 4 | la barrière la plus simple : vérifier et refuser |
| `gate_recite` | 1 + 2 + 4 | barrière avec réparation déterministe |
| `gate_full` | 1 + 2 + 3 + 4 | barrière avec réparation et une régénération (la spécification du client) |

Les quatre proviennent d'**une seule passe de génération** : la première réponse, sa re-citation et
son unique régénération sont stockées une fois, et chaque variante lit ce dont elle a besoin. La
comparaison est donc appariée question par question, et ne coûte qu'une exécution.

## 3. Deux générateurs, une seule variable

La question « que coûte la barrière ? » n'a pas de réponse unique : elle dépend de la fréquence à
laquelle le générateur cite mal. Le protocole exécute donc le même pipeline avec deux générateurs :

- `qwen2.5:7b-instruct`, en local (Ollama), comme aux blocs 2-3 ;
- `claude-sonnet-5-5`, via l'API Claude.

**Tout le reste est identique :** mêmes questions, même recherche, mêmes prompts (prompt de réponse
v4, prompt d'agent v1), même schéma de sortie. Les prompts ne sont *pas* réajustés pour Claude. Cela
isole le générateur : toute différence vient du modèle, pas d'un travail sur les prompts. Cela
signifie aussi que les chiffres du modèle API sont une borne inférieure.

### Intégrer un générateur API dans un pipeline mesuré

Le package parle une seule interface de chat (`ChatModel`). `ragbench.claude.AnthropicChat`
l'implémente pour la Messages API, si bien que le code du bloc 3 tourne sans modification. Les choix
à connaître :

- **Sortie structurée :** le schéma JSON de la réponse passe par `output_config.format` ; chaque
  objet qu'il contient doit indiquer `additionalProperties: false`.
- **Réflexion et effort :** sur ce modèle, la réflexion ne peut pas être désactivée ; le réglage
  `effort` contrôle combien le modèle réfléchit. Le protocole a comparé `low` et `medium` sur les
  questions de développement et a retenu `low` (règle en section 4).
- **Boucles d'outils :** les appels d'outil de l'agent reviennent sous forme de blocs de contenu avec
  des identifiants. L'adaptateur conserve les blocs d'origine (réflexion comprise) et les renvoie
  inchangés au tour suivant, comme l'exige l'API. La mise en cache du prompt n'est utilisée que là,
  où le préfixe de la conversation est relu à chaque tour ; sur un appel unique, une écriture en
  cache ne ferait qu'ajouter du coût.
- **Pas de modèle de repli :** l'API peut relancer une requête refusée sur un autre modèle. Cela
  mélangerait deux modèles dans un même bras, c'est donc désactivé : un refus est enregistré comme
  tel.
- **Non-déterminisme :** l'API n'accepte ni température ni graine, les sorties ne sont donc pas
  reproductibles au bit près. Chaque requête et chaque réponse est stockée (jsonl compressé en gzip) ;
  `make l2` évalue les réponses stockées et n'appelle jamais l'API. Seule l'étape de génération coûte
  de l'argent.
- **Maîtrise des coûts :** le programme d'exécution additionne la dépense de chaque ligne stockée et
  s'arrête avant une question si le plafond de dépense (45 USD) est atteint. La clé vit dans `.env`,
  chargée par `uv run --env-file .env`, et n'est jamais lue par le code qui écrit les résultats.

## 4. Protocole : ce qui a été figé, et ce que le développement a décidé

Comme dans chaque bloc, le protocole a été figé avant toute exécution
(`configs/l2_poc_protocol.yaml`). Sa première version (Qwen seul, avec une application HTTP) a été
figée mais jamais exécutée ; elle a été remplacée par la v2 quand un budget API est devenu
disponible, avant le tirage de la moindre question. Un amendement a suivi, lui aussi avant tout
appel API : le prix des écritures en cache, absent de la table de prix figée (A1).

Le développement a utilisé les 100 questions de développement du bloc 3. Deux choses y ont été
décidées, chacune par une règle écrite à l'avance :

- **Le prompt de régénération** (au plus 4 versions, meilleure exactitude d'exécution de
  `gate_full`, égalité → le prompt le plus court). Trois versions ont été essayées sur qwen :

  | version | retour au modèle | exactitude d'exécution | réponses fausses | servies |
  |---|---|---|---|---|
  | v1 | `- 100 cites no chunk` | 0.29 | 0.26 | 0.81 |
  | v2 | nomme les nombres absents de tout fragment et la constante à écrire (`const_100`) | 0.29 | 0.27 | 0.82 |
  | v3 | pour 100, répète qu'un pourcentage s'arrête à la division | 0.29 | 0.34 | 0.90 |

  La plupart des échecs venaient d'un `100` littéral utilisé pour transformer un ratio en
  pourcentage : `100` n'est dans aucun fragment, et le prompt demande de s'arrêter à la division.
  La v2 n'a pas changé le comportement du modèle. La v3, si : neuf réponses de plus ont été servies,
  **toutes les neuf fausses**. La barrière refusait des réponses qui étaient fausses de toute façon ;
  un retour qui ne répare que la citation transforme ces refus en réponses fausses. Toutes les
  versions sont à égalité en exactitude d'exécution, la v1 a donc été figée.

- **Le niveau d'effort :** `low`, sauf si `medium` gagne au moins 5 points sur les 100 questions de
  développement. Il en a gagné 2 (0.78 contre 0.76) : `low` a été figé.

L'évaluation a ensuite été exécutée une seule fois, sur 100 nouvelles questions de test (disjointes
des 200 du bloc 3), pour les deux générateurs et les deux études. Dépense API totale, développement
compris : 9.21 USD.

## 5. Métriques

| métrique | définition | pourquoi |
|---|---|---|
| `unsourced_served_rate` | réponses servies avec au moins un nombre absent du fragment cité | le SLO strict du client (cible 0) |
| `answer_rate` | réponses servies (non refusées, quelle qu'en soit la raison) | ce que la barrière coûte en couverture |
| `exec_accuracy` | réponses justes sur **toutes** les questions | le chiffre principal ; un refus compte comme non juste |
| `wrong_answer_rate` | servie, programme valide, valeur fausse | l'erreur coûteuse en finance |
| `served_precision` | justes / servies | ce que voit un analyste quand une réponse arrive |
| refus par motif | `insufficient_context` (le modèle) contre `unsourced_refusal` (la barrière) | qui a dit non |
| `citation_location_rate` | opérandes servis localisés sur la page, jusqu'à une cellule de tableau (ligne, colonne) ou une phrase | l'analyste peut-il trouver la source en un clic ? |

**Une règle numérique plus stricte.** Le bloc 3 comptait une réponse comme juste quand
`|pred - gold| <= 0.005 · max(|gold|, 1)` : pour les réponses inférieures à 1 (la plupart des
ratios), c'est une tolérance absolue de 0.005, lâche sur un ratio de 0.10 (cours du bloc 3,
section 3.1). L2 utilise une tolérance relative : `|pred - gold| <= 0.005 · |gold|`. La règle du
bloc 3 est aussi rapportée, par continuité ; sur ces questions, les deux diffèrent d'au plus une
réponse par bras.

## 6. Résultats, étude A : le garde-fou

| générateur | variante | servies | exactitude d'exécution [IC à 95 %] | fausses | non sourcées servies | refus (modèle / barrière) | précision | USD / 1,000 q |
|---|---|---|---|---|---|---|---|---|
| qwen 7B | fixed | 0.96 | 0.40 [0.31, 0.50] | 0.33 | 0.47 | 0.04 / 0 | 0.42 | 1.17 |
| | gate_refuse | 0.49 | 0.16 [0.09, 0.24] | 0.16 | 0 | 0.04 / 0.47 | 0.33 | 1.17 |
| | gate_recite | 0.83 | 0.37 [0.28, 0.47] | 0.26 | 0 | 0.04 / 0.13 | 0.45 | 1.17 |
| | gate_full | 0.83 | 0.37 [0.28, 0.47] | 0.26 | 0 | 0.13 / 0.04 | 0.45 | 1.33 |
| sonnet | fixed | 0.95 | 0.75 [0.66, 0.83] | 0.20 | 0.02 | 0.04 / 0 | 0.79 | 13.90 |
| | gate_refuse | 0.93 | 0.75 [0.66, 0.83] | 0.18 | 0 | 0.04 / 0.02 | 0.81 | 13.90 |
| | gate_recite | 0.94 | 0.75 [0.66, 0.83] | 0.19 | 0 | 0.04 / 0.01 | 0.80 | 13.90 |
| | gate_full | 0.95 | 0.75 [0.66, 0.83] | 0.20 | 0 | 0.04 / 0 | 0.79 | 14.04 |

### 6.1 La barrière fonctionne, et son prix est fixé par le générateur

Toutes les variantes avec barrière servent 0 chiffre non sourcé : le SLO tient par construction. Le
prix, c'est la couverture. Avec qwen, 47 réponses sur 96 citent un nombre hors de leur fragment, et
la barrière simple les refuse toutes : seules 49 réponses sont servies. Avec sonnet, 2 réponses sur 95
échouent au contrôle.

### 6.2 La re-citation récupère l'essentiel du prix, gratuitement

Sur les 47 réponses non sourcées de qwen, 34 sont corrigées par la seule re-citation : le nombre
était dans le contexte, sous un autre identifiant de fragment. `gate_recite` sert 83 réponses, et son
exactitude d'exécution (0.37) est à moins de 3 points de celle du pipeline sans barrière (0.40). Ces
3 points correspondent à 3 réponses ayant la bonne valeur mais dont le nombre ne figure dans aucun
fragment du contexte : la barrière les refuse, comme elle le doit (un bon chiffre sans source est
exactement ce que le client interdit). En échange, 7 points de réponses fausses disparaissent
(0.33 → 0.26 ; 8 questions contre 1, p = 0.04 avant correction, p_holm = 0.51 : non montré après
Holm).

### 6.3 La régénération : aucun gain, comme en développement

Les 13 régénérations de qwen ont donné 9 refus du modèle (`insufficient_context`) et 4 réponses
toujours non sourcées. Aucune réponse n'a été gagnée ; les refus ont seulement changé de
responsable (les 0.13 de la barrière sont devenus les 0.13 du modèle et les 0.04 de la barrière).
L'appel supplémentaire a coûté 13 % d'appels LLM en plus et 0.5 s au p95. Avec sonnet, la
régénération s'est déclenchée une fois sur 100 questions et a produit une réponse ancrée.

### 6.4 Le générateur est le levier

Derrière la même barrière, sonnet répond juste à 75 questions et qwen à 37 : 40 questions que seul
sonnet résout, 2 que seul qwen résout (McNemar exact, p_holm < 1e-8). C'est la seule différence
significative de l'étude. Le bloc 3 situait le goulot d'étranglement dans la génération (94 % des
questions avaient tous leurs faits de référence dans le contexte) ; voici la taille de ce goulot.

### 6.5 Sourcé ne veut pas dire juste

Même avec sonnet, environ une réponse servie sur cinq est fausse (0.19-0.20) *et sourcée* : les
opérandes sont dans les documents, mais le choix des opérandes ou le calcul est faux. La barrière ne
peut pas le voir. C'est le risque résiduel à expliquer au client (section 10).

## 7. Résultats, étude B : fixe ou agentique avec un générateur fort

| système | exactitude d'exécution [IC à 95 %] | fausses | appels LLM | appels d'outil | latence p95 | USD / 1,000 q |
|---|---|---|---|---|---|---|
| fixed | 0.75 [0.66, 0.83] | 0.20 | 1.0 | 0 | 3.5 s | 13.90 |
| agentic | 0.74 [0.65, 0.82] | 0.22 | 2.1 | 0.09 | 5.6 s | 26.20 |

L'ADR-0001 demandait de réexaminer sa décision « si le générateur change ». Avec sonnet, l'agent
s'arrête de lui-même, comme prévu, mais pour une autre raison que celle espérée : il juge le top-10
fixe suffisant (0.09 appel d'outil par question ; l'agent qwen en faisait 4.9). La décision tient,
désormais à 1.9× le coût au lieu de 7.6×. L'agent reste dans le code, derrière un drapeau
désactivé, pour les questions qui nécessiteraient plusieurs documents.

## 8. Latence et coût

| | qwen 7B, local | sonnet, API |
|---|---|---|
| latence p50 / p95, gate_recite (recherche + génération) | 3.3 s / 4.2 s | 2.3 s / 3.5 s |
| USD pour 1,000 questions | 1.17 (au prix API du même modèle) | 13.90 |

Les deux respectent le SLO de 10 s au p95. Le modèle API est plus rapide que le 7B local sur un GPU
de 8 Go. Son coût, environ 14 USD pour 1,000 questions, est faible à côté du temps d'un analyste
sur une réponse fausse.

## 9. Écarts au plan et limites

- **Le POC a d'abord été abandonné** (trop long), puis relancé sous une forme allégée quand un budget
  API est devenu disponible : pas d'application HTTP (latence mesurée dans le processus), deux
  générateurs au lieu d'un.
- **Le découpage conscient des tableaux et la couche agentique, demandés par le client, ne sont
  pas dans le système servi :** les blocs 2-3 et l'étude B n'ont montré aucun gain (ADR-0002,
  section « Decision »).
- **100 questions par bras :** des intervalles de confiance d'environ ±9 points ; une différence non
  significative est « non montrée », jamais « absente ».
- **Des pages FinQA, pas les PDF du client :** l'analyse des vrais documents réglementaires est le
  premier risque de la mise en production.
- **Un seul modèle API à un seul niveau d'effort,** avec des prompts écrits pour le 7B. Un meilleur
  prompt pourrait augmenter l'exactitude du modèle API ; il ne pourrait pas réduire l'écart avec le
  7B sur ces chiffres.
- **Les questions de développement partagent 15 pages avec le jeu d'évaluation du bloc 3** (limite
  du bloc 3, reprise).

## 10. Que dire à un client

- « Zéro chiffre non sourcé » est atteignable dès aujourd'hui, sous la forme d'une barrière stricte,
  sans aucun modèle dans la boucle : vérifier chaque nombre contre le fragment qu'il cite, réparer le
  pointeur quand le nombre se trouve ailleurs dans le contexte, sinon refuser.
- La barrière garantit **la provenance, pas l'exactitude.** Avec le meilleur générateur testé, trois
  réponses sur quatre sont justes ; une sur cinq est sourcée et fausse. Affichez les cellules citées
  à côté de chaque chiffre et présentez les réponses comme des brouillons sourcés destinés à
  l'analyste.
- Le choix qui fait bouger la qualité, c'est le générateur. C'est aussi un choix de protection des
  données : un modèle API reçoit la question et les fragments récupérés. Réglez les questions de
  région, de conservation et de sous-traitance avec la conformité avant la mise en
  production (dossier, section 6).
- Ne payez pas pour une complexité que les preuves ne justifient pas : pas d'agent, pas de boucle de
  régénération, pas de découpage conscient des tableaux sur ces documents, tant qu'un test sur
  les propres données du client n'a pas montré le contraire.
