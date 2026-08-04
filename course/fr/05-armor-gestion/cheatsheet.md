[English](../../en/05-armor-gestion/cheatsheet.md)

# L2 - Fiche de révision : garde-fou pour des chiffres sourcés

Retour au [cours](README.md).

## Provenance contre exactitude

- **Provenance :** chaque nombre est-il écrit dans le fragment (chunk) qu'il cite ? Vérifiable sans
  la réponse de référence.
- **Exactitude :** la valeur calculée est-elle celle de référence ? Exige la réponse de référence.
- Une barrière impose la provenance. Elle ne rend jamais juste une réponse fausse ; elle ne peut que
  refuser.

## Les quatre étapes

| étape | quoi | appel LLM ? |
|---|---|---|
| 1 vérifier | chaque nombre / libellé de ligne du programme est dans le fragment qu'il cite | non |
| 2 re-citer | nombre trouvé dans un autre fragment du contexte -> y déplacer la citation | non |
| 3 régénérer | un nouvel appel, avec la liste des nombres en échec | oui (1) |
| 4 refuser | `unsourced_refusal`, rien n'est servi, file d'attente des analystes | non |

Variantes : `fixed` (aucune) · `gate_refuse` (1+4) · `gate_recite` (1+2+4) · `gate_full` (1+2+3+4).
Toutes composées à partir d'**une seule** passe de génération : comparaison appariée, une exécution.

## Chiffres clés (100 questions d'évaluation)

| | qwen 7B | sonnet |
|---|---|---|
| non sourcées servies sans barrière | 0.47 | 0.02 |
| servies : fixed / gate_refuse / gate_recite | 0.96 / 0.49 / 0.83 | 0.95 / 0.93 / 0.94 |
| exactitude d'exécution derrière la barrière | 0.37 | 0.75 |
| réponses fausses derrière la barrière | 0.26 | 0.19 |
| USD pour 1,000 questions | 1.17 | 13.90 |

- La re-citation corrige 34 des 47 réponses non sourcées de qwen.
- Régénération : 13 appels -> 9 refus du modèle, 4 toujours non sourcées, 0 réponse gagnée.
- Écart entre générateurs derrière la barrière : +38 points, la seule différence significative
  (p_holm < 1e-8).
- Étude B (sonnet) : fixe 0.75 contre agentique 0.74 ; 0.09 appel d'outil par question. L'ADR-0001
  tient.

## Leçons

- Le prix d'une barrière est fixé par les erreurs de citation du générateur, pas par la barrière.
- Réparer le pointeur, pas la réponse : la re-citation déterministe est gratuite et sûre.
- Une réparation qui ne corrige que la citation peut transformer un refus en réponse fausse
  (régénération v3).
- Isoler une seule variable : mêmes prompts pour les deux générateurs, pour que l'écart soit celui
  du modèle.
- Les résultats d'une API ne sont pas reproductibles au bit près : stocker chaque réponse, évaluer à
  partir du stockage.
- Plafonner la dépense dans le code, et garder la clé hors du code (`.env`, `uv run --env-file`).

## Métriques à retenir

- `unsourced_served_rate` (SLO 0) · `answer_rate` · `exec_accuracy` (sur toutes les questions) ·
  `wrong_answer_rate` · `served_precision` (justes / servies) · refus par motif ·
  `citation_location_rate`.
- Règle numérique relative : `|pred - gold| <= 0.005 · |gold|` (bloc 3 : `0.005 · max(|gold|, 1)`).

## Glossaire (FR → EN)

| Français | English | Définition |
|---|---|---|
| garde-fou | guardrail | contrôle appliqué à chaque réponse avant qu'elle soit servie |
| provenance | provenance | d'où vient un chiffre (fragment, cellule, phrase) |
| barrière stricte | hard gate | une réponse en échec n'est jamais servie |
| re-citation | re-citation | déplacement d'une citation vers le fragment qui contient le nombre, sans appel au LLM |
| régénération | regeneration | un nouvel appel au générateur, avec un retour sur les nombres en échec |
| refus pour absence de source | unsourced refusal | le refus de la barrière, distinct du `insufficient_context` du modèle |
| précision des réponses servies | served precision | réponses justes parmi les réponses servies |
| localisation de la citation | citation location | la cellule de tableau (ligne, colonne) ou la phrase d'un chiffre servi |
| effort (API) | effort (API) | réglage de la quantité de réflexion du modèle API avant de répondre |
| sortie structurée | structured output | sortie contrainte par un schéma JSON (`output_config.format`) |
| modèle de repli | fallback model | autre modèle que l'API peut utiliser après un refus (désactivé ici) |
| plafond de dépense | spend cap | budget API au-delà duquel le programme d'exécution s'arrête |
| rejeu | replay | évaluation des réponses stockées sans rappeler le modèle |
