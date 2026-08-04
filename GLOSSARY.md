# Glossary / Glossaire (EN - FR)

This glossary fixes the terminology of the course in both languages. The French course uses the
French term; where practitioners also use the English word, it is given in parentheses at its
first occurrence in each file. Metric names, code identifiers and file names are never
translated.

Ce glossaire fixe la terminologie du cours dans les deux langues. Le cours en français emploie le
terme français ; quand l'usage courant garde le mot anglais, celui-ci figure entre parenthèses à
la première occurrence dans chaque fichier. Les noms de métriques, les identifiants de code et
les noms de fichiers ne sont jamais traduits.

Numbers are written with a decimal point in both versions, so they can be checked against the
result files. / Les nombres gardent le point décimal dans les deux versions, pour pouvoir être
comparés aux fichiers de résultats.

## Block 1 - Retrieval fundamentals / Bloc 1 - Fondamentaux de la recherche

| English | Français | Definition | Définition |
|---|---|---|---|
| chunk | fragment (chunk) | piece of a document indexed as one retrieval unit | morceau de document indexé comme une unité de recherche |
| chunking | découpage | splitting documents into chunks | division des documents en fragments |
| embedding | plongement (embedding) | vector representation of a text | représentation vectorielle d'un texte |
| bi-encoder | bi-encodeur | encodes query and document separately | encode la requête et le document séparément |
| cross-encoder | encodeur croisé | scores (query, document) jointly | note le couple (requête, document) conjointement |
| dense retrieval | recherche dense / vectorielle | ranking by embedding similarity | classement par similarité des plongements |
| lexical / sparse retrieval | recherche lexicale / creuse | ranking by shared terms (BM25) | classement par termes partagés (BM25) |
| inverted index | index inversé | term -> list of documents containing it | terme -> liste des documents qui le contiennent |
| term frequency (tf) | fréquence du terme | occurrences of a term in a document | nombre d'occurrences d'un terme dans un document |
| inverse document frequency (IDF) | fréquence inverse de document | rarity weight of a term in the corpus | poids de rareté d'un terme dans le corpus |
| saturation | saturation | diminishing gain from repeated terms ($k_1$) | gain décroissant des termes répétés ($k_1$) |
| length normalization | normalisation par la longueur | penalty for long documents ($b$) | pénalité pour les documents longs ($b$) |
| hybrid search | recherche hybride | dense + lexical, fused | dense + lexicale, fusionnées |
| rank fusion | fusion de classements | merging several ranked lists (RRF) | combinaison de plusieurs listes classées (RRF) |
| reranker / reranking | reclasseur / reclassement | reordering candidates with a stronger model | réordonner les candidats avec un modèle plus fort |
| golden chunk | fragment de référence | the chunk known to contain the answer | le fragment dont on sait qu'il contient la réponse |
| recall@k | rappel@k | share of relevant chunks found in the top-k | part des fragments pertinents trouvés dans le top-k |
| Pass@k / hit rate | taux de succès@k | share of queries with a relevant chunk in the top-k | part des requêtes avec un fragment pertinent dans le top-k |
| prompt caching | mise en cache du prompt | reuse of a processed prompt prefix across calls | réutilisation d'un préfixe de prompt déjà traité entre appels |
| progressive disclosure | divulgation progressive | snippets first, full text on demand | extraits d'abord, texte complet à la demande |
| multi-hop question | question multi-sauts | needs chaining facts from several passages | demande d'enchaîner des faits de plusieurs passages |
| grounding | ancrage (dans les sources) | answer supported by retrieved evidence | réponse étayée par les preuves récupérées |

## Block 2 - Retrieval benchmark / Bloc 2 - Banc d'essai de la recherche

| English | Français | Definition | Définition |
|---|---|---|---|
| protocol (pre-registration) | protocole (pré-enregistrement) | every evaluation choice written and frozen before the first result | chaque choix d'évaluation écrit et figé avant le premier résultat |
| amendment | amendement | recorded change to a frozen protocol, with its reason and timing | modification consignée d'un protocole figé, avec sa raison et son moment |
| frozen | figé | fixed before any result is seen; changed only by an amendment | fixé avant de voir un résultat ; modifié seulement par amendement |
| golden set | jeu de référence | questions with their known evidence | questions accompagnées de leurs preuves connues |
| gold fact | fait de référence | sentence or table row annotated as evidence (`gold_inds`) | phrase ou ligne de tableau annotée comme preuve (`gold_inds`) |
| near-duplicate | quasi-doublon | page almost identical to another (same company, other year) | page presque identique à une autre (même entreprise, autre année) |
| granularity | granularité | size of the retrieval unit (chunk) | taille de l'unité de recherche (fragment) |
| table-aware chunking | découpage conscient des tableaux | chunking that never splits a row from its header | découpage qui ne sépare jamais une ligne de son en-tête |
| token budget | budget de tokens | maximum number of tokens of retrieved context sent to the LLM | nombre maximal de tokens de contexte récupéré envoyés au LLM |
| `pass_all@k` | `pass_all@k` | 1 if every gold fact is in the top-k | 1 si tous les faits de référence sont dans le top-k |
| confidence interval (CI) | intervalle de confiance (IC) | range that contains the true value with a stated probability | intervalle qui contient la vraie valeur avec une probabilité donnée |
| bootstrap | bootstrap (rééchantillonnage) | estimating variability by resampling the queries with replacement | estimer la variabilité en rééchantillonnant les requêtes avec remise |
| paired test | test apparié | compares two systems on the same queries | compare deux systèmes sur les mêmes requêtes |
| discordant pair | paire discordante | query solved by one system and not the other | requête résolue par un système et pas par l'autre |
| McNemar test | test de McNemar | exact binomial test on the discordant pairs | test binomial exact sur les paires discordantes |
| multiple comparisons | comparaisons multiples | running many tests inflates the chance of a false positive | multiplier les tests augmente le risque de faux positif |
| Holm correction | correction de Holm | step-down adjustment of p-values controlling the family-wise error | ajustement séquentiel des p-valeurs qui contrôle l'erreur par famille |
| family-wise error rate (FWER) | taux d'erreur par famille | probability of at least one false positive among all tests | probabilité d'au moins un faux positif parmi tous les tests |
| contextual chunk | fragment contextualisé | chunk prefixed with an LLM-written sentence situating it in its document | fragment précédé d'une phrase écrite par un LLM qui le situe dans son document |
| ingestion | ingestion / indexation | offline step that chunks, enriches and indexes documents | étape hors ligne qui découpe, enrichit et indexe les documents |
| metadata filter | filtre sur métadonnées | restricting the search to chunks with a given attribute (company, year) | restreindre la recherche aux fragments d'un attribut donné (entreprise, année) |
| failure mode | mode d'échec | category of reason why a query missed | catégorie de raison pour laquelle une requête a échoué |
| exploratory analysis | analyse exploratoire | analysis defined after seeing results: describes, never ranks | analyse définie après avoir vu les résultats : décrit, ne classe jamais |
| small-to-big retrieval | recherche small-to-big (du petit au grand) | retrieve a small unit (row), return its larger parent (table) | chercher une petite unité (ligne), renvoyer son parent plus grand (tableau) |
| latency p50 / p95 | latence p50 / p95 | median / 95th-percentile time per query | temps médian / au 95e centile par requête |

## Block 3 - System design / Bloc 3 - Conception de système

| English | Français | Definition | Définition |
|---|---|---|---|
| retrieve-then-read | récupérer puis lire | one retrieval, one LLM call (fixed RAG) | une recherche, un appel au LLM (RAG fixe) |
| agentic RAG | RAG agentique | the LLM drives its own retrieval with tools | le LLM pilote sa propre recherche avec des outils |
| tool call | appel d'outil | the LLM asks the runtime to run a function | le LLM demande à l'environnement d'exécuter une fonction |
| agent loop | boucle d'agent | LLM -> tools -> LLM... until a stop condition | LLM -> outils -> LLM... jusqu'à une condition d'arrêt |
| budget | budget | max tool calls / tokens per question | nombre maximal d'appels d'outils / de tokens par question |
| stop rule | règle d'arrêt | what ends the loop, and what the output is then | ce qui termine la boucle, et ce qu'elle renvoie alors |
| cascade | cascade | cheap system first, expensive one on a signal | système bon marché d'abord, système coûteux sur signal |
| escalation signal | signal d'escalade | cheap test that sends a question to the expensive path | test peu coûteux qui envoie une question vers la voie coûteuse |
| oracle context | contexte oracle | exactly the gold chunks: generator ceiling | exactement les fragments de référence : plafond du générateur |
| generator / reader | générateur / lecteur | the LLM that writes the answer from chunks | le LLM qui rédige la réponse à partir des fragments |
| program of thought | programme de raisonnement | the LLM writes code, code computes | le LLM écrit du code, le code calcule |
| DSL | langage dédié (DSL) | small purpose-built language (FinQA programs) | petit langage conçu pour un usage précis (programmes FinQA) |
| structured output | sortie structurée | output constrained by a JSON schema | sortie contrainte par un schéma JSON |
| grounded / grounding check | ancré / contrôle d'ancrage | each number found in the chunk it cites | chaque nombre se trouve dans le fragment qu'il cite |
| refusal | refus / abstention | `insufficient_context` | `insufficient_context` |
| exec accuracy | exactitude d'exécution | the executed program gives the gold answer | le programme exécuté donne la réponse de référence |
| wrong answer | réponse fausse | answered, valid program, wrong value | réponse donnée, programme valide, valeur fausse |
| diagnosis table | table de diagnostic | retrieval hit/miss x answer right/wrong | recherche réussie/manquée x réponse juste/fausse |
| layer economics | économie des couches | cost (latency, tokens, USD) per point gained by each layer | coût (latence, tokens, USD) par point gagné pour chaque couche |
| burden of proof | charge de la preuve | the costlier option must show a gain | l'option la plus coûteuse doit démontrer un gain |
| ADR | ADR (dossier de décision d'architecture) | written record of an architecture decision | trace écrite d'une décision d'architecture |

## Block 4 - Reading the agentic RAG survey / Bloc 4 - Lecture de la revue sur le RAG agentique

| English | Français | Definition | Définition |
|---|---|---|---|
| survey | revue (état de l'art) | paper that organizes a field without new experiments | article qui organise un domaine sans nouvelle expérience |
| taxonomy | taxonomie | classification along named dimensions | classification selon des dimensions nommées |
| modular RAG | RAG modulaire | pipeline of swappable components (hybrid, rerank...) | chaîne de composants interchangeables (hybride, reclassement...) |
| graph RAG | RAG sur graphe | retrieval over entities and relations | recherche sur des entités et des relations |
| agentic pattern | patron agentique | reflection, planning, tool use, multi-agent | réflexion, planification, utilisation d'outils, multi-agents |
| workflow pattern | patron de workflow | chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer | enchaînement, routage, parallélisation, orchestrateur-exécutants, évaluateur-optimiseur |
| reflection | réflexion (autocritique) | the model critiques and revises its own output | le modèle critique et révise sa propre sortie |
| planning | planification | decomposing a task into chosen subtasks | décomposer une tâche en sous-tâches choisies |
| orchestrator-workers | orchestrateur-exécutants | central model delegates subtasks decided at run time | un modèle central délègue des sous-tâches décidées à l'exécution |
| evaluator-optimizer | évaluateur-optimiseur | generate, grade, revise in a loop | générer, noter, réviser en boucle |
| agent cardinality | cardinalité d'agents | number of agents | nombre d'agents |
| control structure | structure de contrôle | centralized, flat, hierarchical | centralisée, à plat, hiérarchique |
| autonomy | autonomie | who decides the next step, within which bounds | qui décide de l'étape suivante, dans quelles limites |
| corrective RAG (CRAG) | RAG correctif (CRAG) | grades retrieval and corrects it | évalue la recherche et la corrige |
| adaptive RAG | RAG adaptatif | picks a retrieval strategy from query complexity | choisit une stratégie de recherche selon la complexité de la requête |
| process-level evaluation | évaluation du processus | metrics on the trajectory, not only the answer | métriques sur la trajectoire, pas seulement sur la réponse |
| trace | trace | recorded sequence of an agent's actions | séquence enregistrée des actions d'un agent |
| hierarchical retrieval interfaces | interfaces de récupération hiérarchiques | tools at several granularities (A-RAG) | outils à plusieurs granularités (A-RAG) |

## L2 - Sourced-numbers guardrail / L2 - Garde-fou sur les chiffres sourcés

| English | Français | Definition | Définition |
|---|---|---|---|
| guardrail | garde-fou | check run on every answer before it is served | contrôle appliqué à chaque réponse avant qu'elle soit servie |
| provenance | provenance | where a number comes from (chunk, cell, sentence) | d'où vient un nombre (fragment, cellule, phrase) |
| hard gate | barrière stricte | a failing answer is never served | une réponse qui échoue n'est jamais servie |
| re-citation | re-citation | moving a citation to the chunk that contains the number, no LLM call | déplacer une citation vers le fragment qui contient le nombre, sans appel au LLM |
| regeneration | régénération | one new generator call with feedback on the failing numbers | un nouvel appel au générateur, avec un retour sur les nombres en échec |
| unsourced refusal | refus pour absence de source | the gate's refusal, distinct from the model's `insufficient_context` | refus du garde-fou, distinct du `insufficient_context` du modèle |
| served precision | précision des réponses servies | correct answers among the answers served | réponses justes parmi les réponses servies |
| citation location | localisation de la citation | the table cell (row, column) or sentence of a served number | la cellule de tableau (ligne, colonne) ou la phrase d'un nombre servi |
| effort (API) | effort (API) | setting of how much the API model thinks before answering | réglage de la réflexion du modèle API avant de répondre |
| fallback model | modèle de repli | another model the API may use after a refusal | autre modèle que l'API peut utiliser après un refus |
| spend cap | plafond de dépense | API budget after which the runner stops | budget API au-delà duquel le runner s'arrête |
| replay | rejeu | scoring stored responses without calling the model again | évaluer des réponses stockées sans rappeler le modèle |
