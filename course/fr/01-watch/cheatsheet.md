[English](../../en/01-watch/cheatsheet.md)

# Bloc 1 - Fiche de révision

Un encadré par notion. Détails et sources : [cours](README.md).

---

### Le RAG en une ligne
**Rechercher** des passages pertinents dans vos documents, **puis générer** une réponse à partir d'eux.
Se passer du RAG si toute la base de connaissances tient dans le prompt (< ~200k tokens) : utiliser plutôt la mise en cache du prompt.

### Deux étapes, deux échecs
| Échec de recherche | Échec de génération |
|---|---|
| fragment (chunk) de référence absent du top-k | bon fragment présent, réponse fausse |
| correction : découpage, représentation, classement | correction : prompt, modèle, contrôle d'ancrage |

**Ne jamais juger la recherche en lisant les réponses.**

### Métriques de recherche (un fragment de référence par requête)
- **Pass@k** = part des requêtes dont le fragment de référence est dans le top-k (= recall@k quand il y a un seul fragment de référence).
- **Taux d'échec@k** = 1 − recall@k.
- **Réduction relative** = (ancien − nouveau) / ancien. 5.7 % → 2.9 % donne −49 % en relatif, −2.8 points en absolu.

### Recherche dense (bi-encodeur)
- texte → vecteur ; score = cosinus = produit scalaire si les vecteurs sont normalisés.
- documents encodés une seule fois, hors ligne → rapide.
- ✅ paraphrases, synonymes · ❌ codes rares (marges minces), acronymes inconnus.
- BGE : ajouter le **préfixe de requête**, sinon la qualité baisse sans bruit.

### BM25
$$\sum_{t\in q}\text{IDF}(t)\,\frac{tf\,(k_1+1)}{tf+k_1(1-b+b\,|d|/\text{avgdl})},\quad \text{IDF}=\ln\frac{N-n_t+0.5}{n_t+0.5}$$
- $k_1$ ≈ 1.5 : **saturation** des termes répétés. $b$ ≈ 0.75 : **normalisation par la longueur**.
- terme rare → IDF élevé. Terme présent dans exactement la moitié des documents → IDF = 0. Plus de la moitié → négatif, ramené au plancher $\varepsilon\cdot$IDF moyen.
- ✅ identifiants exacts, nombres · ❌ paraphrases, flexions (sans racinisation, « share » ≠ « shares »).

### Contextual Retrieval (Anthropic)
- Un LLM écrit 50–100 tokens qui situent chaque fragment dans son document → ajout en tête → indexation.
- S'applique **à la fois** aux plongements (embeddings) et à BM25.
- Prompt = document entier + fragment → nécessite la **mise en cache du prompt** (≈ $1.02 / M tokens de document, une seule fois).
- Échec @20 : 5.7 % → 3.7 % (plongements ctx, −35 %) → 2.9 % (+BM25 ctx, −49 %) → 1.9 % (+reclassement, −67 %).
- Profil de coût : **une fois par fragment à l'ingestion**.

### Reciprocal Rank Fusion
$$\text{RRF}(d)=\sum_L \frac{1}{k+\text{rank}_L(d)},\quad k=60$$
- utilise **uniquement les rangs** → aucune normalisation des scores nécessaire.
- k grand → le consensus l'emporte ; k petit → la première place l'emporte.
- ne pas fournir une liste BM25 dont tous les scores sont nuls : c'est du bruit.
- la fusion ne peut pas faire remonter un fragment qu'**aucun** moteur n'a trouvé.

### Reclassement par encodeur croisé
- lit (requête, passage) **ensemble** → pertinence plus fine, mais rien n'est précalculable.
- deux étapes : top-N peu coûteux à fort rappel → top-k coûteux et précis.
- S1 : 150 → 20 · S3 : 20 → 5 · nous : 50 → k.
- Profil de coût : **à chaque requête**.

### Techniques côté requête
HyDE (chercher avec une réponse hypothétique) · multi-requêtes (3+ reformulations) · step-back (question plus générale). Chacune coûte un appel au LLM par requête.

### Recherche agentique
- Workflow fixe = mêmes étapes pour chaque requête. Agent = le LLM choisit ses outils et boucle.
- Boucle simple : rechercher → évaluer → (reformuler → rechercher)* → générer.
- **A-RAG** : `keyword_search` (exact, pondéré par la longueur) · `semantic_search` (niveau phrase) · `chunk_read` (fragment complet ±1). Les extraits d'abord = **divulgation progressive**.
- Borner le nombre d'étapes ; si le contexte est insuffisant, **le dire**, ne jamais inventer.

---

## Glossaire (FR → EN)

| Français | English | Définition |
|---|---|---|
| fragment, segment | chunk | morceau de document indexé comme une seule unité de recherche |
| découpage | chunking | division des documents en fragments |
| plongement (vectoriel) | embedding | représentation vectorielle d'un texte |
| bi-encodeur | bi-encoder | encode la requête et le document séparément |
| encodeur croisé | cross-encoder | note le couple (requête, document) conjointement |
| recherche dense / vectorielle | dense retrieval | classement par similarité des plongements |
| recherche lexicale / creuse | lexical / sparse retrieval | classement par termes partagés (BM25) |
| index inversé | inverted index | terme → liste des documents qui le contiennent |
| fréquence du terme | term frequency (tf) | nombre d'occurrences d'un terme dans un document |
| fréquence inverse de document | inverse document frequency (IDF) | poids de rareté d'un terme dans le corpus |
| saturation | saturation | gain décroissant des termes répétés ($k_1$) |
| normalisation par la longueur | length normalization | pénalité pour les documents longs ($b$) |
| recherche hybride | hybrid search | dense + lexicale, fusionnées |
| fusion de classements | rank fusion | fusion de plusieurs listes classées (RRF) |
| reclassement | reranking | réordonnancement des candidats par un modèle plus puissant |
| fragment de référence | golden chunk | le fragment dont on sait qu'il contient la réponse |
| rappel@k | recall@k | part des fragments pertinents trouvés dans le top-k |
| taux de succès@k | Pass@k / hit rate | part des requêtes ayant un fragment pertinent dans le top-k |
| mise en cache du prompt | prompt caching | réutilisation d'un préfixe de prompt déjà traité d'un appel à l'autre |
| divulgation progressive | progressive disclosure | d'abord les extraits, le texte complet à la demande |
| question multi-sauts | multi-hop question | nécessite d'enchaîner des faits issus de plusieurs passages |
| ancrage (dans les sources) | grounding | réponse étayée par les éléments retrouvés |
