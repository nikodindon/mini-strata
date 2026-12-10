# Roadmap technique — Mini-Strata

> Plan de recherche, non contrat de performance. Les cases cochées signifient qu'un essai a été exécuté, pas que la parité numérique est acquise. Les interfaces proposées sont des esquisses, pas des options actuellement disponibles.

## R0 — Consolider le socle Qwen3.6

- [x] Compiler et exécuter le moteur historique Strata v0.2.15 avec MMQ sur Pascal sm_61.
- [x] Ajouter IQ3_XXS down, réduire les buffers d'attention et protéger les soustractions de tailles.
- [x] Supprimer facultativement le bloc MTP inutilisé.
- [x] Publier les trois patches historiques et préserver leur provenance.
- [x] Compiler sur Turing sm_75 et exécuter Ornith IQ3_XXS.
- [x] Tester localement la déquantification générique des projections FP32 via ggml (publication à confirmer).
- [ ] Rendre explicites les dépendances CMake de ggml-base, y compris les builds sans pool CPU si supportés.
- [ ] Vérifier bornes des types, géométrie des blocs, taille des données et valeurs finies ; conserver les chemins F32/F16/BF16/Q8 existants.
- [ ] Valider logits sur tokens fixes, prefill vs decode token par token, MMQ vs grouped vs llama.cpp ; mesurer cosine, erreur absolue, top-k et divergences ; comparer aux variations normales de précision.
- [ ] Tester génération réelle, arrêt, reprise, tool calls et cohérence sur code.
- [ ] Ajouter tests de non-régression, capture de logs et configuration reproductible.

**Critère de sortie :** aucun NaN/Inf, pas de régression inexpliquée de logits ou de qualité ; tests répétables sur les deux machines. Un code retour 0 ne suffit pas.

## R1 — Performance MoE et campagne Ornith

| Machine | Modèles | Cible exploratoire |
|---|---|---|
| Nitro, Pascal 4 Gio / 16 Go | Qwen3.6 UD-IQ2_XXS, Ornith IQ1_M/IQ2_M si compatibles et disponibles | 150–200 t/s PP, 20–25 t/s TG |
| Desktop, Turing 4 Gio / 32 Go | Ornith IQ3_XXS puis IQ2_M, APEX-i-mini, IQ3_S, IQ3_M, CRACK-Q3_K_M, Q4_K_M | 200–250 t/s PP, 30–40 t/s TG |

Les objectifs ne sont ni acquis ni nécessairement simultanés ; le modèle exact, le contexte et les quantifications devront figurer dans chaque résultat.

- [ ] Comparer exactement le même GGUF sur Pascal/Turing et llama.cpp (commit épinglé, même PP/TG, contexte, quantification KV).
- [ ] Mesurer MMQ, native INT8 (si formats couverts), grouped ; profils CUDA et temps par couche.
- [ ] Étudier le choix des tuiles MMQ sur Turing TU116, notamment DP4A vs MMA. Vérifier les instructions réelles et la cohérence des dispatchs hôte/device et des tailles de mémoire partagée ; ne pas supposer que sm_75 garantit un chemin optimal.
- [ ] Mode expérimental DP4A compilé pour sm_75, dans un build séparé ; tests numériques avant comparaison.
- [ ] Balayer chunks 128/256/512/1024, slots et workers CPU (Nitro 3–4, desktop 5–8 à mesurer).
- [ ] Tester budget swaps 512/1024 puis adaptatif ; mesurer coût des copies, hits et vitesse soutenue.
- [ ] Corriger le biais de parcours par couche et la décroissance inégale des scores ; comparer round-robin et classement global par gain attendu.
- [ ] Exploiter les compteurs de routage déjà collectés au prefill pour préchauffer le cache ; éviter de compter les drafts rejetés.
- [ ] Allocation non uniforme par couche, hystérésis, évictions par coût/bénéfice, cache persistant de statistiques anonymes et facultatif.
- [ ] Étudier staging par groupes d'experts, buffers partagés et allocation élastique ; vérifier synchronisation des deux flux CUDA.
- [ ] Tester MTP/DFlash uniquement si supportés par modèle et moteur, mesurer tokens acceptés et coût total.

## R2 — Adaptive Context Engine

Le contexte de 262 144 tokens est un objectif d'usage agentique, non une exigence de tous les modèles. Respecter la limite native et les paramètres RoPE de chaque GGUF. Le moteur historique n'a actuellement qu'un KV FP32. Le moteur moderne a déjà démontré une allocation 32K en Q4 sur le Nitro, mais seulement PP2048/TG256.

Pour Qwen3.6, 10 couches attention, 2 têtes KV, dimension 256, hors MTP : taille K+V brute par token = 10 × 2 × 2 × 256 × octets/élément. Q4_0 = 18 octets par bloc de 32, Q8_0 = 34. À 262144 tokens : FP32 10 Gio, FP16 5 Gio, Q8_0 2,656 Gio, Q4_0 1,406 Gio. Hors alignements, états GDN, buffers et métadonnées. Ne pas extrapoler cette géométrie à Qwen4.

### R2a — Capacité et attention exacte
- [ ] Porter Q4_0/Q8_0 du moteur moderne avec formats, rotations éventuelles et kernels compatibles sm_61/sm_75.
- [ ] Éliminer les grosses allocations proportionnelles au contexte quand possible (split-K, tuiles bornées, garde de taille de ligne de scores).
- [ ] KV par pages allouées à la demande ; budget VRAM dynamique avec marge CUDA ; récupérer des slots experts au fur et à mesure, sans OOM ni oscillations.
- [ ] Offload sélectif du KV en RAM épinglée ; tester streaming par blocs avec chevauchement transferts/calcul.
- [ ] Attention hybride exacte : GPU sur pages résidentes, CPU AVX2 sur pages RAM ; retourner par tête maximum m, somme exp l et somme pondérée u, fusion stable m=max(mA,mB), l=exp(mA-m)*lA+exp(mB-m)*lB, u idem, sortie u/l. Appliquer masque causal et GQA de manière identique. Parité à quantification identique.
- [ ] Mesurer bande passante réellement effective et réutilisation des K/V entre têtes ; choisir CPU/GPU selon coût mesuré, pas seulement la récence.
- [ ] Comparer placement VRAM intégral, RAM intégral, hybride, streaming ; à 256K, retransférer 1,406 Gio par token via PCIe à 13,8 Go/s coûte ~109 ms hors calcul (plafond idéal ~9,1 t/s).

### R2b — Sessions agents
- [ ] Réutiliser le plus long préfixe tokenisé identique ; clés de cache incluant modèle, template, tokenizer et paramètres pertinents.
- [ ] Checkpoints GDN et KV, restauration/rollback, invalidation après édition ou compression du prompt, libération des pages devenues inutiles.
- [ ] Tester les compressions successives OpenCode, appels d'outils volumineux, préfixes partagés et reprise après erreur.
- [ ] MTP/vérification groupée pour amortir certaines lectures KV ; mesurer acceptation et coût complet.

### R2c — Recherche optionnelle avec compromis qualité
- [ ] Quantification mixte K/V et par âge ou importance (Q8/Q4 puis formats plus compressés), mesurer rappel et code.
- [ ] Attention sélective par pages (inspiration QUEST) : score de pertinence, fenêtres récentes et pages d'instructions, budget configurable, repli exact. Ne pas assimiler un contexte stocké à un contexte effectivement consulté.
- [ ] Évaluer retrieval long contexte, dépendances de code anciennes, multi-hop, tâches agentiques et qualité de compression. Mode approximatif opt-in, jamais activé silencieusement.

**Matrice :** contextes réellement remplis 2K, 8K, 32K, 64K, 128K, 256K ; PP, TTFT, TG soutenu, RAM/VRAM, taux de cache, qualité. Objectif desktop exploratoire : 15–20 t/s à 256K, non démontré. Sur Nitro, privilégier d'abord capacité stable et débit mesuré.

## R3 — Qwen4 et stockage hiérarchique

Le moteur historique q36 ne prend pas en charge Qwen4. Importer une base moderne épinglée après audit des licences, géométrie PLE/Engram, formats et chemins CUDA. Réutiliser les mécanismes upstream effectivement présents, sans présumer que toutes les combinaisons fonctionnent sur Pascal.

- [ ] R3.0 : inventorier le GGUF Qwen4, tailles exactes des poids denses, experts, PLE, KV et buffers ; vérifier espace disque avant copie.
- [ ] R3.1 : importer la base moderne dans une branche dédiée, adapter sm_61/sm_75, vérifier les kernels et la parité. Comparer à llama.cpp.
- [ ] R3.2 Performance : Qwen4 entièrement résident si quantification compatible ; desktop IQ1_M/IQ2_XS/IQ2_M disponibles, choisir après inventaire.
- [ ] R3.3 Hybrid : experts tous en RAM, PLE/Engram partiellement en RAM et SSD, lookup à la demande, cache de lignes indépendant, déduplication et regroupement des lectures de prompt ; comparer mmap/lazy existant.
- [ ] R3.4 Extended : budget RAM explicite, experts froids sur SSD, cache GPU/CPU/SSD, chargements asynchrones bornés, prefetch des experts probables et coût d'une mauvaise prédiction.
- [ ] R3.5 : gérer tailles de staging, éventuellement par expert plutôt que couche entière ; éviter double copie inutile, contention avec KV et cache système.
- [ ] R3.6 : instrumentation hits RAM/VRAM, octets lus par token, latence p50/p95, page faults, IOPS, profondeur de file, erreurs I/O, préchargements inutiles. Pas de promesse de vitesse à partir du débit séquentiel annoncé.

**Cibles :** Nitro Qwen4 Q3 avec PLE et éventuellement experts froids sur SSD SATA ; desktop Qwen4 Q4 (Q5 exploratoire) avec experts résidents si possible et PLE partiellement sur SSD. Aucun de ces chargements n'est validé dans notre moteur à ce stade. Ne pas confondre nombre de paramètres actifs et poids denses. Les MoE 70–120B sont hors priorité : leur faisabilité dépend de la géométrie, du volume d'experts activés et de la latence SSD.

## R4 — Serveur et ergonomie

- [ ] API compatible OpenAI, streaming, annulation, templates exacts, tool calls, erreurs explicites.
- [ ] Sélection explicite des modes Performance/Hybrid/Extended ; auto facultatif avec plan mémoire affiché et confirmation avant recours au SSD.
- [ ] Limites mémoire et repli contrôlé ; ne pas épuiser le disque système ni déclencher le swap non maîtrisé.
- [ ] Profils Pascal/Turing reproductibles, logs structurés, tests OpenCode en sessions réelles.
- [ ] Documentation utilisateur, scripts de benchmark, CI CPU et tests GPU manuels, attribution upstream.

## Branches et gouvernance

| Branche | Statut / création |
|---|---|
| main | Documentation et décisions, existe |
| experimental/pascal-iq2-mmq | Socle historique, existe ; poursuivre les patches Ornith et validations ici |
| experimental/turing-dp4a | Créer depuis le socle historique au premier patch de dispatch |
| experimental/adaptive-context | Créer après stabilisation du chargeur et choix de base KV |
| experimental/qwen4-tiered-storage | Créer depuis une base moderne épinglée au moment de l'import, pas depuis q36 par défaut |

Ne pas créer de branches vides prématurément. Les chantiers n'ont pas tous le même ancêtre ; conserver historique et licences, petits commits testables, aucun GGUF ni log privé dans Git. Ne pas fusionner automatiquement les historiques indépendants de main et du moteur.

## R5 — Catalogue multi-modèles et extensibilité

Après stabilisation d'Ornith et du moteur Qwen4, étudier une interface commune pour les architectures, chargeurs GGUF, kernels, routage MoE, gestion KV/états récurrents, stockage et templates agentiques. Ne pas imposer une abstraction coûteuse au chemin chaud avant de disposer de plusieurs backends validés.

| Modèle | Intérêt | Priorité |
|---|---|---|
| Ornith 1.5 35B-A3B IQ3_XXS | Référence fixe du sprint desktop | Immédiate |
| Qwen3.6 35B-A3B | Témoin de parité et de portabilité des optimisations | Immédiate |
| Qwen4 35B | PLE/Engram et stockage hiérarchique | R3 |
| Laguna XS 2.1 | Candidat programmation agentique | À évaluer |
| Nemotron 3.5 Lightning 30B-A3B | Candidat architecture hybride et contexte long | À évaluer |
| LFM2.5 24B-A2B | Candidat faible coût actif, notamment Nitro | À évaluer |

Ces candidats ne sont pas déclarés compatibles : vérifier les model cards, licences, géométrie, formats GGUF, contexte natif et kernels au moment de leur intégration. Comparer qualité sur tâches OpenCode, mémoire réelle, PP/TG, TTFT et stabilité. Prévoir un registre de capacités par backend, une découverte des GGUF locaux et des profils matériels ; refuser explicitement les architectures non prises en charge. Aucun nouveau téléchargement ou portage pendant le sprint Ornith IQ3_XXS. Ne créer une branche par architecture qu'au premier patch concret.
