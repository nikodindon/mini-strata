# Mini-Strata · Feuille de route Qwen4 35B

**GTX 1650 SUPER 4 Go · SM75 · Ryzen 5 1600 AF · 32 Gio de RAM · Linux**

[Accueil](../README.md) · [Développement](https://github.com/nikodindon/mini-strata/tree/dev/qwen4-sm75) · [Mesures et protocole](https://github.com/nikodindon/mini-strata/blob/dev/qwen4-sm75/docs/MINI_STRATA_QWEN4_SM75.md)

## Le défi du million

**Faire tenir une session de 1 048 576 tokens, retrouver des informations éloignées et poursuivre la génération sur une carte de 4 Go.** Toute décision de développement sera évaluée sur Qwen4-35B-A3B IQ2_M. Ornith reste le témoin historique. Les autres modèles, GPU et interfaces généralistes sortent du programme actif.

Le modèle déclare cette longueur d’entraînement. La sonde CUDA actuelle s’arrête à 128 positions. Entre les deux, trois difficultés se cumulent. Il faut loger les états en mémoire, rester assez rapide sur PCIe et conserver la qualité de sélection de l’attention. On publiera le dernier palier réellement validé pour chacune de ces contraintes.

## Point de départ · décembre 2026

- [x] Inventaire du GGUF et référence CPU sur 128 positions de texte.
- [x] Routeur parallèle et recombinaison native des résidus. Parité binaire avec leurs témoins respectifs.
- [x] Chronométrage des experts et comparaison CPU en parallèle du GPU. Le GPU produit les logits de référence.
- [ ] Résoudre ou caractériser les écarts avec llama.cpp. Sur la séquence de référence, le premier choix concorde à 114 positions sur 128.
- [ ] Lever la limite de la sonde courte et mesurer une vraie génération.

Le témoin actuel traite environ 15 positions/s sur entrées imposées. Les 18,53 tokens/s de llama.cpp b13599 ont été obtenus en génération sur 2 783 tokens avec un contexte alloué de 50 176. Ces deux chiffres mesurent des tâches différentes. Le pic historique de 40,1 tokens/s concerne Ornith sur une séquence courte.

## V7 · Réduire le temps par token

| Étape | Travail | Critère de décision |
|---|---|---|
| 7.0 | Comparer entrées imposées et génération libre, déterminer la première divergence, vérifier EOS, réinitialisation et reprise | Même GGUF, même séquence et mêmes paramètres documentés pour chaque comparaison |
| 7.1 · en cours | Épingler uniquement les poids des experts routés. Garder la grande table PLE en mémoire ordinaire | Mesurer le temps complet du calcul, les octets épinglés et la pression RAM. Exiger les mêmes routes et logits |
| 7.2 | Préparer deux buffers de transfert et calculer les experts résidents pendant les copies | Protéger les emplacements encore lus, mesurer l’attente résiduelle et vérifier l’ordre de réduction |
| 7.3 | Grouper les huit experts, fusionner Gate/Up/SwiGLU et évaluer DP4A et les formats d’activation | Compter les lancements CUDA, isoler préremplissage et décodage, contrôler chaque format IQ |
| 7.4 | Rejouer les décisions du cache hors ligne, puis tester les meilleures politiques sur la carte | Comparer coût par token, Mio transférés et évictions à budget égal |
| 7.5 | Conserver les identifiants, les décisions de cache et les activations sur GPU entre opérations compatibles | Mesurer les synchronisations et le débit à qualité égale |

**Cibles de génération courte** — rejoindre 22 tokens/s, puis 30. Explorer 40 et 50 sans extrapoler aux grands contextes. Réserver un essai CPU avec découpage par lignes, activation Q8_K partagée, buffers réutilisés et 3 à 6 threads. Le premier essai à cinq threads par experts entiers a fini en retard sur environ 95 % des lots. Comparer à nouveau le temps CPU et les sorties individuelles avant toute substitution.

### Quels experts méritent la VRAM ?

1. Rejouer les mêmes traces à froid et à chaud. Comparer LRU global, LRU par couche et fréquence avec décroissance (CRF, huit classes, demi-vie de 128 tokens).
2. Estimer la réutilisation sur 16, 128 et 1 024 tokens et sur la session. Mesurer le temps de transfert réellement visible après recouvrement.
3. Classer les candidats selon la probabilité de réutilisation multipliée par le temps évitable et divisée par leur taille. Déduire le coût de remplacement avant admission.
4. Essayer un espace de transit pour les experts ponctuels. Garantir une voie d’exécution aux couches peu fréquentes et redistribuer le surplus aux couches les plus rentables.
5. Séparer les traces d’apprentissage et d’évaluation. Tester code, conversation et changements de sujet. Le routeur garde le dernier mot sur les huit experts exécutés.

## V8 · Attention QSA et cache KV hybride

Qwen4 combine 30 couches récurrentes GDN et 10 couches d’attention QSA. L’indexeur note des groupes de quatre positions. Il peut retenir 512 groupes, plus la fin incomplète. Le calcul du score reste sensible à la longueur du contexte.

| Étape | Livrable | Validation |
|---|---|---|
| 8.0 | Passer de l’attention dense courte à QSA sur GPU, avec préremplissage par blocs | Tester 127/128/129 et 2 047 à 2 053 positions, y compris les groupes incomplets et la première exclusion |
| 8.1 | KV Q4_0 de référence, puis portage Turbo3 à 14 octets pour 32 valeurs | Mesurer la dérive des logits et le rappel face au KV de référence |
| 8.2 | Une clé regroupée par groupe terminé, clés brutes de la fin en construction, indexeur Q8_0 | Comparer les groupes retenus, les égalités, RoPE et la restauration après coupure de groupe |
| 8.3 | Historique complet en RAM, pages récentes et réutilisées sur GPU, transferts ciblés à double buffer | Comparer la même quantification en tout GPU et en hybride. Mesurer les octets inutiles par groupe demandé |
| 8.4 | Qualification à 32K, 64K, 128K et 256K | Publier résultats, échecs et mémoire maximale par palier |

Tester d’abord la pagination à format identique pour isoler les erreurs de placement. Les pages de 256 tokens d’Ornith peuvent rester une unité d’allocation. Transférer des sous-groupes contigus évitera de lire 256 positions pour quatre utiles. Préserver les données nécessaires aux retours arrière, changements de préfixe et checkpoints en RAM.

### Budget de stockage à vérifier

Hypothèse mono-session avec 32 768 positions Turbo3 sur GPU, historique complet Turbo3 en RAM et indexeur regroupé Q8_0 sur GPU. Les colonnes de mémoire sont en Mio.

| Contexte | KV et indexeur Q4_0 classiques en VRAM | Historique Turbo3 en RAM | KV résident GPU | Indexeur compact GPU | Total GPU projeté |
|---:|---:|---:|---:|---:|---:|
| 32 768 | 225 | 140 | 140 | 10,625 | 150,625 |
| 65 536 | 450 | 280 | 140 | 21,25 | 161,25 |
| **131 072** | 900 | 560 | 140 | 42,5 | **182,5** |
| **262 144** | 1 800 | 1 120 | 140 | 85 | **225** |
| 524 288 | 3 600 | 2 240 | 140 | 170 | 310 |
| **1 048 576** | **7 200** | **4 480** | **140** | **340** | **480** |

Par position, le KV principal Turbo3 coûte 10 × 2 × 2 × 256 × 14/32 = 4 480 octets. L’indexeur compact coûte en moyenne 10 × 128 × 34/32 ÷ 4 = 340 octets. La référence Q4_0 utilise 7 200 octets avec l’indexeur observé.

**Les 480 Mio ne couvrent que ces deux structures.** Ajouter poids, états récurrents, experts, activations, tables de pages, rotations, buffers de transfert, allocations CUDA et réserve graphique. À un million, les 4,375 Gio d’historique s’ajoutent à une charge hôte déjà proche de 23 Gio si le tronc complet reste en RAM. Mesurer la marge réelle au chargement et pendant le préremplissage. Libérer les copies hôtes devenues inutiles avant d’augmenter le contexte. Éviter la pagination disque.

## V9 · Partager la mémoire et pousser le contexte

- **9.0** — mesurer la VRAM libre avec et sans bureau. Réserver les poids et états permanents, puis arbitrer entre pages KV, cache d’experts et buffers temporaires. Récupérer les zones de préremplissage après leur dernier lecteur et les restituer avant le prochain lot.
- **9.1** — tester la prédiction des transitions entre couches et le préchargement quand le bus est libre. Comptabiliser les prédictions inutiles. Les profils persistants seront facultatifs, locaux, liés au modèle et sans texte des requêtes.
- **9.2** — évaluer CUDA Graphs, sélection du prochain token sur GPU et MTP séparément. Mesurer les tokens acceptés et le coût de vérification.
- **9.3** — remplir 524 288 puis **1 048 576** positions, génération comprise. Tester la reprise de session et la stabilité de la RAM. Conserver un palier inférieur utilisable si le temps de réponse ou la qualité se dégrade.

## V10 · Utilisation quotidienne

Serveur local compatible OpenAI, streaming, outils OpenCode, sauvegarde et reprise. Le moniteur distinguera mémoire allouée et utilisée, temps avant le premier token, débits, transferts PCIe, mémoire hôte, pages KV et experts résidents. Cible exploratoire de préremplissage de 150 à 250 tokens/s avec longueur et taille de lot publiées.

## Comment valider un palier

- Consigner les commits, le modèle, les quantifications, le contexte réellement rempli, le lot, les threads et l’état du bureau. Utiliser un échauffement, alterner les variantes et répéter au moins cinq fois pour une décision finale. Rapporter médiane et latence p95.
- Tester les recherches en début, milieu et fin de contexte, les questions à plusieurs indices et une tâche de code vérifiée par exécution. Garder une réserve pour la réponse dans la limite annoncée.
- Pour une modification de placement, exiger des routes et logits identiques à format égal. Pour une nouvelle quantification, publier la dérive, le recouvrement des sélections et les résultats des tâches.
- Refuser une validation fondée sur la seule allocation. Publier le dernier palier stable avec son débit, sa qualité et ses pics RAM/VRAM.

[Historique Turbo3](https://github.com/nikodindon/mini-strata/blob/experimental/hybrid-kv/docs/MINI_STRATA_V5_HYBRID_VALIDATION.md) · [Cache MoE llama.cpp](https://github.com/ggml-org/llama.cpp/blob/06a0bf6714f1b4192af5a0e7e777dbedd699f95b/docs/moe-cache.md) · [HiSparse](https://arxiv.org/abs/2608.07009) · [MoE-CORE](https://arxiv.org/abs/2610.01950)
