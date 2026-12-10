# Journal expérimental — Mini-Strata

Archive des expériences Pascal et de la restauration MMQ, 10 décembre 2026. Les résultats sont synthétiques et la parité numérique reste à établir. Voir le [README](../README.md) pour la stratégie actuelle.

## Journal de recherche

### 1 — Faire fonctionner mini_strata moderne sur Pascal

Compilation CUDA sm_61 avec CUDA 12.0, g++-12, STRATA_EXPERIMENTAL_SM60 et STRATA_NATIVE_EXPERTS. Vérification des cubins par cuobjdump. Correction d'un pourcentage non échappé dans le printf de l'aide du moteur générique (3% → 3%%). Construction ciblée de strata et strata-q36 pour éviter un problème indépendant de test oracle ggml.h.

Le modèle choisi est Qwen3.6-35B-A3B-MTP en UD-IQ2_XXS (Unsloth). Les trois tenseurs d'experts MTP du GGUF sont convertis en Q8_0 par terminal/tools/build_mq8.py pour satisfaire le moteur ; cette conversion ne restaure pas la précision initiale. Le reste du modèle ne change pas.

| Fichier | Taille |
|---|---:|
| GGUF original | 11 819 399 456 octets |
| GGUF mq8 | 12 383 533 344 octets |

SHA256 original vérifié : `627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203`.

Le premier chargement avec environnement graphique échoue par OOM RAM. Après arrêt de l'affichage, des conteneurs et de services résidents, environ 14 Gio sont disponibles : les 10,06 Gio d'experts tiennent dans l'arène RAM épinglée.

### 2 — Exploration du moteur moderne

Les premiers essais donnent environ 22,5 t/s en PP32 et 11,9 t/s en TG16 sans cache. Un cache demandé de 1,4 Gio (réel 1,10 Gio, 28 slots) monte à 52,8 t/s en PP32 et 22,2 t/s en TG16. Ces prompts très courts ne sont pas comparables aux tests ultérieurs.

Avec PP512/TG128, contexte 2048 et KV q4_0, chunk 128, cache réel 1,06 Gio : 72,2 t/s prefill et 17,9 t/s decode en moyenne. Chunk 512 : 76,9 / 17,7 t/s. Un essai avec 32K de capacité de contexte réussit (PP2048/TG256 : 49,8 / 13,2 t/s) ; cela valide l'allocation de 32K, pas une inférence à contexte entièrement rempli.

Essais également menés : Q8 packed, Q8 SM60, MTP2, retrait MTP, chunk 128/256/512, 2/3/4/6/8 workers CPU, slots forcés. Quatre workers donnent le meilleur résultat dans la série contrôlée sur le portable. Les variantes Q8 SM60 et MTP2 n'ont pas montré de gain dans les essais concernés.

### 3 — Pourquoi le prefill moderne reste limité

Le moteur moderne choisit les kernels native grouped : aucun staging de prompt MMQ. Les experts gate/up du GGUF sont IQ2_XXS (et IQ2_S sur une couche), les down IQ3_XXS (37 couches) ou IQ4_XS (3 couches). Les types down 18 et 23 ne sont pas pris en charge par le chemin native INT8 étudié. Ajouter simplement les types à une whitelist ne suffirait pas : il manque des implémentations adaptées.

Les sources et le build Ninja montrent mmq_absent.cpp, avec built() retournant false. La voie MMQ llama.cpp historique a été retirée à partir de Strata 0.2.16 d'après la documentation du projet. D'où l'expérience avec v0.2.15, qui conserve les kernels MMQ et permet leur compilation Pascal.

### 4 — Réactiver le MMQ historique

Le build v0.2.15 avec STRATA_MMQ=ON et architecture 61 réussit. Les cubins sm_61 et les instructions IDP.4A.S8.S8 (DP4A) sont présents dans libstrata_mmq.a.

Le moteur refuse d'abord le GGUF : IQ3_XXS down n'est pas activé dans STRATA_D_FMTS. Le patch ajoute X(18) aux deux variantes de cette macro ; Fmt<18> existe déjà. Recompilation réussie, puis sélection effective annoncée : prompt experts on MMQ (int8).

### 5 — Faire tenir le MMQ dans 4 Gio

Même avec zéro slot, le moteur réclame 1634 Mio de buffers hybrides pour seulement 1361 Mio libres. Le staging est dimensionné sur deux exemplaires de la plus grosse couche, ici le MTP Q8_0 (816 Mio par couche).

Les buffers d'attention originaux utilisent 64 Mio d'éléments FP32 + FP16, soit 384 Mio. Nous réutilisons shrink_att() : 16 Mio d'éléments (96 Mio) reste trop juste ; 2 Mio d'éléments (12 Mio) débloque le premier benchmark. Deux soustractions size_t susceptibles de déborder sous 16 Mio d'éléments sont protégées.

Le seuil hybride est ramené à 8 lignes : les chunks de plus de 8 lignes peuvent emprunter le chemin MMQ plutôt que CPU/cache. Le premier benchmark PP256/TG64 passe avec code 0.

| Chunk | Prefill moyen | Decode moyen | Cache |
|---:|---:|---:|---:|
| 32 | 39,0 | 14,60 | 0 |
| 64 | 74,93 | 14,43 | 0 |
| 128 | 107,33 | 13,53 | 0 |
| 256 | OOM | — | 0 |

### 6 — Supprimer le bloc MTP inutilisé

Le chargeur historique conserve le MTP même avec --mtp 0. Un patch optionnel inspiré du moteur moderne permet de ne pas charger le bloc du tout (m.has_mtp=false), avec refus si des drafts MTP sont demandés.

Résultats : staging 1,59 → 0,59 Gio, experts RAM 10,06 → 9,27 Gio, poids GPU 1,68 → 1,65 Gio. Le double buffering est conservé.

| Chunk | PP1024, trois passes | PP moyen | TG128, trois passes | TG moyen |
|---:|---|---:|---|---:|
| 128 | 105,6 / 105,5 / 105,1 | 105,4 | 13,0 / 12,2 / 12,0 | 12,40 |
| 256 | 137,1 / 137,4 / 135,8 | 136,77 | 11,5 / 11,2 / 10,8 | 11,17 |
| 512 | 169,5 / 167,5 / 164,9 | 167,30 | 11,8 / 11,4 / 11,1 | 11,43 |
| 1024 | 202,0 / 198,3 / 194,4 | **198,23** | 11,5 / 11,2 / 11,0 | 11,23 |

Contexte 2048, aucun cache GPU, MTP désactivé, quatre workers. Un gain de près de 88 % entre chunk 128 et 1024 dans ce protocole.

### 7 — Combiner MMQ et cache dynamique

| Slots/couche | Cache Gio | PP1024 moyen | TG128 moyen | Entrées hybrides GPU |
|---:|---:|---:|---:|---:|
| 0 | 0 | 167,30 | 11,43 | 0 % |
| 10 | 0,36 | 168,77 | 11,60 | 8,0 % |
| 15 | 0,54 | 166,40 | 11,37 | 11,5 % |
| 20 | 0,72 | 163,70 | 12,10 | 15,1 % |

Chunk 512, contexte 2048. Avec 20 slots, PP512/TG1024 donne 26,9 % d'entrées GPU et 14,8 / 12,4 / 10,9 t/s decode. La durée du decode et le throttling influencent les résultats.

Le code confirme que le prefill MMQ collecte déjà les compteurs de routage. Le problème n'est donc pas leur absence. L'algorithme parcourt les couches depuis la première, avec seulement 8 remplacements globaux par rééquilibrage périodique (32 tokens en decode) ; les couches non parcourues ne voient pas non plus leurs scores décroître à cet appel. Le même biais potentiel existe dans le moteur moderne.

### 8 — Augmenter le budget de remplacement

Dernière expérience : même configuration, 20 slots, chunk 512, contexte 2048, PP512/TG256, trois passes. Seul le plafond de remplacements par appel change.

| Budget | PP moyen | TG moyen | TG par passe | Hits GPU | Remplacements | Temps CPU cumulé |
|---:|---:|---:|---|---:|---:|---:|
| 8 | 170,17 | 11,67 | 10,8 / 12,4 / 11,8 | 8,1 % | 216 | 41 371 ms |
| 32 | 165,73 | 12,53 | 12,8 / 12,5 / 12,3 | 13,3 % | 864 | 36 346 ms |
| 128 | 161,47 | 13,10 | 13,6 / 13,0 / 12,7 | 25,1 % | 3456 | 33 066 ms |
| 256 | 158,53 | **14,50** | 15,5 / 14,9 / 13,1 | **45,3 %** | 4498 | 26 140 ms |

Le budget 256 améliore le decode moyen de 24,3 %, la part GPU de 37,2 points et réduit le temps CPU cumulé de 36,8 % par rapport à 8. Le prefill moyen baisse de 6,8 %. Le budget n'est pas forcément le seul facteur causal de la variation de débit (température, fréquences et routage peuvent varier). Les compteurs GPU/CPU concernent le chemin hybride, et excluent les entrées MMQ streamées : ne pas comparer directement aux compteurs du moteur moderne.

## Architecture actuelle

```mermaid
flowchart LR
    D[GGUF sur disque] -->|Chargement initial| R[RAM épinglée : tous les experts 9.27 Gio]
    D -->|Poids denses| G[GPU : poids denses 1.65 Gio]
    R -->|PCIe par couche| S[Staging MMQ double 0.59 Gio]
    S --> P[Prefill GPU MMQ]
    R -->|Experts chauds| C[Cache GPU 0.72 Gio / 20 slots]
    C --> H[Decode hybride]
    R -->|Experts absents du cache| U[Pool CPU]
    U --> H
    P -->|Statistiques de routage| B[Rééquilibrage du cache]
    B --> C
```

Les valeurs sont celles du prototype sans MTP, 20 slots. Le KV cache, activations, buffers d'attention, espaces de travail et allocations CUDA s'ajoutent à ce budget.

## Reproduction — prototype historique

Les commandes ci-dessous utilisent directement notre branche publiée, qui contient les patches expérimentaux.

```bash
git clone --branch experimental/pascal-iq2-mmq https://github.com/nikodindon/mini-strata.git strata-legacy-mmq
cd strata-legacy-mmq

cmake -S . -B build-sm61-mmq -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_MMQ=ON \
  -DSTRATA_MMQ_KQUANTS=ON \
  -DSTRATA_MMQ_TQ_OVERLAY=OFF \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build-sm61-mmq --target strata-q36 -j 4
```

Modèle : [Unsloth Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF). Utiliser le même fichier mq8 converti pour les comparaisons.

### Configuration mixte actuelle

```bash
MODEL=/path/to/Qwen3.6-35B-A3B-UD-IQ2_XXS.mq8.gguf

STRATA_Q8_PACKED=0 \
STRATA_Q36_LOW_VRAM=1 \
STRATA_Q36_ATT_SCORE_M=2 \
STRATA_Q36_NO_MTP_BLOCK=1 \
STRATA_Q36_SWAP_BUDGET=256 \
./build-sm61-mmq/strata-q36 \
  --model "$MODEL" \
  --max-context 2048 \
  --chunk 512 \
  --hybrid-rows 8 \
  --expert-slots 20 \
  --pool-workers 4 \
  --mtp 0 \
  --bench-pp 512 \
  --bench-tg 256
```

Pour reproduire le record prefill : chunk 1024, PP1024, TG128, remplacer --expert-slots 20 par --expert-vram 0 ; omettre la variable de budget.

### Variables expérimentales

| Variable | Rôle |
|---|---|
| STRATA_Q36_LOW_VRAM | Active le redimensionnement de l'attention après init |
| STRATA_Q36_ATT_SCORE_M | Capacité en millions binaires d'éléments ; 2 = 12 Mio pour les deux buffers |
| STRATA_Q36_NO_MTP_BLOCK | Ne charge pas le bloc MTP ; nécessite --mtp 0 |
| STRATA_Q36_SWAP_BUDGET | Plafond global par appel à rebalance ; défaut historique inchangé si absent |

Les deux switches Low-VRAM et No-MTP sont activés par leur présence, même si leur valeur est 0 : les supprimer avec unset pour les désactiver. La petite taille des scores est réservée aux contextes testés : au-delà il faut garantir la capacité d'une ligne complète de scores et adapter les allocations.

