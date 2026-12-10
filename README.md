# Mini-Strata

**De grands modèles sur de petites cartes graphiques.**  
Un laboratoire d'inférence MoE spécialisé pour les GPU de 4 à 8 Gio, les anciennes architectures CUDA et les longues sessions d'agents de programmation.

![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![CUDA](https://img.shields.io/badge/CUDA-sm__61%20%7C%20sm__75-76B900)
![VRAM](https://img.shields.io/badge/VRAM-4%20GiB-blue)
![Models](https://img.shields.io/badge/models-Qwen3.6%20%7C%20Ornith-purple)
![Roadmap](https://img.shields.io/badge/roadmap-Qwen4%20%7C%20256K-lightgrey)

> **État du projet — 10 décembre 2026.** Prototype expérimental basé sur Strata et ggml. Qwen3.6 et Ornith démarrent et passent les benchmarks synthétiques sur Pascal et Turing. Qwen4, les trois modes mémoire unifiés et le contexte 256K sont des objectifs de développement, pas des fonctionnalités livrées. La validation numérique reste un jalon bloquant.

[Architecture](#architecture) · [Résultats](#résultats) · [Modes mémoire](#trois-modes-mémoire) · [Long contexte](#adaptive-context-engine) · [Roadmap](docs/ROADMAP.md) · [Reproduction](#reproduction) · [Journal historique](docs/RESEARCH-LOG.md)

## Vision

Mini-Strata explore une question : comment utiliser les meilleurs modèles locaux accessibles sur du matériel modeste, sans devoir acheter une carte graphique haut de gamme ni réduire systématiquement la qualité des quantifications ?

Notre priorité est l'usage réel avec des agents tels qu'OpenCode : génération soutenue, prefill rapide, outils, réutilisation des préfixes et contexte étendu. Nous ne cherchons pas à remplacer l'écosystème généraliste de llama.cpp, mais à expérimenter des stratégies spécialisées pour les MoE à faible nombre de paramètres actifs.

Principes :
- Exploiter conjointement GPU, CPU et RAM ; ne recourir au SSD que si le mode choisi le demande.
- Séparer les stratégies de prefill et de decode.
- Préserver les poids quantifiés ; ne pas confondre débit et qualité.
- Adapter cache experts et KV au budget réel, plutôt que réserver toute la VRAM au démarrage.
- Mesurer sur les machines existantes, publier les limites et conserver la provenance du code.

## Résultats

| Machine et modèle | PP moyen (pic) | TG moyen (pic) | Configuration |
|---|---:|---:|---|
| Nitro / Qwen3.6 UD-IQ2_XXS | **198,2 (202,0)** | 11,23 | PP1024/TG128, chunk1024, cache 0 |
| Nitro / même GGUF | 158,53 | **14,50 (15,5)** | PP512/TG256, chunk512, 20 slots, swaps256 |
| Desktop / Ornith IQ3_XXS | 77,73 | 19,23 | PP1024/TG128, chunk512, cache 0 |
| Desktop / Ornith IQ3_XXS | 77,77 | 23,13 (23,4) | PP1024/TG128, chunk512, 15 slots, swaps256 |
| Desktop / Ornith IQ3_XXS | **97,2** | **25,0 (26,3)** | PP1024/TG512, chunk1024, 10 slots, swaps256 |

Vitesses en tokens/s, moyennes de trois passes, contexte alloué 2048 pour ces lignes, MTP retiré. Aucun streaming SSD des experts pendant les essais réussis. Les deux machines n'utilisent pas le même GGUF : les chiffres ne constituent pas une comparaison architecturale contrôlée. Les benchmarks ne valident pas encore la qualité.

### Ce que nous avons appris

- Sur Pascal, le retour au MMQ historique a permis d'atteindre 202 t/s en pointe, avec 4 Gio de VRAM.
- Retirer le bloc MTP inutilisé réduit le staging de 1,59 à 0,59 Gio et l'arène experts de 10,06 à 9,27 Gio.
- Sur Nitro, porter le plafond de swaps de 8 à 256 (même PP512/TG256 et 20 slots) augmente la part GPU de 8,1 à 45,3 % et le decode moyen de 11,67 à 14,50 t/s.
- Ornith nécessite une déquantification de certaines projections SSM vers FP32 ; le patch ggml testé localement permet le chargement de 753 tenseurs et 60 conversions IQ3_XXS, sans réécrire le GGUF.
- Sur desktop, Ornith consomme 1,29 Gio de poids GPU, 11,48 Gio d'experts épinglés et 0,57 Gio de staging. Les 10 slots représentent 0,45 Gio et 24,3 % des entrées hybrides GPU en TG512.
- Le prefill Turing reste en retrait. PCIe 3.0 x16, pics RX 13 819 Mo/s, DDR4-2666 sur deux canaux : pas de bridage évident. Hypothèse à vérifier : dispatch MMQ et tuiles MMA/DP4A sur TU116, indépendamment de la différence IQ2/IQ3.

Les anciens résultats llama.cpp du desktop (souvenir utilisateur : 100–130 PP, 20–25 TG) servent de repère, pas de benchmark contrôlé. La validation utilisera le même GGUF, commit, contexte et protocole.

## Machines de référence

| | Nitro AN515-52 | Desktop |
|---|---|---|
| GPU | GTX 1050 Mobile / Pascal sm_61 | GTX 1650 Super / Turing sm_75 |
| VRAM | 4 Gio | 4 Gio |
| CPU | i5-8300H, 4C/8T | Ryzen 5 1600 AF, 6C/12T |
| RAM | 16 Go (~15,5 Gio utilisables) | 32 Go (~31 Gio utilisables), 4×8 DDR4-2666 |
| Carte mère | Portable Acer | ASUS PRIME B450M-A |
| CUDA | Toolkit 12.0, pilote 580.178.04 | Toolkit 12.8.93, pilote 615.71.09 |
| Compilation | g++-12, Linux Mint 22.3 | g++-13, CMake 3.28.3, Ninja 1.13.1 |
| Stockage | MX500 SATA pour modèles, NVMe ext4 pour sources | Partitions NTFS, build déporté hors racine saturée |
| Usage | Headless pour libérer RAM | Xorg maintenu, llama-server arrêté pendant tests |

Le portable présente des variations thermiques et de fréquence ; nous les documentons sans chercher à modifier davantage le refroidissement. Le desktop a compilé avec succès sur NTFS ; surveiller l'espace libre et déporter TMPDIR sur la partition de travail.

## Architecture

Le socle historique q36 dérive de Strata v0.2.15. Il exploite les kernels MMQ ggml et un driver spécialisé Qwen3.6. Il ne prend pas en charge Qwen4 à ce jour.

```mermaid
flowchart LR
    D[GGUF sur disque] -->|Chargement initial| R[Experts en RAM épinglée]
    D --> G[Poids denses GPU]
    R -->|PCIe par couche| S[Double staging MMQ]
    S --> P[Prefill GPU]
    R --> C[Cache experts GPU]
    C --> H[Decode hybride]
    R --> U[Pool CPU AVX2]
    U --> H
    P --> B[Statistiques de routage]
    B --> C
    H --> B
```

**Prefill :** transfert des experts par couche, double buffering CUDA, réutilisation des poids pour les tokens d'un chunk. **Decode :** experts chauds calculés sur GPU, autres sur CPU, puis fusion des résultats. Le cache évolue selon le routage ; le budget de remplacements est global par appel et les rééquilibrages decode ont lieu tous les 32 tokens. Le prefill collecte déjà des statistiques. Le seuil hybride et le chemin MMQ dépendent du nombre de lignes et des formats compatibles.

Comparé à une configuration llama.cpp historique avec -ngl 999 --n-cpu-moe 40, le placement ressemble à une séparation poids denses/experts, mais le driver et le staging explicites sont différents. Les versions récentes de llama.cpp proposent aussi des mécanismes de cache ; l'avantage de Mini-Strata doit être établi par la mesure.

## Trois modes mémoire

Les trois modes sont une **architecture cible**. Seul le principe du mode Performance est expérimenté dans la branche actuelle.

| Mode | VRAM | RAM | SSD pendant l'inférence |
|---|---|---|---|
| **Performance** | Poids denses, cache experts, KV et buffers | Tous les experts et tables nécessaires | Non prévu |
| **Hybrid** | Idem, budget adaptatif | Tous les experts, cache PLE/Engram et KV | Entrées PLE manquantes |
| **Extended** | Idem, staging borné | Experts chauds/tièdes, caches et KV | Experts froids et PLE |

```mermaid
flowchart TD
    V[VRAM - calcul et caches chauds] <-->|PCIe| R[RAM - experts et contexte]
    R <-->|Hybrid : PLE à la demande| E[SSD - table associative]
    R <-->|Extended : cache misses| X[SSD - experts froids]
```

Les caches d'experts et de PLE doivent être indépendants : les premiers contiennent des matrices coûteuses à lire et à calculer, les seconds des lignes d'embeddings dont la latence et la localité comptent particulièrement. Le stockage hiérarchique s'inspire de Strata moderne ; auditer et réutiliser ses mécanismes avant d'en écrire de nouveaux. Le SSD n'est pas une extension gratuite de la RAM : un cache miss expert peut coûter plusieurs lectures et limiter fortement le decode. Aucun débit SSD théorique ne garantit des tokens/s.

## Modèles : Ornith et Qwen4

| Famille | Nitro | Desktop |
|---|---|---|
| Qwen3.6 UD-IQ2_XXS | Référence validée en benchmark | Comparaison identique prévue |
| Ornith 1.5 35B | IQ1_M/IQ2_M à explorer | IQ3_XXS testé ; IQ2_M, APEX-i-mini, IQ3_S, IQ3_M, CRACK et Q4_K_M à explorer |
| Qwen4 35B | IQ1/IQ2 puis Q3 avec stockage hiérarchique | IQ1/IQ2 puis Q3/Q4, Q5 exploratoire |

Ornith est retenu pour la qualité et la vitesse constatées par l'utilisateur dans ses usages précédents. Ce n'est pas un classement universel des modèles.

Inventaire desktop (tailles arrondies de ls -lh) : IQ1_M 8,6 Gio ; IQ2_M et APEX-i-mini 12 ; IQ3_XXS 14 ; IQ3_S et CRACK-Q3_K_M 16 ; IQ3_M 17 ; Q4_K_M 21. Les formats internes doivent être inspectés, notamment pour les down experts et projections denses. Aucun GGUF n'est distribué.

**Qwen4 :** importer une base moderne dédiée, identifier précisément la géométrie des experts et de la table PLE/Engram. Sur le Nitro, viser Q3 avec SSD SATA pour PLE et éventuellement experts froids ; sur desktop, viser Q4 au-delà de 32 Go de RAM en conservant si possible tous les experts résidents et en streamant seulement la table associative. Les quantifications et capacités sont des cibles, non des résultats. Les modèles MoE 70–120B sont hors priorité.

## Adaptive Context Engine

L'objectif est une capacité jusqu'à 262 144 tokens pour les agents, lorsque le modèle le permet, sans réserver prématurément toute la VRAM ni déporter aveuglément tout le calcul d'attention sur CPU.

### Taille du KV cache Qwen3.6

10 couches d'attention globale, 2 têtes KV, dimension 256 ; 30 couches GDN à état récurrent. Sans MTP ni buffers annexes :

| Contexte | FP32 | FP16 | Q8_0 | Q4_0 |
|---:|---:|---:|---:|---:|
| 32K | 1,25 Gio | 0,625 | 0,332 | 0,176 |
| 128K | 5 Gio | 2,5 | 1,328 | 0,703 |
| 256K | 10 Gio | 5 | 2,656 | **1,406** |

Le moteur historique utilise FP32. Le moteur moderne a réussi une allocation 32K Q4 sur Nitro, mais le contexte n'était pas rempli. Le coût exact inclut aussi GDN, padding, buffers et métadonnées. Qwen4 nécessite un calcul propre à sa géométrie.

### Stratégie proposée

1. **Quantification Q4/Q8 et attention Split-K** : porter les kernels modernes compatibles Pascal/Turing et borner les espaces de travail.
2. **KV paginé et élastique** : allouer au fil des tokens, céder progressivement des slots experts, conserver une marge CUDA et éviter les oscillations.
3. **Attention hybride exacte** : CPU AVX2 sur les pages RAM, GPU sur les pages VRAM, fusion stable des statistiques softmax (max, somme exponentielle, somme pondérée). Tester également le streaming GPU par blocs ; choisir selon bande passante mesurée. Le résultat doit correspondre à l'attention complète au même format, hors arrondis.
4. **Préfixes et checkpoints GDN** : réutiliser uniquement les tokens identiques, restaurer les états cohérents et invalider après modification/compression OpenCode.
5. **Spéculation MTP** : amortir certaines lectures sur plusieurs tokens acceptés, après validation et mesure du taux d'acceptation.
6. **Précision mixte et attention sélective** : expérimenter Q8 récent/Q4 ancien ou sélection de pages inspirée de QUEST, avec repli exact. Modes approximatifs explicitement optionnels et tests de rappel/code obligatoires.

À 256K, retransférer 1,406 Gio de KV par token via PCIe à 13,8 Go/s prendrait environ 109 ms hors calcul ; d'où l'intérêt de ne transférer que les queries et résultats partiels ou de garder le maximum de pages sur GPU. Les performances réelles dépendront aussi du coût CPU.

Voir [le plan technique détaillé](docs/ROADMAP.md#r2--adaptive-context-engine) pour les critères de validation et les formules.

## Roadmap

| Jalon | Chantier | État |
|---|---|---|
| R0 | Socle Pascal/Turing, Ornith, parité numérique | Benchmarks réussis ; validation ouverte |
| R1 | Performance MMQ, DP4A Turing, caches et quantifications | En cours |
| R2 | Adaptive Context Engine, 8K → 256K, sessions agents | Planifié |
| R3 | Qwen4, modes Hybrid et Extended | Planifié |
| R4 | Serveur OpenAI, OpenCode, profils et robustesse | Planifié |

Objectifs exploratoires : 150–200 PP / 20–25 TG sur Nitro ; 200–250 PP / 30–40 TG sur desktop à contexte court ; desktop 15–20 TG à 256K réellement remplis. Ces valeurs ne sont pas garanties, ne constituent pas des résultats acquis et ne sont pas nécessairement simultanées. La priorité est la justesse puis le confort d'usage.

[**Roadmap complète avec checklists, critères de sortie et stratégie de branches →**](docs/ROADMAP.md)

## Reproduction

Le code se trouve dans [experimental/pascal-iq2-mmq](https://github.com/nikodindon/mini-strata/tree/experimental/pascal-iq2-mmq). La branche main reste documentaire. Les trois patches historiques sont publiés ; le patch Ornith a été testé localement, sa présence sur GitHub n'est pas confirmée.

```bash
git clone -b experimental/pascal-iq2-mmq https://github.com/nikodindon/mini-strata.git
cd mini-strata

# Pascal : ARCH=61 ; utiliser g++-12 si CUDA 12.0.
# Turing : ARCH=75 ; CUDA 12.8 / g++-13 testé.
ARCH=75
cmake -S . -B build-sm${ARCH}-mmq -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=$ARCH \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_MMQ=ON \
  -DSTRATA_MMQ_KQUANTS=ON \
  -DSTRATA_MMQ_TQ_OVERLAY=OFF \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build-sm${ARCH}-mmq --target strata-q36 -j 4
```

Sur Pascal ajouter -DSTRATA_EXPERIMENTAL_SM60=ON, -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 et -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 lors de la configuration.

Exemple desktop, à utiliser avec le patch Ornith :

```bash
MODEL=/path/to/Ornith-1.5-35B-IQ3_XXS.gguf
STRATA_Q8_PACKED=0 \
STRATA_Q36_LOW_VRAM=1 \
STRATA_Q36_ATT_SCORE_M=2 \
STRATA_Q36_NO_MTP_BLOCK=1 \
STRATA_Q36_SWAP_BUDGET=256 \
./build-sm75-mmq/strata-q36 \
  --model "$MODEL" --max-context 2048 --chunk 1024 \
  --hybrid-rows 8 --expert-slots 10 --pool-workers 6 \
  --mtp 0 --bench-pp 1024 --bench-tg 512
```

Sur Nitro, le [journal historique](docs/RESEARCH-LOG.md) donne le modèle exact, son SHA256, le build et les commandes de reproduction. Attention : les switches LOW_VRAM et NO_MTP_BLOCK sont activés par leur présence, même avec la valeur 0. Le petit buffer de scores actuel n'est pas validé pour les contextes longs.

## Organisation et provenance

- main : documentation, décisions, roadmap.
- experimental/pascal-iq2-mmq : moteur historique testé sur les deux GPU.
- Futures branches turing-dp4a, adaptive-context et qwen4-tiered-storage : à créer au premier changement de code, depuis la base pertinente. Pas de branches vides ni de fusion automatique d'historiques indépendants.

Base historique : [Strata v0.2.15](https://github.com/Niko1221/Strata/tree/v0.2.15), commit c77572806. Référence moderne initiale : [keinebenutzer/mini_strata](https://github.com/keinebenutzer/mini_strata), snapshot e2999a0. Patches publiés : 9d75a53, bf48869, ab5247e. Voir [llama.cpp](https://github.com/ggml-org/llama.cpp), [Unsloth](https://huggingface.co/unsloth) et [QUEST](https://arxiv.org/abs/2406.10774) pour les bases et pistes de recherche.

Projet indépendant, sans affiliation officielle avec Strata ou les auteurs des modèles. Les licences et attributions des composants amont restent applicables. Aucun GGUF ni binaire n'est ajouté par cette mise à jour documentaire.

## Documentation

- [Roadmap technique](docs/ROADMAP.md) — chantiers, architecture cible, validation.
- [Journal de recherche historique](docs/RESEARCH-LOG.md) — restauration MMQ, mesures Pascal et commandes exactes.

Les résultats sont issus des logs locaux ; les moyennes sont arithmétiques sur trois passes. Mesurer PP, TG soutenu, TTFT, VRAM/RAM, hits, I/O et qualité sur des contextes réellement remplis. Ne jamais présenter un prototype fonctionnant sans erreur comme numériquement validé.
