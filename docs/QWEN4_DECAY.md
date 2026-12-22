# V7.6 · Fréquence récente des experts en VRAM

Sur GTX 1650 SUPER 4 Go, la [V7.5](QWEN4_DIRECT.md) passe de 18,4012 à 18,8917 positions/s (+2,67 %) sur 128 positions imposées. Les gains sont de 0,722 ms par position sur HC + attention et de 0,683 ms sur HC + MoE. Les cinq passes produisent les mêmes logits selon le résumé. L’accord top 1 avec llama.cpp demeure à 114/128.

## Politique expérimentale

Chaque couche conserve ses emplacements fixes. Les huit experts sélectionnés restent protégés ensemble. Pour choisir les autres experts à conserver, chaque sélection ajoute 256 points à son expert, même en cas d’absence. Toutes les quatre positions, avant la prochaine sélection, les scores de la couche sont divisés par deux avec arrondi inférieur. Le cache utilise les cases vides puis évince les scores les plus faibles. En cas d’égalité, il évince d’abord le moins récent, puis le moins bien classé par le routeur.

Le score est calculé sur CPU avec le seul historique de la passe. Aucun préchargement spéculatif ni poids supplémentaire en VRAM. La période de quatre positions a été choisie sur cette trace parmi 2, 4, 8, 16 et 32. Tester sur d’autres textes avant généralisation.

## Rejeu CPU de la trace V7.5 à 1 024 Mio

| Mesure sur 128 positions | A · V7.5 | B · V7.6 simulée |
|---|---:|---:|
| Experts trouvés sur 40 960 | 26 924 | 27 505 |
| Chargements | 14 036 | 13 455 |
| Mio par position | 113,332 | 108,592 |
| Vagues de calcul | 13 245 | 12 984 |
| Calculs partagés avancés | 4 528 | 4 487 |

La diminution du trafic de 4,18 % doit être confrontée au coût du choix des victimes sur le Ryzen et au recouvrement des transferts CUDA.

## Mesure CUDA

Arrêter le serveur et vérifier la mémoire disponible. Reprendre le modèle IQ2_M, llama.cpp3 et le dossier de référence du bench V7.5.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 decay
```

La vérification initiale et A1, B1, B2, A2 utilisent toutes le chemin direct et le calcul partagé anticipé. Seules B1 et B2 activent le nouveau cache. Le résumé vérifie les routes et les logits sur les cinq passes et compare les compteurs de chaque stratégie à son propre rejeu CPU. Lire `DECAY_ABBA` pour le débit sur positions imposées et le temps HC + MoE. Le débit en génération libre reste à mesurer.
