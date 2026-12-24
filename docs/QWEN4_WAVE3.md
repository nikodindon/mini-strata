# V7.16 · Groupes de trois experts en génération libre

Le [test V7.15](QWEN4_CACHE_SWEEP.md) sur GTX 1650 SUPER a relevé 289 Mio libres à 1 024 Mio. La réserve a déclenché le scénario 896 contre 1 024 Mio. Les cinq passes produisent les mêmes 96 tokens et les mêmes routes. Le premier token est généré pendant le traitement du prompt de 32 tokens.

| Cache | Succès | Chargements hors prompt | Mio par token | tok/s |
|---|---:|---:|---:|---:|
| 896 Mio | 62,30 % | 11 460 | 124,383 | 23,2555 |
| 1 024 Mio | 65,06 % | 10 622 | 115,352 | 23,4406 |

Le gain moyen de 0,340 ms par token (+0,80 %) reste incertain sur une seule série ABBA. A1 dépasse légèrement B1. La taille de 1 152 Mio reste à mesurer.

## Essai à cache constant

Après vérification, A1 et A2 calculent les experts absents par paires. B1 et B2 les calculent par trois. Dans les deux cas, les experts résidents sont calculés ensemble et les transferts suivent le même ordre sur un seul flux CUDA. L’événement du dernier transfert de chaque groupe autorise son calcul. Le dernier groupe peut être incomplet. Les sorties conservent leur rang de routage.

Sur les 95 étapes de décodage de la trace V7.15, le rejeu à 1 024 Mio passe de 10 016 à 8 572 groupes, soit de 30 048 à 25 716 lancements pour les experts routés. La baisse de 14,4 % concerne uniquement ces lancements. Attendre le troisième transfert peut réduire le recouvrement entre copies et calcul.

    bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 wave3 "$PREVIOUS"

Le dernier argument facultatif indique le dossier V7.15. Vérifier les lignes DECODE_CHECK, DECODE_PASS et WAVE3_ABBA. Le résumé compare les compteurs de chaque passe au rejeu CPU, y compris les groupes et les copies. Le fichier results.tar.gz est indiqué par RESULT_ARCHIVE.
