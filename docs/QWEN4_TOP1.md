# V7.17 · Sélection du prochain token sur GPU

Le [test V7.16](QWEN4_WAVE3.md) sur GTX 1650 SUPER 4 Go a confirmé les 4 332 lancements évités pendant les 95 étapes de décodage. Les groupes de trois ont cependant ralenti les deux passes. Les cinq passes produisent les mêmes 96 tokens et les mêmes routes.

| Experts absents par groupe | Première passe (tok/s) | Seconde passe (tok/s) | Débit cumulé (tok/s) |
|---|---:|---:|---:|
| 2 | 23,3895 | 23,2535 | 23,3213 |
| 3 | 23,1378 | 23,0329 | 23,0853 |

La perte atteint 0,438 ms par token sur cette série. Le test suivant conserve les paires, le cache de 1 024 Mio et une copie PCIe par expert absent.

## Protocole

    bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 top1 "$PREVIOUS"

Le dernier argument facultatif indique le dossier V7.16. Le script affiche RESULT_ARCHIVE en fin de série.

- A1 et A2 rapatrient les 248 320 logits en float32 pour sélectionner le premier maximum sur CPU.
- B1 et B2 réduisent les logits sur GPU en deux lancements et transfèrent uniquement l’identifiant et le score, soit 8 octets contre 993 280 par position pour cette sortie. Les identifiants sont représentables exactement en float32. La réduction réutilise les tampons d’entrée après projection, conserve le premier indice en cas d’égalité et rejette toute valeur non finie.
- La passe initiale vérifie l’indice et le score GPU sur chaque position avec la sortie complète de la même projection. Le résumé contrôle ensuite les indices et scores journalisés, les routes et les compteurs des cinq passes.

Lire TOP1_CHECK puis TOP1_ABBA. Seule la génération gloutonne est concernée. Les poids de projection et les transferts des experts sont inchangés. Le gain net dépend du coût des deux lancements et de la synchronisation.
