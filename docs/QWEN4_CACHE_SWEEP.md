# V7.15 · Cache expert et VRAM disponible en génération libre

Le bench [V7.14](QWEN4_SINGLECOPY.md) donne 24,5806 tok/s avec une copie par expert contre 24,4379 avec trois copies (+0,58 %) sur GTX 1650 SUPER 4 Go et Qwen4 35B IQ2_M. Sur les 95 étapes de décodage, 21 244 appels sont évités à volume identique. Le gain de 0,238 ms par token est modeste sur cette série. Les 96 tokens générés et les routes correspondent à la V7.13. La VRAM libre après chargement du MoE atteint 436 Mio.

## Rejeu CPU de la trace V7.14

Les deux hypothèses partent du même prompt de 32 tokens. Les chiffres ci-dessous excluent le prompt et couvrent les 95 étapes suivant le premier token généré.

| Cache | Succès | Chargements | Mio par token |
|---|---:|---:|---:|
| 1 024 Mio | 65,06 % | 10 622 | 115,352 |
| 1 152 Mio | 67,43 % | 9 902 | 107,619 |

Le débit avec le plus grand cache reste à mesurer.

## Essai

Les cinq passes utilisent IQpack et une copie PCIe par expert absent. La vérification démarre avec le budget demandé. La sonde relève la VRAM libre avant de libérer le modèle, puis fixe les deux tailles pour toute la série A1, B1, B2, A2.

- B ajoute jusqu’à 128 Mio au budget A par paliers de 32 Mio, avec une réserve estimée de 288 Mio après augmentation. Les contrôles CUDA existants restent actifs. La mémoire disponible peut fluctuer.
- Si aucun palier supplémentaire ne tient, B conserve le budget vérifié et A descend de 128 Mio au maximum. Avec 1 024 Mio demandés et 301 Mio libres, la comparaison porte sur 896 et 1 024 Mio.
- Les états et le cache sont réinitialisés avant chaque passe. Le résumé contrôle la continuation, les routes et les compteurs de copies et de calcul par rapport au rejeu de chaque taille.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 sweep "$PREVIOUS"
```

Le dernier argument facultatif désigne le dossier de résultats V7.14. Lire les tailles effectives et le trafic hors prompt dans `SWEEP_CACHE`, puis les débits dans `SWEEP_ABBA`. Le premier token est produit pendant le traitement du prompt. Le test court s’arrête à 96 tokens générés ou au premier marqueur de fin. `RESULT_ARCHIVE` indique l’archive locale regroupant les deux journaux, les routes, le prompt et la continuation.
