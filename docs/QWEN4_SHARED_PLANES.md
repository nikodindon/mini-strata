# V7.9 · Projections Q8_0 des experts partagés

Sur GTX 1650 SUPER 4 Go avec Qwen4 35B IQ2_M, la [V7.8](QWEN4_HC_PLANES.md) atteint 21,5984 positions/s contre 20,1595 pour la V7.7 sur la même série. Les deux passes B donnent 21,6320 et 21,5648. Le gain atteint 7,14 %, ou 7,04 % en comptant la préparation des poids sur 128 positions imposées. Les temps cumulés diminuent de 1,737 ms par position pour HC + attention et de 1,654 ms pour HC + MoE. Le résumé confirme des logits identiques entre les cinq passes. L’accord top 1 avec llama.cpp demeure à 114/128.

## Essai

Les 40 experts partagés possèdent chacun trois matrices Q8_0 résidentes, soit 127,5 Mio au total. Le routeur, le scalaire de pondération de l’expert partagé et les experts routés gardent leur format et leur calcul.

- Les cinq passes conservent la projection finale V7.7, les hyper-connexions V7.8, le cache V7.6 et le calcul anticipé des experts partagés. La vérification initiale et A1/A2 utilisent les poids partagés dans leur disposition d’origine.
- B1/B2 réorganisent les 120 matrices en place au démarrage de chaque passe. Les projections gate et up utilisent une seule grille CUDA avec deux sorties distinctes. Cela économise 40 lancements par position, soit 5 120 par passe.
- Après SwiGLU, les 512 valeurs intermédiaires sont quantifiées dans le tampon d’entrée réutilisé sur le même flux. La projection down calcule deux lignes par groupe de 32 threads. Le GGUF reste intact.

Arrêter le serveur et vérifier la mémoire disponible. Reprendre le modèle, llama.cpp3 et le dossier de référence du bench V7.8.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 sharedplanes
```

Le résumé vérifie les logits complets, les routes, les compteurs du cache, les groupes et la préparation des matrices. Comparer le débit et le temps HC + MoE dans `SHAREDPLANES_ABBA`. Une partie du travail de l’expert partagé peut déjà être masquée par les transferts PCIe. Le gain global reste donc à mesurer. `gain_with_setup_pct` inclut les réorganisations de poids de chaque variante. Le débit exclut le choix du token suivant et l’écriture des fichiers. La génération libre reste à mesurer.
