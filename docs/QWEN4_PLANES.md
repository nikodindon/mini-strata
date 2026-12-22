# V7.7 · Projection finale Q8_0 sur GTX 1650 SUPER

Sur 128 positions imposées de Qwen4 35B IQ2_M, le [cache V7.6](QWEN4_DECAY.md) réduit les chargements de 14 036 à 13 455 et le trafic de 113,332 à 108,592 Mio par position. Le débit passe de 18,8221 à 18,8845 positions/s (+0,33 %). Les deux mesures B de 18,8220 et 18,9473 varient davantage que le gain moyen. Le résumé confirme les mêmes logits sur les cinq passes. L’accord top 1 avec llama.cpp demeure à 114/128.

## Expérience

La production des logits prend en moyenne 6,836 ms par position sur les deux passes B. La matrice Q8_0 de 248 320 lignes et 2 048 colonnes occupe 540 344 320 octets. Chaque groupe de 32 threads lit deux séries de 32 blocs par ligne.

Le mode `planes` conserve le cache V7.6, les activations directes et le calcul partagé anticipé sur les cinq passes. La vérification initiale et A1/A2 utilisent la disposition GGUF. B1/B2 réorganisent chaque série de 1 088 octets en VRAM une seule fois au démarrage de la passe. Les 32 échelles sont suivies de huit groupes de 32 mots de quatre octets. Les threads voisins peuvent ainsi lire des mots alignés et contigus. La transformation se fait sur place, sans modifier le GGUF. La même transformation est appliquée à l’activation après sa quantification à chaque position. L’ordre des produits DP4A et de la réduction est conservé.

## Bench

Arrêter le serveur et vérifier la mémoire disponible. Reprendre le modèle, llama.cpp3 et le dossier de référence de la V7.6.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 planes
```

- Vérifier les logits complets, les résiduels, les routes et le rejeu CPU du cache sur les cinq passes. Toute divergence invalide la comparaison.
- `PLANES_ABBA` rapporte les temps de projection A et B, le débit du calcul et le coût moyen de transformation des poids par passe B. `gain_with_setup_pct` inclut ce surcoût pour 128 positions. Les temps de projection incluent le retour des logits sur CPU.
- Les débits excluent l’écriture des fichiers et le choix du token suivant. La génération libre reste à mesurer.
