# V7.11 · Projections QSA et réutilisation des activations

Sur GTX 1650 SUPER 4 Go avec Qwen4 35B IQ2_M, la [V7.10](QWEN4_KPACK.md) atteint 24,6990 positions/s contre 22,2354 pour la V7.9 dans la même série. Les deux passes B donnent 24,6771 et 24,7209. Le gain atteint 11,08 %, ou 11,05 % avec la préparation sur 128 positions imposées. Le temps GDN passe de 13,790 à 9,330 ms par position. Le résumé confirme des logits identiques entre les cinq passes. L’accord top 1 avec llama.cpp demeure à 114/128.

## Essai

Les deux passes B de la V7.10 consacrent en moyenne 3,409 ms par position à la QSA. Pour atteindre 25 positions/s, il faut réduire le temps total de 0,487 ms par position. La mesure QSA inclut les projections, l’attention et les attentes GPU.

- Les cinq passes conservent les 7 552 projections GDN optimisées du modèle testé et le cache d’experts. La vérification initiale et A1/A2 utilisent la QSA V7.10.
- B1/B2 décodent les poids Q4_K, Q5_K et Q6_K par groupes de quatre dans les projections Q, K, V et de sortie compatibles. Le programme relève le format réel des 40 matrices QSA sur chaque passe.
- Q, K et V lisent le même vecteur de 2 048 valeurs. Si le tampon contient encore l’entrée au format demandé, la projection suivante le réutilise. Q8_0 et Q8_K sont distingués. Une lecture F32 laisse le tampon intact. La réutilisation se termine avant la projection de sortie et ne traverse aucune couche ni position.
- Le tampon existant suffit. Le cache KV, le calcul d’attention et la limite de 128 positions restent inchangés.

Arrêter le serveur et vérifier la mémoire disponible. Reprendre le modèle, llama.cpp3 et le dossier de référence du bench V7.10.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 qsapack
```

Le résumé vérifie les logits complets, les routes et le cache. Il déduit de l’inventaire du GGUF les compteurs attendus dans `QSAPACK_CHECK`. Le champ `reused` indique combien de quantifications d’entrée ont été évitées par passe B. Comparer les temps QSA, HC + attention et le débit global dans `QSAPACK_ABBA`. Le débit exclut le choix du token suivant et l’écriture des fichiers. La génération libre reste à mesurer.
