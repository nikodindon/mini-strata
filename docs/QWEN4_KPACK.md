# V7.10 · Décodage des poids GDN par groupes de quatre

Sur GTX 1650 SUPER 4 Go avec Qwen4 35B IQ2_M, la [V7.9](QWEN4_SHARED_PLANES.md) atteint 22,2105 positions/s contre 21,8599 pour la V7.8 dans la même série. Les passes B donnent 22,1768 et 22,2443. Le gain atteint 1,60 %, ou 1,57 % avec la préparation sur 128 positions imposées. HC + MoE gagne 0,773 ms par position. Le résumé confirme les mêmes logits entre les cinq passes. L’accord top 1 avec llama.cpp demeure à 114/128.

## Projections ciblées

Le temps GDN des deux passes B atteint en moyenne 13,776 ms par position. Cette mesure inclut le calcul récurrent et peut inclure des attentes du travail HC précédent. Le nouveau chemin vise uniquement les projections quantifiées K des 30 couches GDN.

| Format du GGUF testé | QKV + gate | Sortie SSM | Appels optimisés sur 128 positions |
|---|---:|---:|---:|
| Q4_K | 22 | 0 | 2 816 |
| Q5_K | 7 | 29 | 4 608 |
| Q6_K | 1 | 0 | 128 |

La vérification initiale et A1/A2 utilisent la V7.9. B1/B2 extraient quatre codes à la fois avec des masques et décalages sur 32 bits. Les blocs Q6_K occupent 210 octets, donc les lectures utilisent deux mots de 16 bits pour respecter l’alignement. Les deux variantes gardent les mêmes produits DP4A, échelles et réductions. Aucun nouveau tampon ni conversion du GGUF. Les 30 matrices beta/alpha F32 et la sortie Q8_0 restent inchangées.

## Essai

Arrêter le serveur et vérifier la mémoire disponible. Reprendre le modèle, llama.cpp3 et le dossier de référence de la V7.9.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 kpack
```

Le résumé vérifie les logits complets, les routes et le cache. Il déduit de l’inventaire du GGUF le nombre d’appels attendus par format sur B et exige zéro appel optimisé sur les témoins. Comparer les temps GDN, HC + attention et le débit global dans `KPACK_ABBA`. Le débit exclut le choix du token suivant et l’écriture des fichiers. La génération libre reste à mesurer.
