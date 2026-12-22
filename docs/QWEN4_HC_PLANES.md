# V7.8 · Projections Q8_0 des hyper-connexions

Sur GTX 1650 SUPER 4 Go avec Qwen4 35B IQ2_M, la [V7.7](QWEN4_PLANES.md) atteint 20,3070 positions/s contre 18,8896 pour la V7.6. Les deux passes B donnent 20,3175 et 20,2964. La projection finale passe de 6,83209 à 3,36955 ms par position. Le gain global est de 7,50 %, ou 7,39 % en comptant les 6,7158 ms de préparation sur 128 positions imposées. Le résumé confirme les mêmes logits sur les cinq passes. L’accord top 1 avec llama.cpp demeure à 114/128.

## Essai

Les 80 hyper-connexions du tronc possèdent chacune deux matrices Q8_0, soit 342,66 Mio de poids. Sur cette capture, seule une des 90 matrices GDN est en Q8_0. Le mode `hcplanes` cible donc les hyper-connexions.

- Les cinq passes conservent la projection finale V7.7, le cache V7.6 et les activations directes. La vérification initiale et A1/A2 utilisent la disposition HC d’origine.
- B1/B2 réorganisent les 160 matrices HC en place au démarrage de chaque passe. Les activations quantifiées sont écrites directement dans la nouvelle disposition avec le tampon existant. Le fichier GGUF reste intact.
- Pour la projection de 8 192 vers 260 valeurs, un groupe de 32 threads traite une ligne en huit étapes. Pour la projection de 256 vers 8 192 valeurs, il traite quatre lignes en parallèle, avec huit threads par ligne.

Arrêter le serveur et vérifier la mémoire disponible. Reprendre le modèle, llama.cpp3 et le dossier de référence du bench V7.7.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 hcplanes
```

Le résumé exige les mêmes logits complets, routes et compteurs de cache sur les cinq passes. Il contrôle la préparation de la projection finale sur les deux variantes et celle des 160 matrices HC sur B uniquement.

Lire `HCPLANES_ABBA` pour comparer le débit et les temps cumulés HC + attention et HC + MoE. Les lectures synchrones peuvent déplacer du temps entre les étapes. `gain_with_setup_pct` inclut les réorganisations de poids de chaque variante sur les 128 positions. Le débit exclut le choix du token suivant et l’écriture des fichiers. La génération libre reste à mesurer.
