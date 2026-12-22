# V7.3 · Regrouper les experts et fusionner Gate, Up et SwiGLU

Le mode facultatif `grouped` compare le chemin [V7.2](QWEN4_OVERLAP.md) à un calcul groupé. Les cinq passes conservent les mêmes poids en RAM épinglée, le même budget de cache, les copies PCIe sur le flux séparé et les mêmes choix du routeur. Le mode par défaut reste inchangé.

## Lancer la comparaison

Reprendre les [prérequis mémoire et fichiers de référence](QWEN4_PINNING.md). Fermer le serveur et vérifier la mémoire disponible. Le tronc occupe environ 23 Gio, dont 10 452 Mio épinglés pendant tout le test. Utiliser le même GGUF IQ2_M, le même checkout llama.cpp et la même référence de 128 positions que pour V7.2.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 grouped
```

Le script recompile la sonde SM75. Après la vérification initiale, A1 et A2 exécutent V7.2, B1 et B2 intercalées exécutent V7.3. Si la réserve VRAM est insuffisante, recommencer la série entière à 768 Mio.

## Calcul

- Conserver les huit accès LRU en ordre de routage. Si deux emplacements se chevauchent, reprendre le calcul séquentiel sûr de V7.2.
- Soumettre toutes les copies indépendantes puis calculer ensemble les experts déjà résidents. Traiter les absents par paires dans l’ordre des copies, avec un dernier expert seul si nécessaire. Sur le même flux de copie, l’événement final de la paire garantit que les deux poids sont prêts.
- Exécuter trois noyaux par groupe. Le premier calcule Gate et Up avec les produits DP4A existants, puis applique SwiGLU avec le même écrêtage. Le deuxième quantifie les activations en Q8_K, deux blocs par expert. Le troisième calcule Down et écrit dans les lignes d’origine avant la réduction.
- Les buffers supplémentaires contiennent 8 × 512 flottants et 8 × 2 blocs de 292 octets, soit 21 056 octets utiles hors allocations CUDA. Les poids restent dans le cache existant.

## Décider avec les journaux

Vérifier `FULL_LOGITS_BIT_EXACT`, `ORDERED_ROUTES` et les compteurs avant d’interpréter le débit. Un écart invalide la comparaison. L’accord avec llama.cpp reste une mesure indépendante.

- `GROUPED_ABBA` rapporte les positions imposées par seconde, les millisecondes MoE et le temps de calcul économisé par position. Le débit exclut le chargement, l’écriture des logits et la sélection du token suivant.
- `GROUPED_KERNELS` déduit le nombre de lancements des groupes exécutés. Le témoin en utilise 128 × 40 × 8 × 5 = 204 800 pour les experts routés. La variante en utilise trois par groupe et 40 par couche en repli. Ce périmètre exclut le paquetage commun de l’entrée, les copies, le routeur, l’expert partagé et la réduction.
- `OVERLAP_BATCHES` doit rester stable sur les cinq passes. En cas de baisse de débit malgré moins de lancements, essayer les absents un par un pour isoler l’attente de la seconde copie.

Conserver `summary.log`, `forward.log` et `config.log`. Répéter au moins cinq séries dans les mêmes conditions avant une décision sur le mode par défaut. Les tests CPU couvrent les 256 masques et les replis. Le gain et la parité des noyaux groupés restent à vérifier sur la carte cible.
