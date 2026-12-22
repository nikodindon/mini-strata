# V7.2 · Copies PCIe et calcul des experts en parallèle

Expérience facultative pour Qwen4-35B-A3B IQ2_M sur GTX 1650 SUPER 4 Go. Les prérequis, la référence et les précautions mémoire de [V7.1](QWEN4_PINNING.md) restent valables. Cette fois, les **10 452 Mio restent épinglés pendant les cinq passes**, vérification comprise. Fermer le serveur avant le test. Vérifier la marge de RAM et le swap.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 overlap
```

Le script compile la sonde SM75. Utiliser le même checkout llama.cpp que pour V7.1 et conserver les 128 entrées de référence. En cas de refus du budget VRAM, refaire la série complète à 768 Mio. Réduire la VRAM du cache laisse la quantité de RAM épinglée inchangée.

## Ce qui varie

Après vérification, les passes A1 et A2 utilisent le flux CUDA par défaut pour les copies et les calculs. B1 et B2 intercalées utilisent aussi un flux de copie non bloquant. Chaque passe recrée ses états et son cache.

1. Appliquer les huit accès LRU dans l’ordre du routeur. Vérifier que les huit plages de mémoire sont disjointes. Si deux plages se chevauchent, exécuter ce groupe dans l’ordre original sur un seul flux.
2. Copier Gate, Up et Down de chaque expert absent directement dans son emplacement final. Enregistrer un événement par expert après sa dernière copie.
3. Calculer les experts résidents, puis attendre chaque événement juste avant de lire les poids correspondants. Conserver la ligne de sortie d’origine pour la réduction.
4. La lecture bloquante du résultat termine la couche et toutes les copies dont elle dépend. Cette garantie permet de réutiliser les événements et les emplacements. La remplacer par une lecture asynchrone imposerait de protéger explicitement les lecteurs des couches précédentes.

Les deux flux exploitent directement les emplacements distincts du cache. Aucun tampon VRAM supplémentaire de la taille des experts n’est nécessaire.

## Lire les résultats

- Vérifier les lignes de validation des logits, des résidus et des routes. Le taux de concordance avec llama.cpp est une mesure séparée.
- Dans `summary.log`, `OVERLAP_ABBA` rapporte les positions imposées par seconde, le temps MoE et le temps de calcul économisé par position. Un gain positif indique une accélération sur cette série.
- `OVERLAP_BATCHES` compte les groupes indépendants et les replis séquentiels. Les deux compteurs d’experts transférés doivent totaliser les absences du cache. Ils indiquent le travail soumis aux flux. Seule une trace GPU permet de mesurer le chevauchement effectif.
- Conserver `forward.log` et `config.log`. Comparer au moins cinq séries dans les mêmes conditions avant une décision sur le mode par défaut. Le chronométrage exclut le chargement, l’épinglage, l’écriture des logits et la sélection du token suivant.

Les tests CPU couvrent les 256 masques et les réutilisations de plages. Le débit réel et la parité sur GPU restent à valider sur la machine cible.
