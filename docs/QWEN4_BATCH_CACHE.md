# V7.4b · Protéger les huit experts sélectionnés

Le mode facultatif `batch` compare le LRU global de [V7.3](QWEN4_GROUPED.md) à un cache par couche qui décide du placement des huit experts ensemble. Le budget, les kernels groupés, le routeur, la mémoire épinglée et les flux CUDA restent identiques. Le mode par défaut ne change pas.

## Lancer le test

Depuis la branche de développement, reprendre le modèle IQ2_M, le checkout llama.cpp et les 128 positions de référence du [test précédent](QWEN4_CACHE_REPLAY.md). Arrêter le serveur et vérifier la mémoire disponible. Le tronc résident occupe environ 23 Gio, dont 10 452 Mio épinglés.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 batch
```

Utiliser le même budget sur les cinq passes. Si le bureau laisse trop peu de VRAM, relancer la série à 768 Mio. La variante exige au minimum huit emplacements par couche, soit 327 Mio arrondis pour le modèle de référence.

## Fonctionnement

1. Déduire les tailles par couche des trois matrices Gate, Up et Down. Répartir un même nombre de places par couche, puis utiliser le reliquat pour ajouter au plus une place par couche, dans l’ordre croissant des tailles.
2. Repérer les experts résidents parmi les huit choix et les retirer temporairement de la liste des victimes. Une absence au premier rang ne peut ainsi évincer un expert requis au dernier rang.
3. Remplir les places libres puis remplacer les entrées les moins récentes de cette couche. En tête de liste, placer les experts réutilisés, puis les nouveaux. Préserver le rang du routeur dans chaque groupe.
4. Garder les sorties dans leurs lignes d’origine. La lecture bloquante du résultat de la couche précédente garantit la fin des lectures avant réemploi. Les huit emplacements sont distincts.

Cette stratégie ne lit aucune position future. Elle favorise les réutilisations récentes et évite la fragmentation entre tailles différentes. Elle limite également la possibilité pour une couche de prendre des places à une autre.

## Contrôles et décision

- Vérification initiale puis A1, B1, B2, A2. A utilise le LRU global, B le cache par groupes de huit. Chaque passe commence à froid.
- La sonde compare les 40 960 choix ordonnés et le résumé compare les logits complets. La concordance avec llama.cpp est un diagnostic distinct.
- Le résumé rejoue `native.f32.routes` sur CPU avec les deux politiques. Il exige que chaque passe retrouve ses propres compteurs, octets, évictions et consommation mémoire. Les deux passes B doivent aussi reproduire le nombre de groupes calculés sans repli.
- Dans `summary.log`, contrôler `CACHE_REPLAY=PASS`, les deux lignes `CACHE policy=` et `BATCH_ABBA`. Le temps mesuré porte sur les 128 positions imposées. Les colonnes `eval` concernent les 96 dernières après 32 positions de chauffe. Le p95 porte sur les volumes, pas sur les latences.
- Une baisse de trafic peut être masquée par le calcul. Retenir la variante seulement si le temps de calcul complet diminue de manière répétable sur plusieurs traces, notamment après changement de sujet. Le débit en génération libre reste à mesurer.

## Rejouer une capture existante sur CPU

```bash
python3 tools/qwen4_cache_replay.py "$RUN/native.f32.routes" --budgets 768 1024 1280
```

Le simulateur inclut la ligne `batch` quand le budget suffit. Réserver `--verify` aux captures V7.4a dont les cinq passes utilisent le LRU global. Pour V7.4b, le script de profilage vérifie automatiquement les deux politiques.

Tests sans GPU avec `python3 -m unittest discover -s tests -p 'test_qwen4*.py'`. Avec g++, le test compare le placement C++ à un modèle Python distinct sur trois budgets, vérifie les limites de l’arène et le contenu des emplacements réutilisés.
