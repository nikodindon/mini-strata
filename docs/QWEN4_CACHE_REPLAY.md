# V7.4a · Choisir les experts à conserver en VRAM

Comparer six politiques sur les mêmes décisions de routage de Qwen4-35B-A3B IQ2_M. Le GPU garde le LRU de [V7.3](QWEN4_GROUPED.md). La simulation estime les volumes de poids transférés et les évictions. Elle ne mesure ni les délais PCIe masqués par le calcul, ni le débit de génération.

## Capturer les routes de Mini-Strata

Reprendre les [prérequis du test avec mémoire épinglée](QWEN4_PINNING.md). Arrêter le serveur avant la capture et vérifier RAM et swap. Les 10 452 Mio épinglés font partie du tronc résident. Depuis la branche de développement, lancer avec les mêmes chemins que pour V7.3.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 cache
```

Le script exécute une série V7.3 avec un seul chargement. Après les cinq passes, la sonde écrit les décisions communes aux cinq séquences. Le script contrôle les logits et le routage, puis lance la simulation CPU après la fermeture de la sonde. Le budget de la capture vient en premier, suivi de 768, 1 024 et 1 280 Mio sans doublons. Ces budgets simulés ne réservent aucune VRAM. En cas de refus du budget GPU, refaire la capture à 768 Mio.

Le dossier indiqué par `RESULT_DIR` contient les fichiers suivants.

- `native.f32.routes` contient 41 128 octets pour 128 positions. En-tête ASCII Q4ROUTE1, 40 tailles en octets par expert (entiers non signés de 32 bits petit-boutistes), puis un octet par ID dans l’ordre position, couche, rang. Aucun texte, logit ou poids. Les choix du routeur dépendent du contenu, garder les traces privées.
- `summary.log` regroupe le contrôle V7.3 et la comparaison. `cache.log` en isole la seconde partie.
- `cache.json` fournit les statistiques par politique, budget et période, dont les octets chargés pour chaque couche.

## Rejouer sans GPU ni modèle

Définir `RUN` avec le dossier de capture. Utiliser un nouveau nom pour chaque rapport JSON.

```bash
python3 tools/qwen4_cache_replay.py "$RUN/native.f32.routes" \
  --verify "$RUN/forward.log" --budgets 1024 768 896 1152 1280 --json "$RUN/detail.json"
```

Le premier budget doit correspondre à la capture avec `--verify`. Le test compare les compteurs LRU des cinq passes, y compris les octets, les évictions, la taille finale et le pic. En cas d’écart, vérifier l’association trace, journal et budget avant d’interpréter le classement.

Une trace Q4TRACE1 existante est aussi utilisable avec les tailles lues dans l’en-tête du GGUF. Les routes de llama.cpp peuvent différer de celles de Mini-Strata. Ne pas comparer leurs compteurs directement.

```bash
python3 tools/qwen4_cache_replay.py "$REF/llama.f32.trace" --model "$MODEL" --budgets 768 1024 1280
```

Depuis [V7.4b](QWEN4_BATCH_CACHE.md), une septième ligne `batch` apparaît si le budget permet huit places par couche. Les six stratégies initiales restent disponibles.

## Les politiques

Le simulateur alloue chaque triplet Gate/Up/Down dans le plus petit espace libre suffisant, à l’adresse la plus basse en cas d’égalité. Les espaces adjacents sont fusionnés à la libération. Les entrées sélectionnées par le routeur sont toujours exécutées. Le transit compte comme un transfert.

| Nom | Règle |
|---|---|
| global_lru | Une arène commune, éviction de l’expert le moins récemment utilisé. Témoin natif. |
| layer_lru | Même règle avec le budget partagé équitablement entre 40 couches. |
| crf8 | Compteur décroissant de demi-vie 128 positions, huit classes logarithmiques, puis ancienneté. |
| multi | Fréquences de demi-vies 16, 128, 1 024 et fréquence de session, pondérées 4, 2, 1, 1. |
| admit | Même score. Si une éviction est nécessaire, refuser une entrée dont le score ne dépasse pas celui de la première victime. |
| adaptive | Admission sélective avec pression par couche, calculée sur les octets manquants des positions précédentes. |

Les deux dernières politiques réservent huit emplacements de transit de la taille maximale dans le budget annoncé. Le score adaptatif utilise un lissage exponentiel de coefficient 1/8. L’option `--cost-us fichier.json` accepte 40 coûts positifs par expert absent en microsecondes, un par couche, pour pondérer ce score par coût visible par Mio. Employer des coûts mesurés séparément. Sans ce fichier, le simulateur n’invente aucun temps de transfert.

## Décider du prochain test

- Comparer `LRU_FULL` à la série entière depuis le cache vide. Exiger `NATIVE_LRU_COUNTERS=PASS` sur la capture native vérifiée.
- Lire `EVAL` sur les 96 dernières positions après 32 positions de chauffe. Les politiques continuent à apprendre sans consulter les accès futurs. Les paramètres `--tokens` et `--warm` règlent ce découpage.
- Une valeur positive de `saved_MiB/pos` indique une réduction face au LRU global du même budget. Vérifier aussi `p95_MiB` et les évictions. Le p95 porte sur les volumes par position. Tester plusieurs sujets et des séquences plus longues avant de retenir un candidat. Avec 128 positions, la composante de demi-vie 1 024 reste exploratoire.
- `NEXT_LAYER_TOP1` apprend uniquement sur le préfixe. Le premier expert d’une couche sert à prédire un expert de la suivante. Pour un contexte inconnu, utiliser le plus fréquent de la couche cible. Comparer les présences dans le top 8 à ce même témoin statique. Aucun préchargement spéculatif n’est exécuté. Un expert prédit peut déjà être résident.

Pour tester le simulateur, lancer `python3 tests/test_qwen4_cache_replay.py`. Avec g++, le test compare chaque décision et chaque adresse du LRU au code C++ sur 40 960 accès synthétiques.
