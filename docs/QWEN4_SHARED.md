# V7.4c · Avancer le calcul de l’expert partagé

Le mode facultatif `shared` conserve le [cache V7.4b](QWEN4_BATCH_CACHE.md), le top 8, les poids épinglés et les noyaux groupés sur les cinq passes. Le GPU ne charge que les experts sélectionnés. Les prédictions de la couche suivante sont évaluées séparément sur CPU.

## Essai CUDA

Reprendre les mêmes chemins et conditions que pour V7.4b. Arrêter le serveur et vérifier la mémoire disponible. Le tronc résident occupe environ 23 Gio, dont 10 452 Mio épinglés pendant le test.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 shared
```

La vérification initiale et les passes A1 et A2 calculent l’expert partagé après les experts routés. Les passes B1 et B2 insérées entre A1 et A2 avancent ce calcul si des copies sont nécessaires.

1. Soumettre les copies PCIe des experts absents et calculer les experts résidents comme en V7.4b.
2. Sur B, avant la première attente d’un transfert, lancer l’expert partagé sur le flux de calcul. Il utilise les poids Q8_0 résidents et des buffers distincts de ceux du calcul groupé Q8_K. Les attentes CUDA qui protègent les experts en cours de chargement restent en place.
3. Quand les huit experts sont résidents, conserver l’ordre de A. Toujours calculer l’expert partagé une seule fois et garder la même réduction finale.

Le déplacement ne crée aucune copie spéculative. Le nombre de calculs avancés renseigne sur l’ordonnancement. Seule une trace GPU peut montrer combien de temps de transfert a été masqué.

## Contrôles

- Le résumé exige les mêmes logits complets, routes, compteurs de cache, groupes et transferts aux cinq passes. Le rejeu CPU prédit le nombre exact de groupes comportant au moins une absence.
- `SHARED_CHECK` confirme 5 120 calculs partagés par passe. `before_wait` compte les calculs avancés sur chacune des passes B. Le témoin doit rester à zéro.
- `SHARED_ABBA` rapporte le débit sur positions imposées et le temps MoE pour chaque variante. Un `saved_ms_pos` positif indique une réduction du temps de calcul. Comparer plusieurs séries et plusieurs sujets avant de modifier le comportement par défaut.

## Diagnostic de préchargement

Pour rejouer une capture native V7.4b ou V7.4c sans nouveau chargement du modèle, définir `RUN` sur son dossier puis lancer

```bash
python3 tools/qwen4_cache_replay.py "$RUN/native.f32.routes" --budgets 1024
```

Les lignes `PREFETCH_SIM` utilisent les 32 premières positions pour apprendre les fréquences puis figent les prédicteurs pendant les 96 positions restantes. La couche zéro est exclue des prédictions. L’état du cache est celui qui précède chaque accès, sans insertion spéculative.

- `top1` utilise le premier expert de la couche précédente comme indice, avec repli sur la fréquence de la couche cible. `static` utilise uniquement cette fréquence. `first_absent` parcourt le même classement que `top1` et prend le premier expert absent ou s’abstient.
- `resident_selected` et `resident_other` distinguent les candidats déjà en VRAM. Ils ne nécessitent aucune copie. `skipped` compte les abstentions.
- `useful` compte les prédictions sélectionnées et absentes, `wasted` les absentes non sélectionnées. `eligible_mib_pos` représente des octets qui auraient pu partir plus tôt. `extra_mib_pos` représente les copies inutiles si chaque prédiction absente était préchargée pour cette couche puis abandonnée en cas d’erreur. Le modèle ignore la contention et les évictions spéculatives. Il ne prédit aucun gain en tokens/s.
