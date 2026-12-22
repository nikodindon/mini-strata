# V7.1 · Mesurer la mémoire épinglée des experts

Le mode facultatif `pin` teste si l’enregistrement CUDA des poids en RAM réduit le coût des transferts sur la GTX 1650 SUPER. Le cache GPU garde le même budget pendant tout le test.

## Préparation

Arrêter le serveur local et libérer la mémoire avant l’essai. Le tronc résident occupe environ 23 Gio de RAM. **10 452 Mio de ce total deviennent non paginables** pendant les passes B. La table PLE, les experts partagés et les autres poids restent en mémoire ordinaire. Ne pas lancer le test si la machine utilise déjà fortement le swap.

Depuis la branche `dev/qwen4-sm75`, avec le GGUF IQ2_M de référence, CUDA, g++, Python 3, llama.cpp compilé avec bibliothèques partagées et le répertoire de référence contenant `tokens.ids` (128 lignes) et `llama.f32` (127 139 840 octets), définir les trois chemins puis lancer

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 pin
```

Si le contrôle de VRAM refuse 1 024 Mio avec le bureau actif, relancer tout le test à 768 Mio. Une erreur d’enregistrement de la RAM invalide le test. Réduire le cache GPU ne réduit pas la quantité de RAM épinglée.

## Protocole

- Charger une seule fois les 120 tenseurs Gate, Up et Down des 40 couches dans une zone contiguë. Vérifier la taille et le nombre avant le premier calcul.
- Vérifier les résidus, puis exécuter A1 ordinaire, B1 et B2 épinglées, A2 ordinaire. Enregistrer et libérer la même zone hors chronométrage. Recréer les états et le cache à chaque passe. Désactiver les événements CUDA de profilage.
- Vérifier les 40 960 choix ordonnés, les compteurs du cache, les octets transférés et les logits complets sur les cinq passes. La comparaison séparée avec llama.cpp mesure les écarts entre moteurs.
- Lire `PIN_ABBA` dans `summary.log`. Le gain de débit vaut 100 × (temps moyen A / temps moyen B − 1). Comparer aussi les millisecondes MoE par position. Examiner `PIN_RAM` dans `forward.log` pour la RAM disponible et le swap libre en début de passe.
- Conserver les deux journaux et la configuration. Répéter au moins cinq séries pour juger la stabilité. Ces mesures sur entrées fixes excluent le chargement, l’enregistrement, l’écriture des logits et la sélection du token suivant.

[Retour à la feuille de route](https://github.com/nikodindon/mini-strata/blob/main/docs/ROADMAP.md)
