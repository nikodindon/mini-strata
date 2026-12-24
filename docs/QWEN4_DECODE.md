# V7.13 · Génération libre courte sur GTX 1650 SUPER 4 Go

Sur 128 positions imposées de Qwen4 35B IQ2_M, la [V7.12](QWEN4_IQPACK.md) atteint 23,2826 positions/s contre 22,7617 pour la V7.11 (+2,29 %). Les passes B donnent 23,3027 et 23,2625. HC + MoE passe de 22,233 à 21,164 ms par position. Le trafic reste à 108,592 Mio par position. Le résumé confirme des logits identiques sur les cinq passes. L’accord top 1 avec llama.cpp demeure à 114/128.

Les échantillons avec 301 Mio libres indiquent 1 875 à 1 905 MHz pour le GPU et 5 750 MHz pour la mémoire, avec un maximum de 65 °C. Ces mesures espacées de deux secondes ne suffisent pas à expliquer les écarts entre sessions.

## Essai

Arrêter le serveur et vérifier la mémoire disponible. Reprendre le modèle, llama.cpp3 et le dossier de référence de la V7.12.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 decode
```

La sonde prend les 32 premiers tokens de la référence et ignore la suite. Elle choisit le token de score maximal à chaque étape et le réinjecte dans le modèle. Elle s’arrête au premier token de fin déclaré ou après 96 tokens émis. Le premier token vient du traitement du prompt. Le débit porte sur les intervalles suivants, soit 95 étapes au maximum. Il inclut le calcul des logits, leur contrôle de finitude, la sélection CPU et la journalisation des identifiants. Le chargement, le traitement du prompt et la conversion finale en texte sont séparés.

## Interprétation

- Une passe de contrôle précède A1, B1, B2, A2. A utilise la V7.11 et B la V7.12. Chaque passe repart avec de nouveaux états et un cache vide.
- `DECODE_CHECK` vérifie les identifiants générés et réinjectés, les arrêts, la concordance des cinq continuations, les routes et le rejeu CPU du cache. Les logits complets ne sont pas écrits. Utiliser le mode `iqpack` pour comparer les logits bit à bit sur le texte imposé.
- `DECODE_ABBA` rapporte les tokens/s de chaque variante à partir des durées moyennes de décodage. Une fin immédiate rend le débit indisponible. `DECODE_CACHE` mesure les accès et le trafic après les 32 positions du prompt. La trace contient de 32 à 127 positions selon la longueur générée.
- Le dossier indiqué par `RESULT_DIR` contient `prompt.txt`, `continuation.txt`, `summary.log`, `forward.log` et `native.f32.routes`. Les fichiers de texte restent locaux. Le journal contient les identifiants des tokens.

Ce test court mesure la sonde CUDA en génération gloutonne. Il ne valide ni le contexte long ni les performances du futur serveur.
