# V7.14 · Une copie PCIe par expert absent

Le premier essai de [génération libre](QWEN4_DECODE.md) sur GTX 1650 SUPER 4 Go avec Qwen4 35B IQ2_M donne 23,2766 tok/s avec IQpack contre 22,5849 avec QSApack (+3,06 %). Les deux passes IQpack atteignent 23,2595 et 23,2937 tok/s. Les cinq passes produisent les mêmes 96 tokens selon le résumé. Le premier provient du traitement des 32 tokens du prompt. Les 95 suivants sont chronométrés.

À cache identique de 1 024 Mio, le rejeu compare les mêmes positions 32 à 126 après un préfixe commun. Le texte imposé donne 69,46 % de succès et 101,066 Mio par position. La continuation générée donne 65,06 % et 115,352 Mio. Ce résultat porte sur un seul texte.

## Expérience

Les cinq passes lisent le GGUF dans l’ordre du fichier. Le chargeur place gate, up et down côte à côte pour chaque expert dans la même zone de RAM épinglée de 10 452 Mio. Il ne crée ni seconde copie des poids ni nouveau fichier modèle. Les emplacements GPU, les priorités du cache et les calculs IQpack restent identiques.

La vérification initiale et A1/A2 soumettent trois copies asynchrones par expert absent. B1/B2 en soumettent une et conservent le même événement de fin. Sur la trace V7.13, les 10 622 absences pendant le décodage correspondent à 31 866 appels contre 10 622 à volume égal. Le temps de chargement initial est exclu. Seul le gain de débit mesuré permettra de décider si cette organisation est utile.

## Commande

Utiliser la référence de 128 tokens et, en sixième argument facultatif, le dossier de la précédente génération V7.13.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 singlecopy "$PREVIOUS"
```

- `SINGLECOPY_CHECK` inclut le prompt et le décodage. Le résumé vérifie le nombre de copies, le rejeu CPU du cache et la concordance des continuations et des routes.
- `SINGLECOPY_ABBA` exclut le prompt. `decode_calls_saved` indique les appels évités pendant la génération seule.
- `PREVIOUS_RUN` compare le prompt, les identifiants générés et les routes avec le dossier facultatif. Ce contrôle est utile car les deux variantes utilisent le nouveau chargeur.
- `RESULT_ARCHIVE` indique le chemin de `results.tar.gz`. Cette archive locale contient uniquement le résumé, le journal, les routes, le prompt et la continuation. Vérifier le texte avant de partager l’archive.
