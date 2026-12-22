# V7.5 · Garder les activations HC sur la GTX 1650 SUPER

Sur 128 positions imposées de Qwen4 35B IQ2_M avec 1 024 Mio de cache, la [V7.4c](QWEN4_SHARED.md) est passée de 18,0803 à 18,3936 positions/s (+1,73 % sur une série ABBA). Elle a avancé 4 528 calculs partagés sur 5 120. Les routes et les logits des cinq passes sont identiques selon le résumé. L’accord top 1 avec llama.cpp reste de 114/128. Le débit en génération libre reste à mesurer.

## Essai

Arrêter le serveur et vérifier la mémoire disponible. Le tronc résident occupe environ 23 Gio, dont 10 452 Mio épinglés. Utiliser le même modèle, la même compilation de llama.cpp3 et le même dossier de référence de 128 positions.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 direct
```

Si la VRAM manque, relancer toute la série avec 768 Mio et comparer uniquement A et B de cette nouvelle série.

La vérification initiale et A1, B1, B2, A2 utilisent toutes le cache groupé et le calcul partagé anticipé. A reproduit la V7.4c. B transmet directement le vecteur mixte de chaque hyper-connexion au bloc suivant. Le bloc réutilise le tampon après la dernière lecture sur le même flux CUDA. Ses 2 048 sorties et les quatre valeurs d’injection reviennent ensemble au CPU pour le résiduel. Le routeur garde sa lecture CPU.

## Lecture du résumé

- Sur chaque passe B, les 3 840 blocs GDN, 1 280 QSA et 5 120 MoE doivent consommer exactement 10 240 vecteurs. Le témoin doit rester à zéro. Le résumé vérifie aussi les logits, les routes, les compteurs du cache et l’ordonnancement partagé.
- `DIRECT_CHECK` déduit des chemins exécutés 80 copies dans chaque sens évitées par position, soit 1,25 Mio d’activations. Les transferts de poids (113,332 Mio par position sur la référence) restent inchangés.
- `DIRECT_ABBA` rapporte le débit et le gain de temps par position. Comparer les temps cumulés HC + GDN + QSA et HC + MoE car les attentes peuvent passer du producteur au consommateur. Répéter sur plusieurs sujets avant de changer le mode par défaut.
