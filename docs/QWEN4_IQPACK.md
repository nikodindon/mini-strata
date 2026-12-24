# V7.12 · Décodage des experts routés IQ2_S et IQ3_S

Sur GTX 1650 SUPER 4 Go avec Qwen4 35B IQ2_M, la [V7.11](QWEN4_QSAPACK.md) atteint 22,9608 positions/s contre 22,3353 pour la V7.10 dans la série du 24 décembre. Les passes B donnent 22,9749 et 22,9468. Le gain atteint 2,80 % sur 128 positions imposées. La QSA passe de 3,580 à 2,417 ms par position avec 3 072 projections optimisées et 1 280 quantifications évitées par passe. Le résumé confirme des logits identiques entre les cinq passes. L’accord top 1 avec llama.cpp demeure à 114/128.

Le témoin V7.10 atteignait 24,6990 positions/s le 22 décembre. Les routes et le trafic des experts restent identiques. La VRAM libre après chargement du MoE passe de 450 à 319 Mio. La cause du ralentissement reste à établir. Pour isoler le gain, comparer les variantes au sein de chaque série.

## Essai

Les cinq passes utilisent les chemins GDN et QSA optimisés et le même cache de 1 024 Mio. La vérification initiale et A1/A2 conservent le décodage V7.11. B1/B2 appliquent les signes des tables IQ2_S et IQ3_S à quatre octets simultanément et lisent les activations Q8_K alignées par mots de 32 bits. Le chemin IQ4_XS, la sélection des experts, les transferts PCIe et la réduction DP4A restent inchangés. Aucun nouveau tampon de poids.

Arrêter le serveur et vérifier la mémoire disponible. Reprendre le modèle, llama.cpp3 et le dossier de référence du bench V7.11.

```bash
bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 iqpack
```

- `IQPACK_CHECK` vérifie le passage des 40 960 sélections par la variante groupée sur chaque passe B. Ce nombre inclut les experts dont certaines matrices restent en IQ4_XS. Le résumé contrôle les routes, les logits complets, les transferts et les compteurs GDN et QSA.
- `IQPACK_ABBA` rapporte le débit et les temps cumulés HC + MoE. Le débit exclut le choix du token suivant et l’écriture des fichiers. La génération libre reste à mesurer.
- `GPU_SAMPLE` reprend les mesures de nvidia-smi toutes les deux secondes pendant la sonde, y compris les chargements. Les deux variantes sont échantillonnées de la même façon. Une mesure isolée ne permet pas de diagnostiquer une limitation thermique.
