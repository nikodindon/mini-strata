# Mini-Strata · Qwen4 35B sur GTX 1650 SUPER 4 Go

[English](README.md) · [Feuille de route V7–V10](https://github.com/nikodindon/mini-strata/blob/main/docs/ROADMAP.md) · [Journal technique](docs/MINI_STRATA_QWEN4_SM75.md)

**Qwen4-35B-A3B IQ2_M sur GTX 1650 SUPER 4 Go** devient la seule cible active. Machine de référence sous Linux avec SM75, Ryzen 5 1600 AF et 32 Gio de RAM.

**Objectif de 1 048 576 tokens.** Chaque palier de 128K, 256K puis 512K devra réussir des tests de recherche, de code et de poursuite de génération. La sonde CUDA rejoue actuellement 128 positions imposées. Son débit exclut l’écriture des sorties et le choix du token suivant. QSA longue, KV hybride Turbo3 et serveur Qwen4 restent à développer.

## Expérience en cours · V7.4c

[Avancer le calcul de l’expert partagé](docs/QWEN4_SHARED.md) avec le mode `shared`. Les deux variantes conservent le [cache V7.4b](docs/QWEN4_BATCH_CACHE.md). Le rejeu CPU distingue les préchargements potentiellement utiles des transferts inutiles.

[Ancien guide Ornith](https://github.com/nikodindon/mini-strata/blob/733c9f778ec3fdac282e1b6aeb5d2e08b273ee4b/README.fr.md) pour le modèle et le serveur précédents.

## Crédits

Fork de [Strata](https://github.com/Niko1221/Strata), dont le moteur, le serveur, le moniteur et les dépendances conservent leurs licences. Voir [LICENSE](LICENSE), [README amont](README.upstream.fr.md) et [crédits amont](docs/HOW_IT_WORKS.md#credits). Les poids de modèles ont leur propre licence.
