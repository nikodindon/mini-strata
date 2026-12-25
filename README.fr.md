# Mini-Strata · Qwen4 35B sur GTX 1650 SUPER 4 Go

[English](README.md) · [Feuille de route V7–V10](https://github.com/nikodindon/mini-strata/blob/main/docs/ROADMAP.md) · [Journal technique](docs/MINI_STRATA_QWEN4_SM75.md)

**Qwen4-35B-A3B IQ2_M sur GTX 1650 SUPER 4 Go** devient la seule cible active. Machine de référence sous Linux avec SM75, Ryzen 5 1600 AF et 32 Gio de RAM.

**Objectif de 1 048 576 tokens.** Chaque palier de 128K, 256K puis 512K devra réussir des tests de recherche, de code et de poursuite de génération. La sonde CUDA propose un rejeu de 128 positions imposées et une génération libre courte avec sélection du token suivant. QSA longue, KV hybride Turbo3 et serveur Qwen4 restent à développer.

## Expérience en cours · V7.18

[Conserver la colonne GDN dans les registres](docs/QWEN4_GDNREG.md) avec `gdnreg` et le top 1 sur GPU.

[Sélectionner le prochain token sur GPU](docs/QWEN4_TOP1.md) avec `top1`, à cache constant et par paires.

[Comparer les groupes de deux et trois experts absents](docs/QWEN4_WAVE3.md) à cache constant avec `wave3`.

[Comparer deux tailles de cache expert en génération libre](docs/QWEN4_CACHE_SWEEP.md) avec le mode `sweep`. Les deux variantes utilisent [une copie PCIe par expert absent](docs/QWEN4_SINGLECOPY.md).

[Ancien guide Ornith](https://github.com/nikodindon/mini-strata/blob/733c9f778ec3fdac282e1b6aeb5d2e08b273ee4b/README.fr.md) pour le modèle et le serveur précédents.

## Crédits

Fork de [Strata](https://github.com/Niko1221/Strata), dont le moteur, le serveur, le moniteur et les dépendances conservent leurs licences. Voir [LICENSE](LICENSE), [README amont](README.upstream.fr.md) et [crédits amont](docs/HOW_IT_WORKS.md#credits). Les poids de modèles ont leur propre licence.
