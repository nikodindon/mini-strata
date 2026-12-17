# Mini-Strata

**Un modèle 35B local sur une GTX 1650 Super de 4 Gio.**

V6.0 candidate · Linux · SM75 / DP4A · cache Turbo3 hybride RAM/VRAM

[English](README.md) · [Validation technique V5](docs/MINI_STRATA_V5_HYBRID_VALIDATION.md) · [Guide OpenCode / llama-server](docs/MINI_STRATA_OPENCODE.md)

Mini-Strata est un fork expérimental de [Strata](https://github.com/Niko1221/Strata) dédié aux GPU modestes. Notre premier profil regroupe le moteur Q36 optimisé, les meilleurs réglages des essais V5, un serveur HTTP compatible OpenAI et le moniteur terminal de Strata.

**Statut :** le moteur natif et le cache hybride sont validés sur la GTX 1650 Super, jusqu'à 262 144 tokens de contexte configuré. L'installation V6, le mode serveur et OpenCode restent à qualifier sur la machine de référence avant une version stable.

## Premier modèle

| Élément | Configuration |
|---|---|
| GPU | GTX 1650 Super, 4 Gio, SM75 |
| CPU / RAM | Ryzen 5 1600 AF / 32 Gio |
| Modèle | `Ornith-1.5-35B-IQ3_XXS.gguf` |
| Contexte | 65 536 par défaut, jusqu'à 262 144 en mode natif validé |
| Cache KV | Turbo3 paginé, RAM/VRAM, double buffering asynchrone |
| Experts | Jusqu'à 17 slots permanents/couche + 9 récupérés en génération |
| Allocation | Adaptative au démarrage, marge VRAM 96 Mio |

Le GGUF n'est pas distribué dans ce dépôt. Il faut disposer du fichier exact et respecter sa licence. Pas de téléchargement de poids ni de conversion automatique.

### Résultats mesurés (moteur natif V5)

| Prompt | Prefill | Decode | Rappel |
|---:|---:|---:|---:|
| 8 141 tokens | 119,4 t/s | 25,1 t/s | 3/3 |
| 65 476 tokens | 69,4 t/s | 14,4 t/s | 3/3 |
| 130 948 tokens | 46,3 t/s | 8,3 t/s | 3/3 |
| 262 016 tokens | 28,0 t/s | 7,3 t/s | 3/3 |

12/12 codes retrouvés exactement sur ces tests. À 262K, cache KV de 140 Mio en VRAM et jusqu'à 980 Mio en RAM, hors poids et buffers. Test adaptatif 64K : 67,1 t/s et 14,2 t/s avec 14+9 slots. Le test multi-hop 64K a réussi et les logits des 32 premières étapes étaient identiques entre les configurations KV comparées. Ces résultats ne garantissent pas la qualité générale ni les performances du serveur HTTP.

## Installation

Linux x86-64, Python 3.10+, CMake 3.24+, Ninja, compilateur C++, pilote NVIDIA et toolkit CUDA supportant SM75. 32 Gio de RAM sur notre machine de référence. Fermer les autres programmes qui occupent la VRAM.

Sur Debian/Ubuntu/Mint, si nécessaire (pilote / CUDA à installer séparément) :

```bash
sudo apt install git build-essential cmake ninja-build python3 python3-venv
nvcc --version
nvidia-smi
git clone -b experimental/hybrid-kv https://github.com/nikodindon/mini-strata.git
cd mini-strata
./mini-strata doctor
./mini-strata install -j 6
```

Si le dépôt est déjà cloné, avec un arbre de travail propre : `git switch experimental/hybrid-kv` puis `git pull --ff-only`.

Le script construit uniquement `strata-q36` avec SM75, DP4A, MMQ et les experts CPU natifs, dans `build-sm75-dp4a`. Les dépendances Python et le moniteur sont installés dans `.mini-strata/venv` (aucun pip système, aucun binaire Strata amont téléchargé).

## Lancement

```bash
export MINI_STRATA_MODEL=/chemin/vers/Ornith-1.5-35B-IQ3_XXS.gguf
./mini-strata launch
```

Le modèle se charge, l'API s'ouvre sur le port 8080 puis le moniteur plein écran apparaît. Le chargement initial peut prendre plusieurs minutes; les chemins des logs sont affichés. Quitter ce moniteur arrête le serveur lancé par cette commande.

![Aperçu du moniteur Strata amont — pas une capture Mini-Strata](docs/media/terminal-monitor.png)

Le moniteur existant affiche les métriques réellement disponibles : GPU, VRAM, CPU, RAM, débit, requêtes, logs et connexion. Certains compteurs spécifiques au KV hybride et aux experts Q36 peuvent être absents tant que leur télémétrie n'est pas intégrée.

Pour conserver le serveur indépendamment du moniteur :

```bash
# Terminal 1
./mini-strata serve
# Terminal 2, lorsque le modèle est prêt
./mini-strata monitor
```

Page web locale : http://127.0.0.1:8080/ ; API : http://127.0.0.1:8080/v1.

```bash
./mini-strata serve --context 262144
./mini-strata serve --expert-slots 13 --margin 128
./mini-strata bench --context 65536 --pp 512 --tg 128
```

La configuration privilégie une session, chunk 512, 8 lignes hybrides, 128 pages résidentes au maximum, sans MTP ni graph CUDA. `--fixed-slots` désactive l'ajustement automatique, uniquement pour une reproduction contrôlée. Si la VRAM est insuffisante, augmenter la marge ou réduire les slots. Le mode réseau (`--host 0.0.0.0`) exige `STRATA_API_KEY`; ne pas exposer directement le serveur à Internet.

## OpenCode et comparaison

```bash
curl -fsS http://127.0.0.1:8080/v1/models
./mini-strata smoke
export MINI_STRATA_API_KEY=local
./mini-strata opencode --context 65536
```

Fusionner la configuration affichée dans OpenCode, ou l'enregistrer dans le projet de test. Utiliser `--legacy` si la version installée attend le schéma historique `provider` / `npm`. La commande n'écrase aucun fichier. Si une clé API est configurée côté serveur, employer la même côté client.

```bash
opencode -m mini-strata/ornith-1.5-35b-iq3_xxs
```

Le [guide de qualification](docs/MINI_STRATA_OPENCODE.md) détaille les tests API et le futur A/B avec llama-server, à modèle et contexte identiques.

## Roadmap

- [x] Moteur Q36 SM75, cache d'experts hybride, Turbo3 RAM/VRAM progressif.
- [x] Contexte natif 262K, rappel, parité, allocation automatique.
- [x] Lanceur V6, installation simple, moniteur terminal et préparation OpenCode.
- [ ] Qualification d'une installation neuve, HTTP, streaming, outils, reprise et moniteur sur la 1650 Super.
- [ ] Comparaison OpenCode / llama-server sur un projet identique.
- [ ] Publication stable V6.0 après ces validations.
- [ ] Étudier Qwen4 35B sur GTX 1650 Super (architecture et quantification à valider séparément).
- [ ] Revenir sur GTX 1050 / SM61 ensuite.

## Crédits

Fork de [Strata](https://github.com/Niko1221/Strata), dont le moteur, le serveur, le moniteur et les dépendances conservent leurs licences. Voir [LICENSE](LICENSE), [README amont](README.upstream.fr.md) et [crédits amont](docs/HOW_IT_WORKS.md#credits). Les poids de modèles ont leur propre licence.
