# Mini-Strata · Qwen4 35B sur GTX 1650 SUPER 4 Go

**Un seul modèle, une seule carte de référence.** Mini-Strata développe un moteur d’inférence local pour **Qwen4-35B-A3B IQ2_M** sur **GeForce GTX 1650 SUPER 4 Go**. Le projet vise les longues sessions de programmation sur une machine Linux équipée de 32 Gio de RAM.

> **Cap sur 1 048 576 tokens.** Le premier objectif est de retrouver une information dans 131 072 tokens, puis dans 262 144, avant d’essayer 524 288 et le million. Il faudra remplir le contexte et vérifier les réponses à chaque palier.

[Feuille de route V7–V10](docs/ROADMAP.md) · [Code Qwen4](https://github.com/nikodindon/mini-strata/tree/dev/qwen4-sm75) · [Journal technique](https://github.com/nikodindon/mini-strata/blob/dev/qwen4-sm75/docs/MINI_STRATA_QWEN4_SM75.md)

## Où en est le moteur ?

| Aujourd’hui | Objectif |
|---|---|
| Sonde CUDA limitée à 128 positions imposées | Génération libre reproductible, puis serveur local |
| Environ 15 positions/s en calcul sur la sonde | 22 puis 30 tokens/s en génération courte. Explorer 40 et 50 |
| Experts en RAM et cache en VRAM | Privilégier les experts qui font gagner le plus de temps par Mio |
| Attention courte sur GPU | Conserver l’historique KV en RAM et charger les groupes choisis par QSA |

Le débit de la sonde exclut l’écriture des logits et la sélection du token suivant. La vitesse en génération libre et la qualité sur un million de tokens restent à mesurer.

## Participer aux essais

La branche `main` porte la feuille de route. Pour travailler sur le moteur, utiliser la branche de développement dans un dossier dédié.

```bash
git clone --branch dev/qwen4-sm75 https://github.com/nikodindon/mini-strata.git mini-strata-qwen4
cd mini-strata-qwen4
```

Le GGUF est à fournir séparément. Le [journal de développement](https://github.com/nikodindon/mini-strata/blob/dev/qwen4-sm75/docs/MINI_STRATA_QWEN4_SM75.md) décrit les tests et leurs prérequis.

## D’où vient Mini-Strata ?

Le moteur hérite de [Strata](https://github.com/Niko1221/Strata) et des expériences de [mini_strata](https://github.com/keinebenutzer/mini_strata). Le [rapport Ornith V5](https://github.com/nikodindon/mini-strata/blob/experimental/hybrid-kv/docs/MINI_STRATA_V5_HYBRID_VALIDATION.md) documente la pagination Turbo3 jusqu’à 262 144 tokens sur la même carte. Qwen4 doit encore passer ses propres tests.

[Journal Pascal](docs/RESEARCH-LOG.md) · [Ancienne présentation](https://github.com/nikodindon/mini-strata/blob/2b9bdd1af6921cee0eb50f5262ef300f8fcf3ce0/README.md) · [Ancienne feuille de route](https://github.com/nikodindon/mini-strata/blob/2b9bdd1af6921cee0eb50f5262ef300f8fcf3ce0/docs/ROADMAP.md)

Projet indépendant. Les licences et attributions des composants amont restent applicables.
