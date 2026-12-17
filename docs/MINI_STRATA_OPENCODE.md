# Qualification V6 — OpenCode et llama-server

Objectif : mesurer l'expérience de développement réelle, et pas seulement un benchmark de tokens aléatoires. Le moteur natif V5 a été testé; la qualification V6 ci-dessous reste à réaliser sur le PC SM75.

## 1. Démarrage / API

Sur le PC de référence, sans autre charge GPU :

```bash
export MINI_STRATA_MODEL=/mnt/data/sdc2/models/Ornith-1.5-35B-IQ3_XXS.gguf
./mini-strata doctor
./mini-strata install -j 6
./mini-strata launch --context 65536
```

Dans un autre terminal, une fois le modèle prêt :

```bash
mkdir -p benchmarks/v6
curl -fsS http://127.0.0.1:8080/v1/models
./mini-strata monitor --once > benchmarks/v6/monitor.json
set -o pipefail
./mini-strata smoke 2>&1 | tee benchmarks/v6/api-smoke.log
```

Le smoke vérifie l'identifiant du modèle, la réponse non streamée, la continuation, une nouvelle conversation streamée, le format des appels d'outils et le traitement d'un résultat d'outil synthétique. Les sondes courtes désactivent explicitement le thinking pour éviter de tronquer la réponse visible ; les sondes d'outils conservent le thinking avec un budget de 1 024 tokens. Les réponses non streamées affichent également la raison de fin et les tailles du texte visible et du raisonnement. Aucun outil réel n'est exécuté. PASS exige tous les tests; un échec sémantique peut aussi provenir du modèle et doit être investigué. Les temps sont des mesures client, pas un débit de kernel. Vérifier également l'arrêt et le redémarrage, la libération de VRAM et les logs d'allocation. Répéter avec un prompt dépassant 32 768 tokens avant de qualifier le chemin hybride en mode serveur (le smoke court ne l'exerce pas).

## 2. OpenCode

Le serveur ne demande pas de clé sur loopback par défaut; OpenCode peut néanmoins attendre un identifiant non vide :

```bash
export MINI_STRATA_API_KEY=local
./mini-strata opencode --context 65536
```

Le schéma récent est documenté dans [OpenCode — Custom providers](https://opencode.ai/docs/providers/#custom). Si la version installée utilise encore le format `provider` / `npm`, lancer `./mini-strata opencode --legacy --context 65536`. Ne pas remplacer une configuration existante : fusionner le bloc ou l'utiliser dans un dossier de test vierge. Le client réserve 4 096 tokens de sortie et huit tokens de marge; même contexte côté serveur et côté client. Le premier lancement OpenCode peut nécessiter un accès réseau pour ses dépendances. Les clés éventuelles restent dans l'environnement.

```bash
opencode --version
opencode -m mini-strata/ornith-1.5-35b-iq3_xxs
```

Vérifier : sélection du bon modèle, streaming visible, création puis lecture de fichiers dans le dossier d'essai, exécution de tests autorisée et conversation à plusieurs tours. Ne pas connecter le premier essai à un projet contenant des données sensibles.

## 3. A/B reproductible

Utiliser le **même GGUF** et une fenêtre commune qui tient dans les deux moteurs, le même OpenCode, les mêmes paramètres de génération lorsque disponibles, et la même machine. Le réglage KV peut différer : noter explicitement Turbo3 et le type KV de llama-server (pas de prétention à une équivalence numérique si les caches diffèrent). Conserver la commande llama-server historique exacte; enregistrer sa version, sa commande, sa configuration d'experts, le chunk et les threads. Ne pas lancer deux serveurs GPU simultanément.

Proposition : un petit outil Python de gestion de tâches, sans dépendance, avec une CLI `add`, `list`, `done`, persistance JSON, validation des données et tests unittest. Même prompt pour les deux systèmes :

> Create a small Python CLI task manager using only the standard library. Support add, list, done, JSON persistence and error handling. Write tests with unittest, run them, fix failures, and document usage in README.md. Work only in this project folder.

Créer deux dossiers Git distincts et vierges, même point de départ. Exécuter le prompt en nouvelle conversation, noter toute intervention. Alterner l'ordre des moteurs sur trois essais (si durée acceptable). Comparer également un deuxième tour identique : « Add a search command and update the tests. » Réserver la même limite de sortie. Si possible, faire un test froid puis un test de continuation sur chacun; ne pas mélanger les deux dans les moyennes.

| Mesure | Mini-Strata | llama-server |
|---|---|---|
| Version / commit / commande | À mesurer | À mesurer |
| GGUF / contexte / KV | À mesurer | À mesurer |
| Temps de chargement | | |
| Temps jusqu'au premier token visible | | |
| Prefill et decode (t/s, logs) | | |
| Durée totale du projet | | |
| VRAM / RAM max | | |
| Appels d'outils réussis / erreurs | | |
| Tests réussis / total | | |
| Interventions manuelles / reprises | | |
| Qualité du code et respect des consignes | | |

Pour la qualité : contrôler les mêmes cas fonctionnels indépendamment du code généré, inspecter les modifications et noter le comportement sur erreurs et continuation. Une exécution plus rapide qui produit un projet cassé ne gagne pas. Publier les commandes et les résultats agrégés; conserver les traces volumineuses et les données de test hors Git. Ne pas publier de secrets ni de logs privés.

## 4. Critères avant V6.0 stable

- Installation propre depuis le dépôt, sans réutiliser un binaire issu d'une autre branche.
- API smoke PASS, moniteur accessible, arrêt propre, puis redémarrage.
- Vérification du chemin hybride en serveur au-delà de 32K et de l'état lors d'une nouvelle conversation.
- OpenCode : au moins un projet fini avec tests fonctionnels, et une continuation réussie.
- Résultats de l'A/B documentés, sans confondre débit natif et débit API.

Qwen4 35B et GTX 1050 ne font pas partie de cette qualification.
