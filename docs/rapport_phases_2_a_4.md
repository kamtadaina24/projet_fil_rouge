---
title: "Rapport – Détection de fraude PaySim (phases 2 à 4)"
date: "30 novembre 2026"
lang: fr-FR
---

Ce rapport décrit un système de détection de fraude bancaire construit sur le jeu de données PaySim : un modèle repère 97,2 % des fraudes de la période de test, avec 100 % de précision, et une API le sert en 55 ms (p95).

# 1. Contexte, objectifs et périmètre

**Secteur et données.** Le projet se place dans le secteur du risque financier. PaySim est un jeu de transactions mobiles simulées : 6 362 620 lignes, dont 8 213 fraudes (0,13 %). Les fraudes n'existent que dans deux types de transactions, TRANSFER et CASH_OUT. La règle métier d'origine (`isFlaggedFraud`) en détecte très peu : sur la période de test, elle a une précision de 1,00 mais un rappel de 0,003.

**Objectifs.**

- Charger les transactions de façon fiable et rejouable dans une architecture hybride PostgreSQL et MongoDB.
- Entraîner un modèle de scoring évalué sans fuite de données, sur une séparation temporelle.
- Exposer le modèle par une API qui stocke chaque score, chaque alerte et la décision de l'analyste.
- Piloter le système avec des indicateurs, des risques identifiés et un budget d'exploitation.

**Périmètre de ce rapport.** Il couvre les phases 2 à 4 du projet, alignées sur les blocs de compétences du titre RNCP38919 : architecture et ingestion des données (phase 2), modèle, API et déploiement (phase 3), pilotage (phase 4). La phase 1 (conception) est reprise dans le dossier `docs/phase1_conception`.

**Méthode de travail.** Le code est testé (262 tests automatisés), versionné sous git et exécutable avec Docker. Tous les chiffres du rapport viennent de `reports/metrics.json` et `reports/load_test.json`, produits par le code du dépôt.

# 2. Phase 2 – Architecture des données

PostgreSQL est la source de vérité des transactions et des alertes ; MongoDB ne garde que le journal technique des prédictions. Ce partage donne à chaque base le rôle pour lequel elle est la plus adaptée.

## 2.1 Choix hybride PostgreSQL + MongoDB

| Besoin | Base | Raison |
|---|---|---|
| Transactions, comptes, alertes, décisions | PostgreSQL 17 | Contraintes d'intégrité, jointures, transactions SQL, historique auditable |
| Journal des prédictions (base `fraud_logs`, collection `prediction_logs`) | MongoDB 8 | Documents à schéma souple, écriture rapide, aucune dépendance du scoring |

Le journal MongoDB est écrit en tâche de fond. Si MongoDB tombe, un disjoncteur de 30 secondes évite de bloquer l'API : le scoring continue, car la vérité est dans PostgreSQL.

## 2.2 Schéma relationnel

Le schéma (`sql/01_schema.sql`) contient quatre tables.

| Table | Rôle | Contraintes principales |
|---|---|---|
| `comptes` | Un compte émetteur ou destinataire | Identifiant unique |
| `transactions` | Une transaction, issue du fichier PaySim ou de l'API | Un identifiant externe unique (`external_event_id`) ; la source (lot ou API) impose les métadonnées attendues ; le compte émetteur commence par `C` |
| `alertes` | Une alerte générée par le modèle | Score `NUMERIC(8,6)`, seuil de décision et version du modèle conservés |
| `decisions_analyste` | La décision humaine sur une alerte | Valeurs permises : `CONFIRMED_FRAUD`, `FALSE_POSITIVE`, `NEEDS_REVIEW` |

Le statut d'une alerte n'est pas recopié : il se déduit de sa dernière décision. Cela évite qu'un champ de statut et l'historique des décisions se contredisent. Trois index couvrent les accès fréquents : par compte émetteur, par compte destinataire et par `step` ; deux autres relient les alertes à leur transaction et les décisions à leur alerte.

## 2.3 ETL idempotent

Le chargement suit trois étapes : extraction du CSV par lots, transformation, puis chargement dans PostgreSQL avec `COPY`.

- **Idempotence.** Chaque transaction est identifiée par l'empreinte SHA-256 du fichier source et son numéro de ligne. Le chargement utilise `ON CONFLICT DO NOTHING` : relancer l'ETL ne crée aucun doublon.
- **Rejouable par lots.** Un lot peut commencer à n'importe quel numéro de ligne, tant que la numérotation reste continue.
- **Performance.** `COPY` charge les 6,36 millions de lignes bien plus vite que des insertions ligne à ligne.

## 2.4 Qualité des données

Avant tout chargement, `src/etl/validate.py` arrête le lot au premier défaut, avec la nature de l'anomalie et sa position. Treize contrôles s'enchaînent :

1. colonnes obligatoires présentes et lot non vide ;
2. numéros de ligne valides, vérifiés en premier car ils localisent les autres anomalies ;
3. aucune valeur manquante ;
4. valeurs numériques valides ;
5. `step` PaySim valide ;
6. type de transaction parmi PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT ;
7. montant non négatif (zéro autorisé : certaines fraudes PaySim ont un montant nul) ;
8. soldes non négatifs ;
9. indicateurs `isFraud` et `isFlaggedFraud` valides ;
10. identifiant de compte émetteur de la forme `C` suivi de chiffres ;
11. identifiant destinataire de la forme `C` ou `M` suivi de chiffres ;
12. empreinte SHA-256 valide, un seul fichier source par lot ;
13. numérotation des lignes continue.

Ces règles sont couvertes par les tests `test_validate.py`, `test_transform.py` et `test_etl.py`.

**Constats sur les données.** Les fraudes n'apparaissent que dans les transactions TRANSFER et CASH_OUT. Le taux de fraude varie fortement dans le temps : 0,084 % sur la période d'entraînement, 0,054 % en validation et 0,340 % en test. Cette variation est la raison du découpage temporel de la phase 3.

# 3. Phase 3 – Modèle de scoring

Le modèle retenu, un HistGradientBoosting pondéré, détecte 97,2 % des fraudes du jeu de test avec 4 131 alertes, toutes justifiées à l'arrondi près (précision 1,000). Ce résultat est à lire avec prudence : il tient à la façon dont PaySim simule les fraudes (voir 3.5).

## 3.1 Découpage temporel

Les données sont coupées selon la variable `step` (le temps simulé), jamais au hasard : un modèle réel prédit l'avenir à partir du passé. Les bornes sont des quantiles de `step` pondérés par le nombre de lignes (0,64 et 0,80).

| Jeu | Steps | Lignes | Fraudes | Taux de fraude |
|---|---|---|---|---|
| Entraînement | 1 – 300 | 4 073 650 | 3 401 | 0,084 % |
| Validation | 301 – 355 | 1 040 234 | 562 | 0,054 % |
| Test | 356 – 743 | 1 248 736 | 4 250 | 0,340 % |

Le taux de fraude évolue d'un jeu à l'autre. Un seuil réglé sur la validation ne retrouve donc pas toujours le même rappel sur le test, ce que les résultats confirment pour le premier modèle.

## 3.2 Prévention des fuites de données

Le modèle n'utilise que ce qui est connu **avant** la transaction. Il exclut les soldes après transaction (`newbalance_*`), car ils dépendent de la fraude elle-même, ainsi que `step`, les identifiants de comptes, `isFraud` et `isFlaggedFraud`. Dix variables restent : montant et solde de l'émetteur en logarithme, solde du destinataire en logarithme, rapport montant/solde, indicateur de compte vidé, et le type de transaction en indicatrices.

## 3.3 Métriques et seuil

L'exactitude (accuracy) est exclue : avec 0,13 % de fraudes, prédire « jamais fraude » donnerait 99,87 %. On suit la PR-AUC, le rappel, la précision et le F1.

Le seuil d'alerte est choisi sur la validation : on vise 85 % de rappel, puis on prend le seuil qui maximise la précision. Le jeu de test n'est utilisé qu'une seule fois, pour l'évaluation finale.

## 3.4 Résultats

Deux modèles ont été comparés sur le jeu de test (`scripts/compare_models.py`).

| Modèle | PR-AUC | Rappel | Précision | Alertes | Fraudes manquées |
|---|---|---|---|---|---|
| Règle `isFlaggedFraud` | – | 0,003 | 1,000 | – | – |
| Régression logistique | 0,704 | 0,832 | 0,319 | 11 090 | 716 |
| **HistGradientBoosting pondéré (retenu)** | **1,000** | **0,972** | **1,000** | **4 131** | **119** |

Sur la validation, le modèle retenu obtient une PR-AUC de 0,995, un rappel de 0,988, une précision de 0,995 et 558 alertes (7 fraudes manquées). Son seuil est de 0,9999. La version `hgb-20261130-0231` est celle déployée dans l'API.

Le pondérateur `class_weight="balanced"` compte pour beaucoup : le même modèle sans pondération atteint une PR-AUC de 0,981 sur le test et se montre instable sur les périodes courtes. La régression logistique reste utile comme référence : elle retrouve 83 % des fraudes, là où la règle métier n'en retrouve presque aucune, mais elle crée 11 090 alertes pour 3 534 vraies fraudes. Les deux tiers environ des alertes seraient fausses, ce qui noierait les analystes.

## 3.5 Limites : pourquoi 1,000 n'est pas transférable

Une PR-AUC de 1,000 n'est pas un résultat à promettre en production. Dans PaySim, un fraudeur vide toujours le compte de la victime ; le modèle apprend ce motif, qu'un vrai fraudeur n'a aucune raison de respecter. Le seuil de 0,9999 est aussi très élevé : il traduit un modèle très sûr de lui sur ce motif, donc fragile s'il change. Le projet démontre la méthode (découpage, absence de fuite, seuil calibré), pas une performance à attendre sur des données réelles.

## 3.6 Explicabilité

Chaque alerte renvoie les groupes de variables qui ont fait monter le score : montant et solde de l'émetteur, type de transaction, solde du destinataire. Pour chaque groupe, on remplace ses valeurs par celles de transactions légitimes de référence (50 lignes) et on mesure la baisse du score. Le calcul par groupe est volontaire : les variables sont redondantes (le montant apparaît dans le montant, dans le rapport montant/solde et dans le compte vidé), donc l'explication variable par variable était vide. Un analyste lit ainsi « ce virement a été jugé risqué à cause du type et du montant ».

# 4. Phase 3 – API de scoring, tests et déploiement

L'API FastAPI répond à 1 000 requêtes sur 1 000 en 54,9 ms au 95e centile, soit un quart de la limite de 200 ms fixée. Elle enregistre chaque transaction, chaque alerte et chaque prédiction de façon traçable.

## 4.1 Fonctionnement de l'API

| Point d'entrée | Rôle |
|---|---|
| `POST /predict` | Calcule le score d'une transaction, crée une alerte si le score dépasse le seuil, renvoie l'explication |
| `GET /health` | L'application tourne |
| `GET /ready` | Le modèle est chargé et la base répond ; renvoie la version du modèle |

En cas d'alerte, la réponse contient le score, le seuil, la version du modèle, la recommandation (`verification_supplementaire`) et les groupes de variables explicatifs. Choix de conception à expliquer au jury :

- **Validation stricte des entrées.** Pydantic refuse tout champ inconnu (`extra="forbid"`). L'erreur 422 renvoie seulement l'emplacement et la nature de l'erreur, sans réafficher la valeur envoyée.
- **Idempotence.** Chaque appel porte un `external_event_id`. Rejouer le même appel ne crée rien de plus ; rejouer le même identifiant avec un contenu différent renvoie une erreur 409.
- **Cohérence.** Le compte, la transaction et l'alerte s'écrivent dans une seule transaction SQL : tout est enregistré ou rien ne l'est. Les connexions sont mutualisées.
- **Résilience.** Une base indisponible renvoie 503. Le journal MongoDB passe en tâche de fond avec un disjoncteur de 30 secondes.
- **Contrôle au démarrage.** L'API refuse un modèle qui n'a pas les quatre éléments attendus (pipeline, seuil, version, échantillon de référence).

## 4.2 Tests et intégration continue

La suite compte **262 tests qui passent** et 9 tests d'intégration (marqués `integration`) qui s'exécutent contre un vrai PostgreSQL. Ils couvrent la validation et la transformation des données, le découpage temporel, les métriques, l'entraînement, l'explication, l'API et le simulateur. Un test de mutation manuel a vérifié que les tests détectent bien une modification volontaire du code.

La CI (`.github/workflows/ci.yml`) lance deux jobs : les tests unitaires, puis les tests d'intégration avec un service PostgreSQL.

## 4.3 Déploiement

L'ensemble tourne avec `docker compose` : PostgreSQL, MongoDB et l'API. L'image de l'API a été construite et démarre en état `healthy`.

- **Sécurité du conteneur.** L'API s'exécute avec un utilisateur sans privilèges (`appuser`, non root) et le modèle est monté en lecture seule.
- **Réseau.** Les trois services n'écoutent que sur `127.0.0.1`.
- **Secrets.** Les mots de passe sont dans `.env`, exclu de git (`.gitignore`), et le dépôt n'en contient aucun. MongoDB exige une authentification.
- **Santé.** Les contrôles de santé de Docker interrogent `/health` toutes les 15 secondes.

## 4.4 Test de charge

Le simulateur (`src/simulator/stream.py`) rejoue 1 000 transactions réelles du CSV, dont 5 % de fraudes, contre l'API déployée.

| Mesure | Résultat | Cible |
|---|---|---|
| Requêtes réussies | 1 000 sur 1 000 (100 %) | ≥ 99,9 % |
| Latence p95 | 54,9 ms | < 200 ms |
| Latence moyenne / p50 / p99 | 27,7 / 17,2 / 84,8 ms | – |
| Latence maximale | 2 146,9 ms | – |
| Alertes déclenchées | 48 (4,8 %) | – |

Les deux cibles sont atteintes. Le maximum de 2,1 s correspond très probablement à la première requête, qui ouvre les connexions ; le p99 à 84,8 ms montre que ce cas est isolé. Le test a un seul client, en local : il mesure la latence, pas la tenue en montée en charge. Le taux d'alertes de 4,8 % reflète les 5 % de fraudes injectées, pas le taux réel de PaySim (0,13 %).

# 5. Phase 4 – Pilotage

Piloter ce système, c'est surveiller trois choses : la fraude qu'il laisse passer, la charge qu'il donne aux analystes et sa dérive dans le temps. Le modèle retenu génère environ 255 alertes par jour au lieu de 686 pour la régression logistique.

## 5.1 Indicateurs de suivi (KPI)

| Indicateur | Ce qu'il mesure | Cible | Mesure actuelle |
|---|---|---|---|
| Rappel | Part des fraudes détectées | ≥ 0,85 | 0,972 (test simulé) |
| Précision observée | Part des alertes confirmées par l'analyste (`CONFIRMED_FRAUD`) | à fixer avec le métier | 1,000 (test simulé) |
| Taux d'alerte | Alertes / transactions | stable autour de 0,33 % | 0,33 % (test) |
| Latence p95 | Rapidité du scoring | < 200 ms | 54,9 ms |
| Taux de succès de l'API | Requêtes traitées | ≥ 99,9 % | 100 % |
| Taux de fraude entrant | Signal de dérive des données | écart suivi mois par mois | de 0,054 % à 0,340 % selon la période |

Toutes les mesures actuelles viennent de ce projet, sur données simulées. Le taux de fraude entrant sert d'alerte précoce : il a déjà été multiplié par six d'une période à l'autre dans PaySim. La table `decisions_analyste` fournit le retour du terrain pour recalculer précision et faux positifs en continu.

## 5.2 Charge pour les analystes et coût (hypothèses)

Le jeu de test couvre 388 steps, soit environ 16 jours si 1 step vaut 1 heure (hypothèse de lecture de PaySim). On y ajoute une durée de traitement supposée de 5 minutes par alerte et une journée de 7 heures utiles. **Ces deux valeurs sont des hypothèses à remplacer par celles de la banque.**

| | Régression logistique | HistGradientBoosting |
|---|---|---|
| Alertes sur la période de test | 11 090 | 4 131 |
| Alertes par jour | environ 686 | environ 255 |
| Heures d'analyse par jour (5 min par alerte) | environ 57 h | environ 21 h |
| Analystes à temps plein nécessaires (7 h par jour) | environ 8 | environ 3 |

Le passage au modèle retenu réduit la charge d'analyse d'un facteur 2,7. Les autres postes du budget (hébergement des trois conteneurs, stockage PostgreSQL et MongoDB, temps d'entretien du modèle) dépendent de l'infrastructure réelle et ne sont pas chiffrés ici : le projet tourne avec des images Docker standard, sans licence payante.

## 5.3 Risques et parades

| Risque | Conséquence | Parade prévue ou en place |
|---|---|---|
| Modèle appris sur des données simulées | Performance réelle bien inférieure à 1,000 | Présenter les résultats comme une démonstration de méthode ; réentraîner sur des données réelles |
| Dérive du taux ou du comportement de fraude | Rappel qui baisse sans bruit | Suivre le taux de fraude entrant et le rappel sur décisions confirmées ; réentraîner sur une nouvelle période |
| Trop de faux positifs | Clients bloqués, analystes saturés | Seuil choisi sur la validation ; suivi de `FALSE_POSITIVE` |
| Panne de MongoDB | Journal de prédictions incomplet | Disjoncteur de 30 s ; PostgreSQL reste la source de vérité |
| Panne de PostgreSQL | Scoring non enregistré | Réponse 503 explicite ; `/ready` signale l'état |
| Fuite de secrets | Accès aux bases | `.env` hors du dépôt, ports liés à `127.0.0.1`, authentification MongoDB, rotation si un secret a été commité |
| Version de bibliothèque différente entre entraînement et API | Modèle illisible ou différent | Figer les versions de `requirements.txt` (action à faire) |

## 5.4 Gouvernance du modèle

Chaque alerte conserve la version du modèle, le seuil et le score qui l'ont produite : on peut donc rejouer une décision passée et comparer deux versions. Le déclencheur de réentraînement recommandé est une baisse du rappel mesuré sur les fraudes confirmées, ou un taux de fraude entrant qui sort de la plage observée. Toute nouvelle version suit la même règle que celle-ci : découpage temporel, seuil réglé sur la validation, test utilisé une seule fois.

# 6. Limites, perspectives et reproduction

Le livrable est un système complet et testé, mais ses chiffres de performance ne valent que pour PaySim. Quatre limites doivent être dites au jury avant qu'il ne les trouve.

## 6.1 Limites

- **Données simulées.** Un fraudeur PaySim vide toujours le compte ; la PR-AUC de 1,000 n'est pas transférable (voir 3.5).
- **Test de charge modeste.** Un client, 1 000 requêtes, en local : la tenue en montée en charge n'est pas démontrée.
- **Budget non chiffré.** Les coûts de la section 5.2 reposent sur deux hypothèses (5 minutes par alerte, 7 heures utiles par jour) à remplacer par des valeurs réelles.
- **Pas de supervision en production.** Les indicateurs sont définis mais aucun tableau de bord ne les affiche encore.

## 6.2 Perspectives

1. Figer les versions de `requirements.txt` et séparer les dépendances de test de celles de production.
2. Ajouter une vue SQL (`sql/03_views.sql`, aujourd'hui vide) qui calcule les KPI de la section 5.1 depuis `alertes` et `decisions_analyste`.
3. Chiffrer le coût de la fraude manquée : montant moyen des 119 fraudes non détectées du jeu de test.
4. Tester la charge avec plusieurs clients en parallèle.
5. Réentraîner et valider sur des données réelles, avec un pipeline de réentraînement planifié.

## 6.3 Reproduire les résultats

Depuis la racine du dépôt, avec un fichier `.env` renseigné (voir `.env.example`) :

```powershell
docker compose up -d postgres mongo
python -m src.etl.run_etl
python -m src.ml.train
docker compose up -d --build api
curl.exe http://127.0.0.1:8000/ready
python -m src.simulator.stream --requests 1000
python -m pytest -q
```

Le modèle est écrit dans `models/fraud_model.joblib`, le rapport d'entraînement dans `reports/metrics.json` et le test de charge dans `reports/load_test.json`.
