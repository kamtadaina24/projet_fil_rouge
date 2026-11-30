# Fiche jury — modèle, API, supervision humaine, qualité

## 1. Le modèle (`features.py`, `split.py`, `evaluate.py`, `train.py`)

**Pourquoi une régression logistique ?**
Rapide à entraîner sur 6,3 M de lignes, probabilités calibrables, et explicable : la contribution de chaque variable à un score est `coefficient × valeur standardisée`. Pour un cas de crédit/fraude à enjeu réglementaire (RGPD art. 22, AI Act), l'explicabilité compte plus qu'un gain marginal de performance.

**Pourquoi ne pas utiliser l'accuracy ?**
0,13 % de fraudes : prédire « légitime » partout donne 99,87 % d'accuracy et ne détecte rien. On suit PR-AUC, rappel, précision, F1 et le nombre d'alertes.

**Quelles variables sont exclues, et pourquoi ?**
`newbalance_*` (calculés après la transaction : fuite de données), `step` (le modèle apprendrait une heure, pas un comportement), `is_flagged_fraud` (sortie d'une règle), identifiants de comptes (non généralisables).

**Pourquoi un découpage temporel train / validation / test ?**
En production on prédit le futur avec le passé. Un tirage aléatoire mélange les périodes et gonfle les métriques. Une même étape reste entière dans un seul ensemble.

**Pourquoi trois ensembles ?**
Train : apprendre. Validation : choisir le seuil. Test : mesurer une seule fois. Choisir le seuil sur le test reviendrait à tricher.

**Comment le seuil est-il choisi ?**
Parmi les seuils qui atteignent le rappel visé (85 %) sur la validation, on garde celui qui a la meilleure précision, donc le moins de fausses alertes. C'est un arbitrage métier : un rappel plus haut fait plus d'alertes à traiter par les analystes.

**`class_weight="balanced"` ?**
Sans lui, le modèle minimise l'erreur en ignorant la classe rare. Le poids compense le déséquilibre (une fraude compte environ 770 fois plus).

**Pourquoi `empties_account` et `amount_ratio` ?**
Le scénario classique de fraude PaySim : vider le compte de la victime par TRANSFER puis CASH_OUT. Le ratio est plafonné à 10 pour éviter que quelques valeurs extrêmes écrasent la standardisation.

**Votre règle de référence ?**
`isFlaggedFraud` (règle du jeu de données) détecte 16 fraudes sur 8 213. Le modèle est comparé à cette base dans `reports/metrics.json`.

**Limites à reconnaître.**
Données simulées (PaySim) ; dérive possible dans le temps (surveiller le rappel sur des périodes récentes) ; modèle linéaire donc interactions limitées ; seuil à revoir si le volume d'alertes dépasse la capacité des analystes.

## 2. L'API (`main.py`, `schemas.py`, `repository.py`, `journal.py`)

**Pourquoi `external_event_id` obligatoire ?**
C'est la clé d'idempotence : si le client réessaie après un timeout, on ne crée ni deuxième transaction ni deuxième alerte. Même identifiant avec un contenu différent : 409 Conflict.

**Pourquoi refuser `is_fraud` à l'entrée ?**
La vérité terrain n'existe pas au moment du scoring (contrainte SQL `is_fraud IS NULL` pour l'API). Pydantic en `extra="forbid"` refuse tout champ inconnu.

**Que se passe-t-il si PostgreSQL tombe ?**
503 avec un message générique, sans détail de connexion. Rien n'est décidé sans trace.

**Que se passe-t-il si MongoDB tombe ?**
Aucun impact sur la réponse : le journal est écrit après la réponse (`BackgroundTasks`), avec un disjoncteur de 30 s. PostgreSQL reste la source de vérité ; Mongo ne garde que le journal technique et l'explication.

**Pourquoi un pool de connexions ?**
Ouvrir une connexion par requête coûte plusieurs millisecondes et dégrade le p95 en charge.

**Atomicité ?**
Comptes, transaction et alerte sont écrits dans une seule transaction SQL : tout ou rien (testé : l'échec de l'alerte annule les comptes et la transaction).

**Pourquoi la valeur d'une erreur de validation n'est-elle pas renvoyée ?**
Elle peut être sensible ou non sérialisable (un `NaN` faisait planter la réponse 422). On renvoie le champ et le motif seulement.

**Pourquoi `GET /alerts` ne lit pas de colonne `status` ?**
Le statut est déduit de la dernière décision d'analyste (`decisions_analyste`). L'historique complet est conservé, aucune décision n'est écrasée.

## 3. Supervision humaine et conformité

**Décision automatique ?**
Non : l'API recommande (`autoriser` / `verification_supplementaire`). Un analyste confirme, rejette ou demande une revue (`CONFIRMED_FRAUD`, `FALSE_POSITIVE`, `NEEDS_REVIEW`). RGPD art. 22 : intervention humaine ; AI Act annexe III : système à surveiller.

**Minimisation des données ?**
Le modèle n'utilise ni identifiants de compte ni données personnelles. Le journal Mongo ne stocke ni nom de compte ni montant.

**Traçabilité ?**
Chaque alerte porte `model_version`, `risk_score` et `decision_threshold` : on sait quel modèle et quel seuil ont décidé.

## 4. Qualité et exploitation

**Comment prouvez-vous que les tests testent quelque chose ?**
Test de mutation manuel : on casse volontairement le code (`>=` devenu `>`, validation retirée, ratio non plafonné…) et on vérifie qu'au moins un test échoue. Les tests qui réussissent « pour une mauvaise raison » ont été corrigés.

**Pourquoi des tests d'intégration séparés ?**
Ils nécessitent PostgreSQL. Ils sont désactivés par défaut (`RUN_INTEGRATION=1`) pour ne jamais toucher une base par accident, et tournent en CI sur un conteneur jetable.

**Objectifs de service ?**
Succès >= 99,9 % et p95 < 200 ms, mesurés par `python -m src.simulator.stream` (rapport `reports/load_test.json`).

**Sécurité du déploiement ?**
Mots de passe dans `.env` (jamais commités), ports liés à 127.0.0.1, Mongo authentifié, conteneur API sans privilèges root, image sans `.env` (`.dockerignore`).
