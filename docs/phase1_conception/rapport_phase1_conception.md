---
title: "Rapport – Phase 1 : conception du système de détection de fraude"
date: "30 novembre 2026"
lang: fr-FR
---

La phase 1 pose le problème : détecter les fraudes dans un flux de transactions très déséquilibré (0,13 % de fraudes), sans submerger les analystes d'alertes. Ce rapport justifie les choix de conception qui structurent les phases 2 à 4.

# 1. Problème métier, enjeux et utilisateurs

**Problème.** Une banque de paiement mobile doit repérer rapidement les transactions frauduleuses. Deux erreurs sont possibles, et elles n'ont pas le même coût : une fraude non détectée fait perdre de l'argent à un client ; une fausse alerte fait perdre du temps à un analyste et peut bloquer un client honnête.

**Pourquoi c'est difficile.** Les fraudes sont rares (8 213 sur 6 362 620 transactions). Un modèle qui répondrait toujours « pas de fraude » aurait 99,87 % de bonnes réponses et ne servirait à rien. La règle métier d'origine (`isFlaggedFraud`) déclenche rarement : sur la période de test du projet, elle détecte 0,3 % des fraudes.

**Utilisateurs.**

| Utilisateur | Ce dont il a besoin |
|---|---|
| Analyste anti-fraude | Une liste courte d'alertes, chacune avec un score et la raison du score ; la possibilité d'enregistrer sa décision |
| Responsable du risque | Des indicateurs (rappel, faux positifs, charge) et la preuve que le modèle est maîtrisé |
| Équipe technique | Une API fiable, rejouable et documentée ; des données traçables |

**Secteur.** Risque financier. Le projet est réalisé sur données simulées : aucune donnée bancaire réelle n'est utilisée.

# 2. Données PaySim

PaySim contient 6 362 620 transactions sur 743 « steps » (le temps simulé). Seules deux familles de transactions contiennent des fraudes, ce qui oriente toute la conception.

## 2.1 Description

| Colonne | Contenu |
|---|---|
| `step` | Unité de temps simulée (1 à 743) |
| `type` | PAYMENT, TRANSFER, CASH_OUT, CASH_IN ou DEBIT |
| `amount` | Montant de la transaction |
| `nameOrig`, `nameDest` | Identifiants des comptes émetteur (`C…`) et destinataire (`C…` ou `M…`) |
| `oldbalanceOrg`, `newbalanceOrig` | Solde de l'émetteur avant et après |
| `oldbalanceDest`, `newbalanceDest` | Solde du destinataire avant et après |
| `isFraud` | Étiquette : la transaction est une fraude |
| `isFlaggedFraud` | Alerte de la règle métier existante |

## 2.2 Constats d'exploration

- **Fraudes rares.** 8 213 fraudes, soit 0,13 % des lignes.
- **Deux types seulement.** Les fraudes n'apparaissent que dans TRANSFER et CASH_OUT.
- **Règle métier quasi muette.** `isFlaggedFraud` repère une quinzaine de transactions au total.
- **Taux de fraude instable.** Il passe de 0,084 % à 0,054 % puis à 0,340 % selon la période (détail en phase 3).
- **Montants nuls.** Certaines fraudes ont un montant de zéro : le contrôle qualité autorise donc le zéro.
- **Soldes après transaction.** Ils dépendent de la fraude elle-même ; les utiliser pour prédire serait une fuite de données.

## 2.3 Conséquences pour la conception

Ces constats imposent trois décisions : mesurer la qualité avec des métriques adaptées aux classes rares, découper les données par ordre du temps, et exclure toute variable connue seulement après la transaction. Elles sont reprises en section 4.

# 3. Objectifs et critères de succès

Le projet est réussi si le modèle retrouve au moins 85 % des fraudes, si l'API répond en moins de 200 ms à 99,9 % de succès, et si chaque décision reste traçable. Chaque objectif est mesurable.

| Objectif | Critère de succès | Phase |
|---|---|---|
| Charger les données sans doublon ni donnée invalide | Relancer l'ETL ne crée aucune ligne en double ; un lot invalide est refusé | 2 |
| Détecter les fraudes | Rappel ≥ 0,85, seuil choisi sur la validation, test utilisé une fois | 3 |
| Limiter les fausses alertes | Précision et nombre d'alertes publiés ; comparaison à la règle métier | 3 |
| Servir le modèle | Succès ≥ 99,9 % et latence p95 < 200 ms | 3 |
| Expliquer chaque alerte | Les groupes de variables responsables sont renvoyés avec le score | 3 |
| Tracer les décisions | Score, seuil, version du modèle et décision de l'analyste conservés | 2 et 3 |
| Piloter | KPI, risques et coût de charge définis | 4 |

L'exactitude (accuracy) n'est pas un critère : voir 4.3.

# 4. Choix de conception

Six choix structurent le projet, chacun répondant à un constat ou à un besoin des sections 1 à 3.

## 4.1 Architecture hybride

PostgreSQL conserve les transactions, les alertes et les décisions, car elles exigent des contraintes d'intégrité, des jointures et des transactions. MongoDB conserve le journal technique des prédictions, dont le schéma peut évoluer. PostgreSQL reste la source de vérité : si MongoDB est indisponible, le scoring continue.

## 4.2 Découpage temporel

Les données sont séparées en entraînement, validation et test selon `step`, jamais au hasard. Un tirage aléatoire mélangerait passé et futur et donnerait une performance trop optimiste, alors qu'en production le modèle prédit des transactions plus récentes que celles qu'il a apprises.

## 4.3 Métriques adaptées aux classes rares

Le projet suit la PR-AUC, le rappel, la précision et le F1. L'exactitude est écartée : un modèle qui ne signalerait jamais de fraude aurait 99,87 % d'exactitude.

## 4.4 Prévention des fuites

Le modèle n'utilise que des informations connues avant la transaction. Les soldes après transaction, l'étiquette, l'alerte de la règle métier, le temps et les identifiants de comptes en sont exclus.

## 4.5 Un modèle explicable

Un analyste doit comprendre pourquoi une transaction est signalée. Chaque alerte renvoie donc les groupes de variables qui ont pesé dans le score.

## 4.6 Vue d'ensemble de l'architecture

Le flux suit un chemin unique : CSV PaySim, ETL avec validation, PostgreSQL, entraînement du modèle, API de scoring, puis journal MongoDB. L'API relit le modèle en lecture seule et écrit alertes et décisions dans PostgreSQL.

# 5. Contraintes, risques et sécurité

Les données étant simulées, le projet n'a pas de contrainte de protection de données personnelles, mais il applique les mêmes bonnes pratiques qu'avec des données réelles.

## 5.1 Contraintes

- **Données.** Un jeu simulé de 6,36 millions de lignes, chargé sur une machine personnelle.
- **Reproductibilité.** Tout doit se relancer avec Docker et un fichier `.env`.
- **Ressources.** Pas de service cloud payant : images Docker standard.

## 5.2 Risques identifiés dès la conception

| Risque | Parade retenue |
|---|---|
| Fuite de données (résultats trop beaux) | Exclusion des variables post-transaction ; découpage temporel ; test utilisé une seule fois |
| Classes déséquilibrées | PR-AUC, rappel, précision ; pondération des classes |
| Chargement répété ou interrompu | ETL idempotent (SHA-256 du fichier et numéro de ligne) |
| Données invalides | Treize contrôles avant chargement |
| Résultats non transférables au réel | Annoncer la limite de PaySim dans le rapport et à l'oral |

## 5.3 Sécurité et données personnelles

- Les mots de passe sont dans `.env`, exclu de git ; un modèle de fichier `.env.example` sans secret est fourni.
- Les ports des bases et de l'API ne sont ouverts que sur `127.0.0.1`.
- MongoDB exige un identifiant et un mot de passe.
- Les erreurs de validation de l'API ne renvoient pas la valeur reçue.
- Avec des données réelles, il faudrait en plus : pseudonymiser les identifiants de comptes, limiter la durée de conservation et journaliser les accès, conformément au RGPD.

# 6. Organisation en quatre phases

Le projet avance en quatre phases, chacune alignée sur un bloc de compétences du titre RNCP38919 et chacune livrant un résultat vérifiable.

| Phase | Contenu | Livrables dans le dépôt |
|---|---|---|
| 1. Conception | Problème, données, objectifs, choix de conception | Ce rapport, `notebooks/01_exploration.ipynb`, `scripts/explore_*.py` |
| 2. Architecture des données | Schéma SQL, ETL idempotent, qualité, journal MongoDB | `sql/`, `src/etl/`, tests ETL |
| 3. Modèle et API | Features, découpage, entraînement, explication, API, Docker, CI, test de charge | `src/ml/`, `src/api/`, `Dockerfile`, `docker-compose.yml`, `reports/` |
| 4. Pilotage | KPI, risques, coût de charge, gouvernance du modèle | Rapport phases 2 à 4 |

Le rapport des phases 2 à 4 reprend les résultats chiffrés. La phase 1 ne contient volontairement aucun résultat de modèle : elle justifie les choix, que les phases suivantes vérifient.
