# Détection de fraude bancaire en temps réel (PaySim)

Projet fil rouge Data Engineer, secteur financier : gestion des risques financiers (RNCP38919 BC01 à BC04).

Prototype pédagogique : collecte, stockage hybride (PostgreSQL + MongoDB), ETL, modèle de détection de fraude, API FastAPI, conteneurs, CI/CD.

## Périmètre
- Cas d'usage unique : détection de fraude sur le dataset synthétique PaySim.
- Aucune donnée client réelle, aucun blocage de fonds réel.

## Structure
- `data/` : données (le fichier brut n'est pas versionné)
- `sql/` : schéma, index, vues PostgreSQL
- `src/etl/` : extraction, validation, transformation, chargement
- `src/ml/` : variables, découpage temporel, entraînement, évaluation
- `src/api/` : API FastAPI
- `src/simulator/` : simulation d'un flux de transactions
- `tests/` : tests automatisés
- `docs/` : livrables par phase (1 à 4) et supports d'oral

## Démarrage
1. Placer `paysim.csv` dans `data/raw/`
2. `python -m venv .venv` puis activer l'environnement
3. `pip install -r requirements.txt`
4. `docker compose up -d` (PostgreSQL et MongoDB)

## Sources
- PaySim (Kaggle) : https://www.kaggle.com/datasets/ealaxi/paysim1
