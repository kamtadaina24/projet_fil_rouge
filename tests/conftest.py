"""Fixtures partagées : modèle factice et dépendances remplacées."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.ml.features import FEATURE_COLUMNS, build_features


def make_bundle(threshold: float = 0.5, version: str = "test-v1") -> dict:
    """Petit modèle entraîné sur des données jouets (aucun fichier, aucune base)."""

    rng = np.random.default_rng(0)
    n = 600
    frame = pd.DataFrame({
        "transaction_type": rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN"], size=n),
        "amount": rng.uniform(10, 5000, size=n),
        "oldbalance_orig": rng.uniform(0, 5000, size=n),
        "oldbalance_dest": rng.uniform(0, 5000, size=n),
    })
    X = build_features(frame)
    # fraude jouet : transfert ou retrait qui vide le compte
    y = ((frame["transaction_type"].isin(["TRANSFER", "CASH_OUT"])) & (X["empties_account"] == 1)).astype(int)

    pipeline = Pipeline([("model", HistGradientBoostingClassifier(class_weight="balanced", random_state=0))])
    pipeline.fit(X, y)

    return {
        "pipeline": pipeline,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "model_version": version,
        "reference": X[y == 0].sample(30, random_state=0).reset_index(drop=True),
    }


@pytest.fixture
def bundle_factory():
    return make_bundle
