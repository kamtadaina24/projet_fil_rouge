
"""Tests unitaires de src/ml/train.py."""

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

import src.ml.train as train_module
from src.ml.features import FEATURE_COLUMNS
from src.ml.train import (
    build_pipeline,
    load_training_data,
    print_report,
    train,
)


@pytest.fixture
def training_df():
    """
    Jeu synthétique de 200 transactions réparties sur
    100 étapes chronologiques.

    Chaque étape contient :
    - une transaction légitime
    - une transaction frauduleuse

    Cela garantit des fraudes dans les trois ensembles.
    """
    rows = []

    for step in range(1, 101):
        rows.append(
            {
                "step": step,
                "transaction_type": "PAYMENT",
                "amount": 20.0 + step,
                "oldbalance_orig": 1000.0,
                "oldbalance_dest": 500.0,
                "is_fraud": 0,
                "is_flagged_fraud": 0,
            }
        )

        rows.append(
            {
                "step": step,
                "transaction_type": "TRANSFER",
                "amount": 5000.0 + step,
                "oldbalance_orig": 5000.0 + step,
                "oldbalance_dest": 0.0,
                "is_fraud": 1,
                "is_flagged_fraud": 0,
            }
        )

    return pd.DataFrame(rows)


def test_build_pipeline_structure():
    pipeline = build_pipeline()

    assert isinstance(pipeline, Pipeline)
    assert isinstance(
        pipeline.named_steps["model"],
        HistGradientBoostingClassifier,
    )


def test_build_pipeline_uses_balanced_classes():
    pipeline = build_pipeline()
    model = pipeline.named_steps["model"]

    assert model.class_weight == "balanced"
    assert model.max_iter == 200
    assert model.random_state == 42


def test_train_returns_bundle_and_report(training_df):
    bundle, report = train(training_df)

    assert isinstance(bundle, dict)
    assert isinstance(report, dict)

    assert "pipeline" in bundle
    assert "threshold" in bundle
    assert "feature_columns" in bundle
    assert "model_version" in bundle

    assert "validation" in report
    assert "test" in report


def test_train_pipeline_is_fitted(training_df):
    bundle, _ = train(training_df)

    pipeline = bundle["pipeline"]

    # un modèle ajusté a construit au moins un arbre
    assert pipeline.named_steps["model"].n_iter_ > 0


def test_train_uses_expected_features(training_df):
    bundle, report = train(training_df)

    assert bundle["feature_columns"] == FEATURE_COLUMNS
    assert report["features"] == FEATURE_COLUMNS

    assert bundle["pipeline"].named_steps["model"].n_features_in_ == len(FEATURE_COLUMNS)


def test_train_preserves_all_rows(training_df):
    _, report = train(training_df)

    assert sum(report["rows"].values()) == len(training_df)


def test_train_splits_are_chronological(training_df):
    _, report = train(training_df)

    train_min, train_max = report["steps"]["train"]
    val_min, val_max = report["steps"]["validation"]
    test_min, test_max = report["steps"]["test"]

    assert train_min <= train_max
    assert train_max < val_min
    assert val_min <= val_max
    assert val_max < test_min
    assert test_min <= test_max


def test_train_reports_fraud_counts(training_df):
    _, report = train(training_df)

    assert sum(report["frauds"].values()) == int(
        training_df["is_fraud"].sum()
    )

    assert all(
        count > 0
        for count in report["frauds"].values()
    )


def test_train_threshold_is_valid(training_df):
    bundle, report = train(training_df)

    assert 0.0 <= bundle["threshold"] <= 1.0
    assert bundle["threshold"] == report["threshold"]


def test_train_respects_target_recall_on_validation(training_df):
    _, report = train(training_df, target_recall=0.85)

    assert report["validation"]["recall"] >= 0.85


def test_train_metrics_are_consistent(training_df):
    _, report = train(training_df)

    for split_name in ("validation", "test"):
        metrics = report[split_name]

        assert metrics["rows"] == report["rows"][split_name]
        assert metrics["frauds"] == report["frauds"][split_name]

        assert (
            metrics["true_positives"]
            + metrics["false_positives"]
            + metrics["false_negatives"]
            + metrics["true_negatives"]
        ) == metrics["rows"]

        assert (
            metrics["true_positives"]
            + metrics["false_positives"]
        ) == metrics["alerts"]

        assert metrics["alert_rate"] == pytest.approx(
            metrics["alerts"] / metrics["rows"]
        )

        for metric in ("precision", "recall", "f1", "pr_auc"):
            assert 0.0 <= metrics[metric] <= 1.0


def test_train_baseline_rule(training_df):
    _, report = train(training_df)

    baseline = report["baseline_rule_is_flagged_fraud_test"]

    # Dans notre jeu synthétique, la règle ne détecte rien.
    assert baseline["alerts"] == 0
    assert baseline["true_positives"] == 0
    assert baseline["recall"] == 0.0


def test_train_model_version(training_df):
    bundle, report = train(training_df)

    version = bundle["model_version"]

    assert version.startswith("hgb-")
    assert version == report["model_version"]


def test_train_bundle_can_be_saved_and_loaded(training_df, tmp_path):
    bundle, _ = train(training_df)

    model_path = tmp_path / "fraud_model.joblib"

    joblib.dump(bundle, model_path)
    restored = joblib.load(model_path)

    assert restored["threshold"] == bundle["threshold"]
    assert restored["feature_columns"] == FEATURE_COLUMNS
    assert restored["model_version"] == bundle["model_version"]

    assert restored["pipeline"].named_steps["model"].n_iter_ > 0


def test_train_rejects_missing_frauds(training_df):
    df = training_df.copy()
    df["is_fraud"] = 0

    with pytest.raises(ValueError, match="Aucune fraude"):
        train(df)


@pytest.mark.parametrize(
    "invalid_max_step",
    [0, -1, True, 1.5, "200"],
)
def test_load_training_data_rejects_invalid_max_step(
    invalid_max_step,
):
    # La validation doit échouer avant toute connexion PostgreSQL.
    with pytest.raises(ValueError, match="max_step"):
        load_training_data(invalid_max_step)


def test_print_report(training_df, capsys):
    _, report = train(training_df)

    print_report(report)

    output = capsys.readouterr().out

    assert "Version du modèle" in output
    assert "Seuil de décision" in output
    assert "VALIDATION" in output
    assert "TEST" in output
    assert "isFlaggedFraud" in output


# ============================================================
# Tests ajoutés après revue
# ============================================================

def test_model_is_fitted_on_the_training_set_only(training_df, monkeypatch):
    fitted_on = {}
    real_build = train_module.build_pipeline

    class Spy:
        def __init__(self):
            self.pipeline = real_build()
            self.named_steps = self.pipeline.named_steps

        def fit(self, X, y):
            fitted_on["rows"] = len(X)
            self.pipeline.fit(X, y)
            return self

        def predict_proba(self, X):
            return self.pipeline.predict_proba(X)

    monkeypatch.setattr(train_module, "build_pipeline", Spy)

    _, report = train(training_df)

    # le modèle n'a vu que les lignes d'entraînement : ni validation ni test
    assert fitted_on["rows"] == report["rows"]["train"]
    assert report["rows"]["train"] < len(training_df)


def test_bundle_reference_is_a_sample_of_legitimate_training_rows(training_df):
    from src.ml.features import prepare_features
    from src.ml.split import temporal_split

    bundle, _ = train(training_df)

    X_train, y_train = prepare_features(temporal_split(training_df)[0])
    legitimate = X_train[y_train == 0]
    reference = bundle["reference"]

    assert list(reference.columns) == FEATURE_COLUMNS
    assert 0 < len(reference) <= 50

    # chaque ligne de référence existe dans les transactions légitimes d'entraînement
    merged = reference.merge(legitimate.drop_duplicates(), how="left", indicator=True)
    assert (merged["_merge"] == "both").all()


@pytest.mark.parametrize("split_name", ["validation", "test"])
def test_both_splits_are_evaluated_at_the_chosen_threshold(training_df, split_name):
    bundle, report = train(training_df)

    assert report[split_name]["threshold"] == pytest.approx(bundle["threshold"])


def test_train_does_not_modify_its_input(training_df):
    before = training_df.copy(deep=True)

    train(training_df)

    pd.testing.assert_frame_equal(training_df, before)
