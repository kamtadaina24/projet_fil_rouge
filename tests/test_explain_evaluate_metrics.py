"""Tests de evaluate_model et de l'explication locale."""

import numpy as np
import pandas as pd
import pytest
from src.ml.evaluate import choose_threshold, evaluate_model
from src.ml.explain import top_contributions

Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
PROBA = np.array([0.1, 0.2, 0.35, 0.6, 0.4, 0.5, 0.8, 0.9])


def test_evaluate_model_counts_and_ratios():
    result = evaluate_model(Y, PROBA, 0.5)

    # prédit fraude : 0.6 (légitime), 0.5, 0.8, 0.9
    assert result["true_positives"] == 3
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 3
    assert result["precision"] == pytest.approx(0.75)
    assert result["recall"] == pytest.approx(0.75)
    assert result["f1"] == pytest.approx(0.75)
    assert result["alerts"] == 4
    assert result["alert_rate"] == pytest.approx(0.5)
    assert result["frauds"] == 4


def test_threshold_is_inclusive():
    assert evaluate_model(Y, PROBA, 0.5)["alerts"] == evaluate_model(Y, PROBA, 0.5000001)["alerts"] + 1


def test_no_alert_gives_zero_precision_without_division_error():
    result = evaluate_model(Y, PROBA, 1.0)
    assert result["alerts"] == 0
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


@pytest.mark.parametrize("threshold", [-0.1, 1.5, True, None, "0.5"])
def test_evaluate_model_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        evaluate_model(Y, PROBA, threshold)


@pytest.mark.parametrize("y,p", [
    ([0, 1], [0.1]),               # longueurs différentes
    ([], []),                      # vide
    ([0, 2], [0.1, 0.2]),          # cible non binaire
    ([0, 1], [0.1, 1.2]),          # probabilité > 1
    ([0, 1], [0.1, np.nan]),       # NaN
])
def test_evaluate_model_rejects_invalid_inputs(y, p):
    with pytest.raises(ValueError):
        evaluate_model(y, p, 0.5)


def test_choose_threshold_requires_at_least_one_fraud():
    with pytest.raises(ValueError):
        choose_threshold([0, 0, 0], [0.1, 0.2, 0.3])


@pytest.mark.parametrize("target", [0, -0.5, 1.5, True, float("nan"), "0.85"])
def test_choose_threshold_rejects_invalid_target(target):
    with pytest.raises(ValueError):
        choose_threshold(Y, PROBA, target_recall=target)


def test_choose_threshold_with_identical_probabilities():
    # Toutes les probabilités sont égales : le seul seuil possible est cette valeur (rappel 1, précision 0.5)
    assert choose_threshold([0, 1], [0.3, 0.3], target_recall=1.0) == pytest.approx(0.3)


class FakePipeline:
    """Modèle déterministe : score = 0.2 + 0.5 si a > 0 + 0.1 si b > 0 (c n'a aucun effet)."""

    def predict_proba(self, frame):
        score = 0.2 + 0.5 * (frame["a"] > 0) + 0.1 * (frame["b"] > 0)
        return np.column_stack([1 - score, score])


BASELINE = pd.DataFrame([{"a": -1.0, "b": -1.0, "c": 0.0}])      # une référence neutre


def row(a=2.0, b=2.0, c=7.0):
    return pd.DataFrame([{"a": a, "b": b, "c": c}])


def test_contribution_is_the_score_drop_when_the_feature_is_neutralized():
    result = top_contributions(FakePipeline(), row(), BASELINE, k=3)

    assert result == [
        {"feature": "a", "contribution": 0.5},
        {"feature": "b", "contribution": 0.1},
    ]


def test_features_without_effect_are_not_listed():
    names = [item["feature"] for item in top_contributions(FakePipeline(), row(), BASELINE, k=3)]

    assert "c" not in names


def test_negative_contribution_when_the_feature_lowers_the_risk():
    class Inverse:
        def predict_proba(self, frame):
            score = 0.6 - 0.3 * (frame["a"] > 0)
            return np.column_stack([1 - score, score])

    result = top_contributions(Inverse(), row(), BASELINE, k=1)

    assert result[0]["feature"] == "a"
    assert result[0]["contribution"] == pytest.approx(-0.3)


def test_k_limits_the_number_of_features():
    assert len(top_contributions(FakePipeline(), row(), BASELINE, k=1)) == 1


def test_a_transaction_equal_to_the_baseline_has_no_explanation():
    assert top_contributions(FakePipeline(), row(a=-1.0, b=-1.0, c=0.0), BASELINE) == []


def test_works_with_a_real_trained_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500), "c": rng.normal(size=500)})
    y = (X["a"] > 0.5).astype(int)
    model = HistGradientBoostingClassifier(random_state=0).fit(X, y)

    result = top_contributions(model, X[X["a"] > 1].iloc[[0]], X[X["a"] < -1].head(20))

    assert result[0]["feature"] == "a" and result[0]["contribution"] > 0.5


def test_top_contributions_validation():
    with pytest.raises(ValueError):
        top_contributions(FakePipeline(), pd.concat([row(), row()]), BASELINE)    # une seule ligne attendue

    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            top_contributions(FakePipeline(), row(), BASELINE, k=invalid)

    with pytest.raises(ValueError):
        top_contributions(FakePipeline(), row(), BASELINE[["a", "b"]])             # colonne "c" manquante

    with pytest.raises(ValueError):
        top_contributions(FakePipeline(), row(), BASELINE.iloc[0:0])               # référence vide

    with pytest.raises(ValueError):
        top_contributions(FakePipeline(), row(), BASELINE, groups={"g": ["a", "b"]})   # "c" sans groupe

    with pytest.raises(ValueError):
        top_contributions(FakePipeline(), row(), BASELINE, groups={"g1": ["a", "b", "c"], "g2": ["c"]})  # "c" deux fois


def test_input_row_is_not_modified():
    X = row()
    before = X.copy(deep=True)

    top_contributions(FakePipeline(), X, BASELINE)

    pd.testing.assert_frame_equal(X, before)


def test_contribution_is_averaged_over_the_reference_rows():
    # deux références : l'une neutralise a (a=-1), l'autre non (a=+1) -> baisse moyenne = 0.25
    reference = pd.DataFrame([{"a": -1.0, "b": 5.0, "c": 0.0}, {"a": 1.0, "b": 5.0, "c": 0.0}])

    result = top_contributions(FakePipeline(), row(), reference, k=3)

    assert {"feature": "a", "contribution": 0.25} in result


def test_groups_capture_redundant_features():
    # x1 et x2 disent la même chose : en changer UNE ne baisse pas le score, le groupe oui
    class Redundant:
        def predict_proba(self, frame):
            score = 0.1 + 0.8 * ((frame["x1"] > 0) | (frame["x2"] > 0))
            return np.column_stack([1 - score, score])

    X = pd.DataFrame([{"x1": 1.0, "x2": 1.0}])
    reference = pd.DataFrame([{"x1": -1.0, "x2": -1.0}])

    assert top_contributions(Redundant(), X, reference) == []
    assert top_contributions(Redundant(), X, reference, groups={"montant": ["x1", "x2"]}) == [
        {"feature": "montant", "contribution": 0.8}
    ]


def test_feature_groups_cover_every_model_feature_exactly_once():
    from src.ml.explain import FEATURE_GROUPS
    from src.ml.features import FEATURE_COLUMNS

    grouped = [column for columns in FEATURE_GROUPS.values() for column in columns]

    assert sorted(grouped) == sorted(FEATURE_COLUMNS)
