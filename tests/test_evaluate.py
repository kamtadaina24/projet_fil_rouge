import numpy as np
import pytest
from sklearn.metrics import recall_score

from src.ml.evaluate import choose_threshold

Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
PROBA = np.array([0.1, 0.2, 0.35, 0.6, 0.4, 0.5, 0.8, 0.9])


def test_threshold_keeps_the_target_recall_with_best_precision():
    # recall 85 % impose de garder les 4 fraudes : seuil 0.4 (précision 4/5)
    assert choose_threshold(Y, PROBA, target_recall=0.85) == pytest.approx(0.4)


def test_lower_target_recall_gives_higher_threshold():
    # recall 50 % : il suffit de garder 2 fraudes sur 4 -> seuil 0.8 (précision 100 %)
    assert choose_threshold(Y, PROBA, target_recall=0.50) == pytest.approx(0.8)


@pytest.mark.parametrize("target", [0.5, 0.75, 0.85, 1.0])
def test_recall_at_chosen_threshold_reaches_target(target):
    threshold = choose_threshold(Y, PROBA, target_recall=target)
    predictions = (PROBA >= threshold).astype(int)
    assert recall_score(Y, predictions) >= target


def test_threshold_is_between_0_and_1():
    assert 0.0 <= choose_threshold(Y, PROBA) <= 1.0


def test_tie_on_precision_keeps_the_highest_threshold():
    # précision 1.0 aux seuils 0.9 et 0.8 ; rappel visé 25 % atteint dès 0.9
    y = np.array([1, 1, 0, 1, 1])
    proba = np.array([0.9, 0.8, 0.7, 0.6, 0.5])

    assert choose_threshold(y, proba, target_recall=0.25) == pytest.approx(0.9)


def test_target_recall_of_one_keeps_every_fraud():
    threshold = choose_threshold(Y, PROBA, target_recall=1.0)

    assert (PROBA[Y == 1] >= threshold).all()
