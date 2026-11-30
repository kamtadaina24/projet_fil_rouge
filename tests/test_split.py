
"""
Tests unitaires de la séparation chronologique.

Exécution :
    python -m pytest tests/test_split.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.ml.split import temporal_split


def make_df(n=1000):
    """
    100 étapes, 10 transactions par étape
    lorsque n=1000.
    """
    steps = np.repeat(
        np.arange(1, 101),
        n // 100,
    )

    return pd.DataFrame({
        "step": steps,
        "row_id": np.arange(len(steps)),
    })


def make_df_on_boundaries():
    """
    101 étapes (1 à 101), cinq lignes chacune.

    Les quantiles 0.64 et 0.80 correspondent
    exactement aux étapes 65 et 81.
    """
    steps = np.repeat(
        np.arange(1, 102),
        5,
    )

    return pd.DataFrame({
        "step": steps,
        "row_id": np.arange(len(steps)),
    })


# ============================================================
# 1. CONSERVATION DES TRANSACTIONS
# ============================================================

def test_every_row_goes_to_exactly_one_set():
    df = make_df()

    train, val, test = temporal_split(df)

    ids = pd.concat(
        [train, val, test]
    )["row_id"]

    assert len(ids) == len(df)
    assert ids.is_unique


# ============================================================
# 2. ORDRE CHRONOLOGIQUE
# ============================================================

def test_sets_are_strictly_ordered_in_time():
    train, val, test = temporal_split(make_df())

    assert train["step"].max() < val["step"].min()
    assert val["step"].max() < test["step"].min()


def test_a_step_is_never_split_between_two_sets():
    train, val, test = temporal_split(make_df())

    steps = [
        set(train["step"]),
        set(val["step"]),
        set(test["step"]),
    ]

    assert steps[0].isdisjoint(steps[1])
    assert steps[1].isdisjoint(steps[2])
    assert steps[0].isdisjoint(steps[2])


# ============================================================
# 3. PROPORTIONS
# ============================================================

def test_proportions_are_close_to_64_16_20():
    df = make_df()

    train, val, test = temporal_split(df)

    assert abs(len(train) / len(df) - 0.64) < 0.03
    assert abs(len(val) / len(df) - 0.16) < 0.03
    assert abs(len(test) / len(df) - 0.20) < 0.03


# ============================================================
# 4. INDÉPENDANCE DE L'ORDRE INITIAL
# ============================================================

def test_input_order_does_not_matter():
    df = make_df().sample(
        frac=1.0,
        random_state=0,
    )

    train, val, test = temporal_split(df)

    assert (
        train["step"].max()
        < val["step"].min()
        < test["step"].min()
    )


# ============================================================
# 5. IMMUTABILITÉ DES DONNÉES
# ============================================================

def test_input_is_not_modified():
    df = make_df()

    before = df.copy(deep=True)

    temporal_split(df)

    pd.testing.assert_frame_equal(
        df,
        before,
    )


# ============================================================
# 6. CAS LIMITES SUR LES BORNES
# ============================================================

def test_boundary_step_is_kept_and_belongs_to_a_single_set():
    df = make_df_on_boundaries()

    train, val, test = temporal_split(df)

    assert (
        len(train) + len(val) + len(test)
        == len(df)
    )

    assert set(train["step"]).isdisjoint(
        set(val["step"])
    )

    assert set(val["step"]).isdisjoint(
        set(test["step"])
    )

    assert train["step"].max() == 65
    assert val["step"].max() == 81


# ============================================================
# 7. VALIDATION DES ENTRÉES
# ============================================================

def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        temporal_split("not a dataframe")


def test_rejects_empty_dataframe():
    with pytest.raises(ValueError):
        temporal_split(pd.DataFrame())


def test_rejects_missing_step():
    df = pd.DataFrame({
        "amount": [10, 20, 30],
    })

    with pytest.raises(ValueError):
        temporal_split(df)


@pytest.mark.parametrize(
    "train_quantile,val_quantile",
    [
        (0.0, 0.80),
        (0.64, 1.0),
        (0.80, 0.64),
        (0.80, 0.80),
        (-0.1, 0.80),
        (0.64, 1.2),
        (True, 0.80),
        (0.64, False),
        (float("nan"), 0.80),
        ("0.64", 0.80),
        (0.64, None),
    ],
)
def test_rejects_invalid_quantiles(
    train_quantile,
    val_quantile,
):
    with pytest.raises(ValueError):
        temporal_split(
            make_df(),
            train_quantile=train_quantile,
            val_quantile=val_quantile,
        )


@pytest.mark.parametrize(
    "invalid_step",
    [None, "invalid", float("inf"), -1, 0],
)
def test_rejects_invalid_step(invalid_step):
    df = make_df()
    df["step"] = df["step"].astype(object)   # pandas 3 refuse d'écrire "invalid" ou inf dans une colonne int64

    df.loc[0, "step"] = invalid_step

    with pytest.raises(ValueError):
        temporal_split(df)


def test_rejects_insufficient_distinct_steps():
    df = pd.DataFrame({
        "step": [1, 1, 1, 1, 1],
    })

    with pytest.raises(ValueError):
        temporal_split(df)
