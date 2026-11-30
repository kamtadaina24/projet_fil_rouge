
"""
Tests unitaires du module src.ml.features.

Ces tests ne nécessitent ni PostgreSQL ni MongoDB.

Exécution :
    python -m pytest tests/test_features.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.ml.features import (
    FEATURE_COLUMNS,
    build_features,
    prepare_features,
)


# ============================================================
# 1. CONSTANTES ET FIXTURES
# ============================================================

EXPECTED_COLUMNS = [
    "amount_log",
    "oldbalance_orig_log",
    "oldbalance_dest_log",
    "amount_ratio",
    "empties_account",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]


@pytest.fixture
def transactions():
    """Trois transactions fictives pour les tests."""

    return pd.DataFrame([
        {
            "transaction_type": "TRANSFER",
            "amount": 181.0,
            "oldbalance_orig": 181.0,
            "oldbalance_dest": 0.0,
        },
        {
            "transaction_type": "PAYMENT",
            "amount": 100.0,
            "oldbalance_orig": 5000.0,
            "oldbalance_dest": 0.0,
        },
        {
            "transaction_type": "CASH_OUT",
            "amount": 0.0,
            "oldbalance_orig": 0.0,
            "oldbalance_dest": 21182.0,
        },
    ])


# ============================================================
# 2. TESTS DE BUILD_FEATURES
# ============================================================

def test_columns_and_order_are_fixed(transactions):
    X = build_features(transactions)

    assert list(X.columns) == EXPECTED_COLUMNS
    assert FEATURE_COLUMNS == EXPECTED_COLUMNS


def test_no_leaky_or_identifying_columns(transactions):
    transactions["newbalance_orig"] = 0.0
    transactions["newbalance_dest"] = 0.0
    transactions["is_fraud"] = 1
    transactions["is_flagged_fraud"] = 0
    transactions["step"] = 1
    transactions["origin_account_id"] = "C123"
    transactions["destination_account_id"] = "C456"

    X = build_features(transactions)

    forbidden_columns = (
        "newbalance_orig",
        "newbalance_dest",
        "is_fraud",
        "is_flagged_fraud",
        "step",
        "origin_account_id",
        "destination_account_id",
    )

    for column in forbidden_columns:
        assert column not in X.columns


def test_same_length_and_index(transactions):
    X = build_features(transactions)

    assert len(X) == len(transactions)
    assert X.index.equals(transactions.index)


def test_log_transform(transactions):
    X = build_features(transactions)

    assert X.loc[0, "amount_log"] == pytest.approx(
        np.log1p(181.0)
    )

    assert X.loc[2, "amount_log"] == 0.0


def test_empties_account_flag(transactions):
    X = build_features(transactions)

    assert X["empties_account"].tolist() == [1, 0, 1]


def test_amount_ratio_formula(transactions):
    X = build_features(transactions)

    assert X.loc[0, "amount_ratio"] == pytest.approx(
        181.0 / 182.0
    )

    assert X.loc[1, "amount_ratio"] == pytest.approx(
        100.0 / 5001.0
    )


def test_amount_ratio_is_capped_at_10():
    df = pd.DataFrame([
        {
            "transaction_type": "TRANSFER",
            "amount": 1e6,
            "oldbalance_orig": 10.0,
            "oldbalance_dest": 0.0,
        }
    ])

    X = build_features(df)

    assert X.loc[0, "amount_ratio"] == 10.0


def test_one_hot_type(transactions):
    X = build_features(transactions)

    type_columns = [
        column
        for column in X.columns
        if column.startswith("type_")
    ]

    assert (
        X[type_columns].sum(axis=1) == 1
    ).all()

    assert X.loc[0, "type_TRANSFER"] == 1
    assert X.loc[1, "type_PAYMENT"] == 1
    assert X.loc[2, "type_CASH_OUT"] == 1


def test_no_nan_or_infinite_values(transactions):
    X = build_features(transactions)

    assert not X.isna().any().any()

    assert np.isfinite(
        X.to_numpy(dtype="float64")
    ).all()


def test_input_is_not_modified(transactions):
    before = transactions.copy(deep=True)

    build_features(transactions)

    pd.testing.assert_frame_equal(
        transactions,
        before,
    )


# ============================================================
# 3. TESTS DE VALIDATION
# ============================================================

def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        build_features("not a dataframe")


def test_rejects_empty_dataframe():
    with pytest.raises(ValueError):
        build_features(pd.DataFrame())


def test_rejects_missing_column(transactions):
    df = transactions.drop(columns=["amount"])

    with pytest.raises(ValueError):
        build_features(df)


def test_rejects_unknown_transaction_type(transactions):
    transactions.loc[0, "transaction_type"] = "UNKNOWN"

    with pytest.raises(ValueError):
        build_features(transactions)


@pytest.mark.parametrize(
    "column",
    [
        "amount",
        "oldbalance_orig",
        "oldbalance_dest",
    ],
)
def test_rejects_negative_values(transactions, column):
    transactions.loc[0, column] = -1.0

    with pytest.raises(ValueError):
        build_features(transactions)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_rejects_invalid_numeric_values(
    transactions,
    invalid_value,
):
    transactions.loc[0, "amount"] = invalid_value

    with pytest.raises(ValueError):
        build_features(transactions)


def test_rejects_missing_transaction_type(transactions):
    transactions.loc[0, "transaction_type"] = None

    with pytest.raises(ValueError):
        build_features(transactions)


# ============================================================
# 4. TESTS DE PREPARE_FEATURES
# ============================================================

def test_prepare_features_returns_X_and_y(transactions):
    transactions["is_fraud"] = [1, 0, 1]

    X, y = prepare_features(transactions)

    assert list(X.columns) == EXPECTED_COLUMNS
    assert y.tolist() == [1, 0, 1]
    assert pd.api.types.is_integer_dtype(y.dtype)


def test_prepare_features_requires_target(transactions):
    with pytest.raises(ValueError):
        prepare_features(transactions)


@pytest.mark.parametrize(
    "invalid_target",
    [2, -1, None],
)
def test_prepare_features_rejects_invalid_target(
    transactions,
    invalid_target,
):
    transactions["is_fraud"] = [0, invalid_target, 1]

    with pytest.raises(ValueError):
        prepare_features(transactions)


def test_prepare_features_preserves_index(transactions):
    transactions.index = [10, 20, 30]
    transactions["is_fraud"] = [1, 0, 1]

    X, y = prepare_features(transactions)

    assert X.index.equals(transactions.index)
    assert y.index.equals(transactions.index)


def test_prepare_features_does_not_modify_input(transactions):
    transactions["is_fraud"] = [1, 0, 1]

    before = transactions.copy(deep=True)

    prepare_features(transactions)

    pd.testing.assert_frame_equal(
        transactions,
        before,
    )


# ============================================================
# 5. TESTS AJOUTÉS APRÈS REVUE
# ============================================================

@pytest.mark.parametrize("column", ["amount", "oldbalance_orig", "oldbalance_dest"])
def test_rejects_small_negative_values(transactions, column):
    # -0.5 donne un log1p fini : seul le contrôle de signe peut le refuser
    transactions.loc[0, column] = -0.5

    with pytest.raises(ValueError):
        build_features(transactions)


def test_prepare_features_converts_boolean_target_to_integers(transactions):
    # PostgreSQL renvoie is_fraud en booléen
    transactions["is_fraud"] = [True, False, True]

    X, y = prepare_features(transactions)

    assert pd.api.types.is_integer_dtype(y.dtype)
    assert y.tolist() == [1, 0, 1]
