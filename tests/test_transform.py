
import pandas as pd

from src.etl.transform import (
    transform_accounts,
    transform_transactions,
    transform_chunk,
)


# ==================================================
# 1. DONNÉES DE TEST
# ==================================================

def make_chunk():
    """
    Crée un petit lot PaySim valide de 2 transactions.

    Ce lot contient :
    - 2 transactions ;
    - 3 comptes distincts ;
    - 1 transaction légitime ;
    - 1 transaction frauduleuse.
    """
    return pd.DataFrame([
        {
            "step": 1,
            "type": "PAYMENT",
            "amount": 100.0,
            "nameOrig": "C123",
            "oldbalanceOrg": 200.0,
            "newbalanceOrig": 100.0,
            "nameDest": "M456",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
            "isFraud": 0,
            "isFlaggedFraud": 0,
            "source_file": "a" * 64,
            "source_row_number": 1,
        },
        {
            "step": 2,
            "type": "TRANSFER",
            "amount": 50.0,
            "nameOrig": "C123",
            "oldbalanceOrg": 100.0,
            "newbalanceOrig": 50.0,
            "nameDest": "C789",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 50.0,
            "isFraud": 1,
            "isFlaggedFraud": 0,
            "source_file": "a" * 64,
            "source_row_number": 2,
        },
    ])


# ==================================================
# 2. TRANSFORMATION DES COMPTES
# ==================================================

def test_accounts_are_unique():
    """Chaque compte apparaît une seule fois."""
    accounts = transform_accounts(make_chunk())

    assert len(accounts) == 3
    assert accounts["account_id"].is_unique


def test_account_types():
    """Les préfixes C et M déterminent le type."""
    accounts = transform_accounts(make_chunk())

    types = dict(zip(
        accounts["account_id"],
        accounts["account_type"],
    ))

    assert types == {
        "C123": "CUSTOMER",
        "M456": "MERCHANT",
        "C789": "CUSTOMER",
    }


def test_account_origin_and_destination_is_unique():
    """
    Un compte présent comme émetteur et destinataire
    ne doit apparaître qu'une seule fois.
    """
    df = make_chunk()

    # C123 est déjà émetteur.
    # Il devient aussi destinataire de la deuxième ligne.
    df.loc[1, "nameDest"] = "C123"

    accounts = transform_accounts(df)

    assert accounts["account_id"].is_unique

    c123 = accounts.loc[
        accounts["account_id"] == "C123"
    ]

    assert len(c123) == 1
    assert c123.iloc[0]["account_type"] == "CUSTOMER"


# ==================================================
# 3. TRANSFORMATION DES TRANSACTIONS
# ==================================================

def test_transaction_columns_are_renamed():
    """Les noms PaySim deviennent des noms SQL."""
    transactions = transform_transactions(make_chunk())

    assert "transaction_type" in transactions.columns
    assert "origin_account_id" in transactions.columns
    assert "destination_account_id" in transactions.columns

    assert "nameOrig" not in transactions.columns
    assert "nameDest" not in transactions.columns


def test_transaction_column_order():
    """
    Vérifie l'ordre exact des colonnes.

    Important : le chargement COPY doit utiliser
    ce même ordre pour éviter toute permutation
    silencieuse des soldes.
    """
    transactions = transform_transactions(make_chunk())

    expected_columns = [
        "step",
        "transaction_type",
        "amount",
        "origin_account_id",
        "destination_account_id",
        "oldbalance_orig",
        "oldbalance_dest",
        "newbalance_orig",
        "newbalance_dest",
        "is_fraud",
        "is_flagged_fraud",
        "source_type",
        "source_file",
        "source_row_number",
        "external_event_id",
    ]

    assert transactions.columns.tolist() == expected_columns


def test_fraud_flags_are_boolean():
    """Les indicateurs 0 et 1 deviennent des booléens."""
    transactions = transform_transactions(make_chunk())

    assert transactions["is_fraud"].dtype == bool
    assert transactions["is_flagged_fraud"].dtype == bool

    assert transactions["is_fraud"].tolist() == [
        False,
        True,
    ]

    assert transactions["is_flagged_fraud"].tolist() == [
        False,
        False,
    ]


def test_batch_metadata():
    """
    Vérifie les informations de provenance.

    Les transactions importées depuis PaySim
    ont source_type='batch' et aucun identifiant API.
    """
    transactions = transform_transactions(make_chunk())

    assert (transactions["source_type"] == "batch").all()
    assert transactions["external_event_id"].isna().all()

    assert transactions["source_row_number"].tolist() == [
        1,
        2,
    ]

    assert (
        transactions["source_file"] == "a" * 64
    ).all()


# ==================================================
# 4. FONCTION PRINCIPALE
# ==================================================

def test_transform_chunk_returns_two_dataframes():
    """
    transform_chunk renvoie :
    1. les comptes ;
    2. les transactions.
    """
    accounts, transactions = transform_chunk(make_chunk())

    assert isinstance(accounts, pd.DataFrame)
    assert isinstance(transactions, pd.DataFrame)

    assert len(accounts) == 3
    assert len(transactions) == 2

    assert accounts.columns.tolist() == [
        "account_id",
        "account_type",
    ]


def test_original_dataframe_is_not_modified():
    """La transformation ne modifie pas les données sources."""
    df = make_chunk()
    before = df.copy(deep=True)

    transform_chunk(df)

    pd.testing.assert_frame_equal(df, before)


# ==================================================
# 5. CAS PARTICULIER PAYSIM
# ==================================================

def test_zero_amount_is_preserved():
    """
    Un montant nul doit être conservé.

    Dans PaySim, certaines transactions frauduleuses
    présentent un montant égal à zéro.
    """
    df = make_chunk()
    df.loc[0, "amount"] = 0.0

    transactions = transform_transactions(df)

    assert transactions.loc[0, "amount"] == 0.0
