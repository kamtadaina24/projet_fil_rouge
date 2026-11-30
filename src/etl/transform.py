
import pandas as pd


# Correspondance entre PaySim et PostgreSQL.
COLUMN_MAPPING = {
    "step": "step",
    "type": "transaction_type",
    "amount": "amount",
    "nameOrig": "origin_account_id",
    "oldbalanceOrg": "oldbalance_orig",
    "newbalanceOrig": "newbalance_orig",
    "nameDest": "destination_account_id",
    "oldbalanceDest": "oldbalance_dest",
    "newbalanceDest": "newbalance_dest",
    "isFraud": "is_fraud",
    "isFlaggedFraud": "is_flagged_fraud",
    "source_file": "source_file",
    "source_row_number": "source_row_number",
}


def transform_accounts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrait les comptes uniques d'un lot PaySim.

    Retourne les colonnes :
    - account_id
    - account_type

    La déduplication globale sera assurée
    par PostgreSQL lors de l'insertion.
    """

    origins = df[["nameOrig"]].rename(
        columns={"nameOrig": "account_id"}
    )

    destinations = df[["nameDest"]].rename(
        columns={"nameDest": "account_id"}
    )

    accounts = pd.concat(
        [origins, destinations],
        ignore_index=True,
    )

    accounts = accounts.drop_duplicates(
        subset=["account_id"]
    ).reset_index(drop=True)

    accounts["account_type"] = accounts[
        "account_id"
    ].str.startswith("M").map({
        True: "MERCHANT",
        False: "CUSTOMER",
    })

    return accounts[
        ["account_id", "account_type"]
    ]


def transform_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renomme les colonnes PaySim pour PostgreSQL.

    Convertit les indicateurs de fraude en booléens
    et ajoute la provenance batch.
    """

    transactions = df.rename(
        columns=COLUMN_MAPPING
    ).copy()

    transactions["is_fraud"] = (
        transactions["is_fraud"].astype(bool)
    )

    transactions["is_flagged_fraud"] = (
        transactions["is_flagged_fraud"].astype(bool)
    )

    transactions["source_type"] = "batch"
    transactions["external_event_id"] = None

    return transactions[
        [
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
    ]


def transform_chunk(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Transforme un lot PaySim validé.

    Retourne :
    1. accounts : données pour comptes
    2. transactions : données pour transactions
    """

    accounts = transform_accounts(df)
    transactions = transform_transactions(df)

    return accounts, transactions
