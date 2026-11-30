
import re

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
    "source_file",
    "source_row_number",
]

VALID_TYPES = {
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "CASH_IN",
    "DEBIT",
}

BALANCE_COLUMNS = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

NUMERIC_COLUMNS = [
    "step",
    "amount",
    *BALANCE_COLUMNS,
    "isFraud",
    "isFlaggedFraud",
    "source_row_number",
]

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def raise_if_invalid(
    df: pd.DataFrame,
    invalid_mask: pd.Series,
    message: str,
) -> None:
    """
    Arrête la validation si une règle est violée.

    Indique :
    - la nature de l'anomalie ;
    - le nombre de lignes concernées ;
    - le numéro de la première ligne PaySim.
    """
    invalid_mask = pd.Series(
        invalid_mask,
        index=df.index,
    ).fillna(True).astype(bool)

    count = int(invalid_mask.sum())

    if count == 0:
        return

    first_row = df.loc[
        invalid_mask, "source_row_number"
    ].iloc[0]

    raise ValueError(
        f"{message} : "
        f"{count} transaction(s) concernée(s). "
        f"Première ligne PaySim : {first_row}."
    )


def validate_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Valide un lot de transactions PaySim.

    Stratégie : fail-fast.
    Une anomalie arrête le traitement avant chargement.

    Retourne le DataFrame validé sans le modifier.
    """

    # 1. Vérifier la structure du lot.
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Le lot doit être un DataFrame pandas."
        )

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    if df.empty:
        raise ValueError(
            "Le lot de transactions est vide."
        )

    # 2. Vérifier les numéros de ligne en premier.
    # Ils servent à localiser les autres anomalies.
    row_numbers = pd.to_numeric(
        df["source_row_number"],
        errors="coerce",
    )

    invalid_rows = (
        row_numbers.isna()
        | ~np.isfinite(row_numbers)
        | (row_numbers < 1)
        | (row_numbers % 1 != 0)
    )

    if invalid_rows.any():
        count = int(invalid_rows.sum())
        first_position = int(
            np.flatnonzero(invalid_rows.to_numpy())[0]
        ) + 1

        raise ValueError(
            "Numéro de ligne source invalide : "
            f"{count} transaction(s) concernée(s). "
            f"Première position dans le lot : "
            f"{first_position}."
        )

    # 3. Vérifier les valeurs manquantes.
    for col in REQUIRED_COLUMNS:
        raise_if_invalid(
            df,
            df[col].isna(),
            f"Valeur manquante dans {col}",
        )

    # 4. Vérifier les types et valeurs numériques.
    for col in NUMERIC_COLUMNS:
        values = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        invalid_numeric = (
            values.isna()
            | ~np.isfinite(values)
        )

        raise_if_invalid(
            df,
            invalid_numeric,
            f"Valeur numérique invalide dans {col}",
        )

    # 5. Vérifier les étapes PaySim.
    steps = pd.to_numeric(df["step"])

    raise_if_invalid(
        df,
        (steps < 1) | (steps % 1 != 0),
        "Étape PaySim invalide",
    )

    # 6. Vérifier les types de transaction.
    raise_if_invalid(
        df,
        ~df["type"].isin(VALID_TYPES),
        "Type de transaction invalide",
    )

    # 7. Vérifier les montants.
    # Zéro est autorisé : certaines fraudes PaySim
    # ont un montant égal à zéro.
    amounts = pd.to_numeric(df["amount"])

    raise_if_invalid(
        df,
        amounts < 0,
        "Montant négatif",
    )

    # 8. Vérifier les soldes.
    for col in BALANCE_COLUMNS:
        balances = pd.to_numeric(df[col])

        raise_if_invalid(
            df,
            balances < 0,
            f"Solde négatif dans {col}",
        )

    # 9. Vérifier les indicateurs de fraude.
    for col in ["isFraud", "isFlaggedFraud"]:
        values = pd.to_numeric(df[col])

        raise_if_invalid(
            df,
            ~values.isin([0, 1]),
            f"Indicateur invalide dans {col}",
        )

    # 10. Vérifier les comptes émetteurs.
    origin = df["nameOrig"].astype("string")

    invalid_origin = (
        ~origin.str.fullmatch(r"C[0-9]+").fillna(False)
    )

    raise_if_invalid(
        df,
        invalid_origin,
        "Identifiant de compte émetteur invalide",
    )

    # 11. Vérifier les comptes destinataires.
    destination = df["nameDest"].astype("string")

    invalid_destination = (
        ~destination.str.fullmatch(
            r"[CM][0-9]+"
        ).fillna(False)
    )

    raise_if_invalid(
        df,
        invalid_destination,
        "Identifiant de compte destinataire invalide",
    )

    # 12. Vérifier les empreintes SHA-256.
    hashes = df["source_file"].astype("string")

    invalid_hashes = (
        ~hashes.str.fullmatch(
            SHA256_PATTERN.pattern
        ).fillna(False)
    )

    raise_if_invalid(
        df,
        invalid_hashes,
        "Empreinte SHA-256 invalide",
    )

    # Un lot doit provenir d'un seul fichier.
    if hashes.nunique() != 1:
        raise ValueError(
            "Le lot contient plusieurs empreintes "
            "de fichiers sources."
        )

    # 13. Vérifier la continuité des numéros.
    # Un lot peut commencer à 1, 500001, etc.
    expected = np.arange(
        int(row_numbers.iloc[0]),
        int(row_numbers.iloc[0]) + len(df),
    )

    invalid_sequence = (
        row_numbers.to_numpy() != expected
    )

    raise_if_invalid(
        df,
        pd.Series(invalid_sequence, index=df.index),
        "Numérotation source non continue",
    )

    return df
