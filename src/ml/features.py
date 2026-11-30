
"""
Construction des variables prédictives pour PaySim.

Ce module prépare les données pour le modèle de détection
de fraude et pour la future API.

Variables exclues du modèle :
- step : réservé à la séparation chronologique
- is_fraud : cible, inconnue lors d'une prédiction
- is_flagged_fraud : résultat d'une règle de détection
- newbalance_orig : solde après transaction
- newbalance_dest : solde après transaction
- identifiants des comptes

Le modèle utilise exactement 10 variables numériques.
"""

import numpy as np
import pandas as pd


# ============================================================
# 1. CONSTANTES
# ============================================================

VALID_TRANSACTION_TYPES = {
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "CASH_IN",
    "DEBIT",
}

REQUIRED_INPUT_COLUMNS = [
    "transaction_type",
    "amount",
    "oldbalance_orig",
    "oldbalance_dest",
]

FEATURE_COLUMNS = [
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


# ============================================================
# 2. CONSTRUCTION DES VARIABLES
# ============================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construit les 10 variables du modèle.

    Cette fonction ne nécessite pas is_fraud.
    Elle peut donc être utilisée :
    - pendant l'entraînement ;
    - pendant l'évaluation ;
    - dans la future API de prédiction.

    Le DataFrame d'origine n'est pas modifié.

    Returns:
        pd.DataFrame : exactement 10 colonnes, dans
        l'ordre défini par FEATURE_COLUMNS.
    """

    # Vérification du type d'entrée
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Les données doivent être un DataFrame pandas"
        )

    # Vérification du contenu
    if df.empty:
        raise ValueError(
            "Le DataFrame est vide"
        )

    # Vérification des colonnes obligatoires
    missing_columns = [
        column
        for column in REQUIRED_INPUT_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    # Copie pour ne pas modifier les données originales
    data = df[REQUIRED_INPUT_COLUMNS].copy()

    # Valeurs manquantes
    if data.isna().any().any():
        raise ValueError(
            "Les données contiennent des valeurs manquantes"
        )

    # Types de transaction autorisés
    if not data["transaction_type"].isin(
        VALID_TRANSACTION_TYPES
    ).all():
        raise ValueError(
            "Type de transaction inconnu"
        )

    # Validation des colonnes numériques
    numeric_columns = [
        "amount",
        "oldbalance_orig",
        "oldbalance_dest",
    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        ).astype("float64")

        # Rejeter NaN et infini
        if not np.isfinite(data[column]).all():
            raise ValueError(
                f"Valeur non finie dans {column}"
            )

        # Les montants et soldes ne sont pas négatifs
        if (data[column] < 0).any():
            raise ValueError(
                f"Valeur négative dans {column}"
            )

    # Construction du DataFrame de sortie
    X = pd.DataFrame(index=data.index)

    # --------------------------------------------------------
    # Variable 1 : logarithme du montant
    # --------------------------------------------------------

    X["amount_log"] = np.log1p(
        data["amount"]
    )

    # --------------------------------------------------------
    # Variable 2 : logarithme du solde émetteur
    # --------------------------------------------------------

    X["oldbalance_orig_log"] = np.log1p(
        data["oldbalance_orig"]
    )

    # --------------------------------------------------------
    # Variable 3 : logarithme du solde destinataire
    # --------------------------------------------------------

    X["oldbalance_dest_log"] = np.log1p(
        data["oldbalance_dest"]
    )

    # --------------------------------------------------------
    # Variable 4 : ratio montant / solde émetteur
    #
    # +1 évite la division par zéro.
    # Le ratio est plafonné à 10.
    # --------------------------------------------------------

    X["amount_ratio"] = (
        data["amount"]
        / (data["oldbalance_orig"] + 1.0)
    ).clip(upper=10.0)

    # --------------------------------------------------------
    # Variable 5 : montant >= solde initial
    #
    # Par convention, 0 >= 0 donne également 1.
    # --------------------------------------------------------

    X["empties_account"] = (
        data["amount"] >= data["oldbalance_orig"]
    ).astype(int)

    # --------------------------------------------------------
    # Variables 6 à 10 : encodage one-hot du type
    # --------------------------------------------------------

    for transaction_type in sorted(
        VALID_TRANSACTION_TYPES
    ):

        column_name = f"type_{transaction_type}"

        X[column_name] = (
            data["transaction_type"] == transaction_type
        ).astype(int)

    # Ordre fixe des variables
    X = X[FEATURE_COLUMNS]

    # Dernier contrôle de sécurité
    if not np.isfinite(
        X.to_numpy(dtype="float64")
    ).all():
        raise ValueError(
            "Les variables calculées contiennent "
            "des valeurs non finies"
        )

    return X


# ============================================================
# 3. PRÉPARATION DE LA CIBLE
# ============================================================

def prepare_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prépare les variables X et la cible y.

    Cette fonction est destinée à l'entraînement
    et à l'évaluation, pas à l'API.

    Returns:
        X : DataFrame des 10 variables prédictives.
        y : Series contenant uniquement 0 ou 1.
    """

    # Construction des variables sans utiliser la cible
    X = build_features(df)

    # La cible doit être présente
    if "is_fraud" not in df.columns:
        raise ValueError(
            "La colonne is_fraud est obligatoire "
            "pour l'entraînement"
        )

    y = df["is_fraud"].copy()

    # Vérifier les valeurs manquantes
    if y.isna().any():
        raise ValueError(
            "La cible contient des valeurs manquantes"
        )

    # Seules les valeurs 0 et 1 sont autorisées
    if not y.isin([0, 1, False, True]).all():
        raise ValueError(
            "La cible is_fraud doit contenir 0 ou 1"
        )

    # Conversion en entiers
    y = y.astype(int)

    return X, y
