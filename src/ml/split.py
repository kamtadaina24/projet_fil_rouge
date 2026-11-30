
"""
Séparation chronologique des transactions PaySim.

Train      : step <= quantile 0.64
Validation : quantile 0.64 < step <= quantile 0.80
Test       : step > quantile 0.80

Toutes les transactions d'un même step restent ensemble.
"""

import math

import pandas as pd


def temporal_split(
    df: pd.DataFrame,
    train_quantile: float = 0.64,
    val_quantile: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Découpe un DataFrame en trois ensembles chronologiques.

    Les quantiles sont calculés sur toutes les lignes,
    ce qui tient compte du nombre de transactions par step.

    Retourne :
        train_df, val_df, test_df
    """

    # 1. Vérifier le type d'entrée
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df doit être un DataFrame pandas"
        )

    # 2. Refuser un DataFrame vide
    if df.empty:
        raise ValueError(
            "Le DataFrame est vide"
        )

    # 3. Vérifier la présence de step
    if "step" not in df.columns:
        raise ValueError(
            "La colonne step est obligatoire"
        )

    # 4. Vérifier les quantiles
    if (
        isinstance(train_quantile, bool)
        or isinstance(val_quantile, bool)
        or not isinstance(train_quantile, (int, float))
        or not isinstance(val_quantile, (int, float))
        or not math.isfinite(train_quantile)
        or not math.isfinite(val_quantile)
        or not 0 < train_quantile < val_quantile < 1
    ):
        raise ValueError(
            "Les quantiles doivent respecter : "
            "0 < train_quantile < val_quantile < 1"
        )

    # 5. Vérifier les valeurs de step
    steps = pd.to_numeric(
        df["step"],
        errors="coerce",
    )

    if steps.isna().any():
        raise ValueError(
            "La colonne step contient des valeurs "
            "manquantes ou non numériques"
        )

    if not steps.map(math.isfinite).all():
        raise ValueError(
            "La colonne step contient des valeurs infinies"
        )

    # PaySim commence à step = 1
    if (steps < 1).any():
        raise ValueError(
            "Les valeurs de step doivent être >= 1"
        )

    # 6. Calculer les seuils
    c_train = steps.quantile(train_quantile)
    c_val = steps.quantile(val_quantile)

    # 7. Créer les trois ensembles
    train_df = df.loc[
        steps <= c_train
    ].copy()

    val_df = df.loc[
        (steps > c_train) & (steps <= c_val)
    ].copy()

    test_df = df.loc[
        steps > c_val
    ].copy()

    # 8. Refuser les ensembles vides
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "La séparation produit un ensemble vide. "
            "Il faut davantage d'étapes distinctes "
            "ou des quantiles différents."
        )

    # 9. Vérifier l'ordre chronologique
    if not (
        train_df["step"].max() < val_df["step"].min()
        and val_df["step"].max() < test_df["step"].min()
    ):
        raise RuntimeError(
            "Chevauchement temporel détecté"
        )

    # 10. Vérifier la conservation des lignes
    if (
        len(train_df) + len(val_df) + len(test_df)
        != len(df)
    ):
        raise RuntimeError(
            "Certaines transactions ont été perdues"
        )

    return train_df, val_df, test_df
