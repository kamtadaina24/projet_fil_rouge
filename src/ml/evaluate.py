
"""
Évaluation du modèle de détection de fraude PaySim.

Fonctions :
- choose_threshold : choisir un seuil sur la validation.
- evaluate_model : calculer les métriques du modèle.

Important :
Le seuil doit être choisi uniquement sur le jeu
de validation, jamais sur le jeu de test.
"""

import numpy as np

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def _validate_inputs(y_true, proba):
    """
    Vérifie les étiquettes réelles et les probabilités.

    Retourne deux tableaux NumPy :
        y_true : valeurs binaires 0 ou 1
        proba  : probabilités entre 0 et 1
    """

    y_true = np.asarray(y_true)
    proba = np.asarray(proba)

    # Les données doivent être des vecteurs
    if y_true.ndim != 1 or proba.ndim != 1:
        raise ValueError(
            "y_true et proba doivent être des vecteurs 1D"
        )

    # Les vecteurs ne doivent pas être vides
    if len(y_true) == 0:
        raise ValueError(
            "Les données ne peuvent pas être vides"
        )

    # Les deux vecteurs doivent avoir la même taille
    if len(y_true) != len(proba):
        raise ValueError(
            "y_true et proba doivent avoir la même longueur"
        )

    # Vérifier les étiquettes
    if not np.isin(y_true, [0, 1, False, True]).all():
        raise ValueError(
            "y_true doit contenir uniquement 0 ou 1"
        )

    # Conversion des étiquettes en entiers
    y_true = y_true.astype(int)

    # Vérifier les probabilités
    try:
        proba = proba.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "proba doit contenir des valeurs numériques"
        ) from exc

    if not np.isfinite(proba).all():
        raise ValueError(
            "proba contient des valeurs non finies"
        )

    if ((proba < 0) | (proba > 1)).any():
        raise ValueError(
            "Les probabilités doivent être entre 0 et 1"
        )

    return y_true, proba


def _validate_threshold(threshold):
    """
    Vérifie qu'un seuil est un nombre fini entre 0 et 1.
    """

    if isinstance(threshold, (bool, np.bool_, str)):
        raise ValueError(
            "Le seuil doit être un nombre entre 0 et 1"
        )

    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Le seuil doit être numérique"
        ) from exc

    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(
            "Le seuil doit être compris entre 0 et 1"
        )

    return value


def choose_threshold(
    y_true,
    proba,
    target_recall=0.85,
) -> float:
    """
    Choisit le seuil maximisant la précision parmi
    ceux qui atteignent le rappel cible.

    En cas d'égalité de précision, le seuil le plus
    élevé est retenu.

    Paramètres :
        y_true : étiquettes réelles (0 ou 1)
        proba : probabilités prédites
        target_recall : rappel minimum souhaité

    Retourne :
        float : seuil de décision retenu.

    Convention :
        Une transaction est prédite frauduleuse si
        proba >= seuil.

    Si aucun seuil n'atteint le rappel cible,
    retourne 0.5 comme valeur de repli technique.
    """

    y_true, proba = _validate_inputs(y_true, proba)

    # Vérifier le rappel cible
    target_recall = _validate_threshold(target_recall)

    if not 0 < target_recall <= 1:
        raise ValueError(
            "target_recall doit être dans ]0, 1]"
        )

    # Impossible de calibrer le rappel sans fraude
    if not np.any(y_true == 1):
        raise ValueError(
            "Impossible de choisir un seuil : "
            "aucune fraude dans y_true"
        )

    # Calcul de la courbe précision-rappel
    precision, recall, thresholds = (
        precision_recall_curve(y_true, proba)
    )

    # Le dernier point de precision et recall
    # n'a pas de seuil correspondant.
    precision = precision[:-1]
    recall = recall[:-1]

    # Identifier les seuils respectant le rappel
    valid_indices = np.where(
        recall >= target_recall
    )[0]

    if len(valid_indices) == 0:
        return 0.5

    # Meilleure précision parmi les seuils valides
    best_precision = np.max(
        precision[valid_indices]
    )

    best_indices = valid_indices[
        np.isclose(
            precision[valid_indices],
            best_precision,
            rtol=0.0,
            atol=1e-12,
        )
    ]

    # En cas d'égalité, prendre le seuil le plus élevé
    best_threshold = np.max(
        thresholds[best_indices]
    )

    return float(best_threshold)


def evaluate_model(
    y_true,
    proba,
    threshold=0.5,
) -> dict:
    """
    Calcule les métriques de classification.

    Métriques :
        pr_auc    : Average Precision (AP)
        precision : proportion d'alertes correctes
        recall    : proportion de fraudes détectées
        f1        : équilibre précision / rappel

    Retourne un dictionnaire de métriques.
    """

    y_true, proba = _validate_inputs(y_true, proba)

    threshold = _validate_threshold(threshold)

    # Décision binaire selon le seuil
    predictions = (
        proba >= threshold
    ).astype(int)

    # Average Precision :
    # résumé de la courbe précision-rappel
    pr_auc = average_precision_score(
        y_true,
        proba,
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "alerts": int(tp + fp),
        "alert_rate": float((tp + fp) / len(y_true)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "frauds": int(y_true.sum()),
        "rows": int(len(y_true)),
        "pr_auc": float(pr_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
