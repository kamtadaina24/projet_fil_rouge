"""
Entraînement du modèle de détection de fraude.

Exécution :
    python -m src.ml.train                      # données complètes
    python -m src.ml.train --max-step 200       # essai rapide sur les 200 premières étapes

Étapes :
    1. lecture des transactions « batch » dans PostgreSQL (curseur serveur)
    2. découpage temporel train / validation / test (selon step)
    3. entraînement : arbres boostés (HistGradientBoosting, class_weight="balanced")
    4. seuil choisi sur la VALIDATION (rappel visé), test utilisé une seule fois
    5. sauvegarde : modèle + seuil + version, et rapport de métriques
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import psycopg2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import pg_params
from src.ml.evaluate import choose_threshold, evaluate_model
from src.ml.features import FEATURE_COLUMNS, prepare_features
from src.ml.split import temporal_split

DEFAULT_MODEL_PATH = Path("models/fraud_model.joblib")
DEFAULT_REPORT_PATH = Path("reports/metrics.json")
DEFAULT_TARGET_RECALL = 0.85
FETCH_SIZE = 200_000

QUERY = """
    SELECT step,
           transaction_type,
           amount::float8          AS amount,
           oldbalance_orig::float8 AS oldbalance_orig,
           oldbalance_dest::float8 AS oldbalance_dest,
           is_fraud,
           is_flagged_fraud
    FROM transactions
    WHERE source_type = 'batch'
      AND (%(max_step)s::int IS NULL OR step <= %(max_step)s::int)
"""


def load_training_data(max_step: int | None = None) -> pd.DataFrame:
    """
    Lit les transactions par paquets avec un curseur côté serveur :
    PostgreSQL envoie les lignes au fur et à mesure, le client n'en
    garde jamais 6 millions sous forme de tuples Python.
    """

    if max_step is not None and (type(max_step) is not int or max_step < 1):
        raise ValueError("max_step doit être un entier positif")

    columns = [
        "step", "transaction_type", "amount", "oldbalance_orig",
        "oldbalance_dest", "is_fraud", "is_flagged_fraud",
    ]
    frames = []

    connection = psycopg2.connect(**pg_params())

    try:
        with connection.cursor(name="train_cursor") as cursor:
            cursor.itersize = FETCH_SIZE
            cursor.execute(QUERY, {"max_step": max_step})

            while True:
                rows = cursor.fetchmany(FETCH_SIZE)

                if not rows:
                    break

                chunk = pd.DataFrame(rows, columns=columns)
                chunk["step"] = chunk["step"].astype("int32")
                chunk["is_fraud"] = chunk["is_fraud"].astype("int8")
                chunk["is_flagged_fraud"] = chunk["is_flagged_fraud"].astype("int8")
                frames.append(chunk)
    finally:
        connection.close()

    if not frames:
        raise ValueError("Aucune transaction batch trouvée : lancer l'ETL d'abord")

    return pd.concat(frames, ignore_index=True)


def build_pipeline() -> Pipeline:
    """
    Arbres de décision boostés (HistGradientBoostingClassifier).

    Pourquoi pas la régression logistique ? Elle additionne les effets des
    variables, alors que la fraude PaySim est une INTERACTION (un TRANSFER
    ou un CASH_OUT qui vide le compte). Comparaison sur le même découpage :
    scripts/compare_models.py.

    class_weight="balanced" : une fraude pèse environ 770 fois plus qu'une
    transaction légitime. Sans lui, le seuil choisi sur la validation est
    instable (cf. comparaison).

    Pas de standardisation : les arbres ne comparent que des ordres de valeurs.
    """

    return Pipeline(
        steps=[
            (
                "model",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    max_iter=200,
                    random_state=42,
                ),
            ),
        ]
    )


REFERENCE_SIZE = 50


def build_reference(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Échantillon reproductible de transactions légitimes d'entraînement."""

    legitimate = X_train[y_train == 0]

    return legitimate.sample(
        n=min(REFERENCE_SIZE, len(legitimate)),
        random_state=42,
    ).reset_index(drop=True)


def train(
    df: pd.DataFrame,
    target_recall: float = DEFAULT_TARGET_RECALL,
) -> tuple[dict, dict]:
    """Entraîne, choisit le seuil, évalue. Retourne (bundle, rapport)."""

    train_df, val_df, test_df = temporal_split(df)

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)
    X_test, y_test = prepare_features(test_df)

    for name, y in (("train", y_train), ("validation", y_val), ("test", y_test)):
        if y.sum() == 0:
            raise ValueError(
                f"Aucune fraude dans l'ensemble {name} : "
                "augmenter la période (--max-step) ou revoir le découpage"
            )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    proba_val = pipeline.predict_proba(X_val)[:, 1]
    proba_test = pipeline.predict_proba(X_test)[:, 1]

    # Le seuil est choisi sur la validation, JAMAIS sur le test.
    threshold = choose_threshold(y_val, proba_val, target_recall=target_recall)

    version = "hgb-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")

    # Référence : la règle fournie par le jeu de données (isFlaggedFraud)
    rule = evaluate_model(y_test, test_df["is_flagged_fraud"].to_numpy(dtype=float), 0.5)

    report = {
        "model_version": version,
        "model_type": type(pipeline.named_steps["model"]).__name__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_recall": target_recall,
        "threshold": threshold,
        "features": FEATURE_COLUMNS,
        "rows": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "frauds": {"train": int(y_train.sum()), "validation": int(y_val.sum()), "test": int(y_test.sum())},
        "steps": {
            "train": [int(train_df["step"].min()), int(train_df["step"].max())],
            "validation": [int(val_df["step"].min()), int(val_df["step"].max())],
            "test": [int(test_df["step"].min()), int(test_df["step"].max())],
        },
        "validation": evaluate_model(y_val, proba_val, threshold),
        "test": evaluate_model(y_test, proba_test, threshold),
        "baseline_rule_is_flagged_fraud_test": rule,
    }

    bundle = {
        "pipeline": pipeline,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "model_version": version,
        # transactions légitimes typiques de l'ENTRAÎNEMENT, pour expliquer une alerte
        "reference": build_reference(X_train, y_train),
    }

    return bundle, report


def print_report(report: dict) -> None:
    print(f"Version du modèle : {report['model_version']}")
    print(f"Seuil de décision : {report['threshold']:.4f} (rappel visé {report['target_recall']:.0%})")

    for name in ("train", "validation", "test"):
        low, high = report["steps"][name]
        print(
            f"  {name:<10} {report['rows'][name]:>10,} lignes | "
            f"{report['frauds'][name]:>6,} fraudes | steps {low}-{high}"
        )

    for name in ("validation", "test"):
        m = report[name]
        print(
            f"{name.upper():<10} PR-AUC {m['pr_auc']:.3f} | rappel {m['recall']:.3f} | "
            f"précision {m['precision']:.3f} | F1 {m['f1']:.3f} | "
            f"alertes {m['alerts']:,} ({m['alert_rate']:.2%}) | fraudes manquées {m['false_negatives']}"
        )

    rule = report["baseline_rule_is_flagged_fraud_test"]
    print(
        f"RÈGLE isFlaggedFraud (test) : rappel {rule['recall']:.3f} | "
        f"précision {rule['precision']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne le modèle de détection de fraude")
    parser.add_argument("--max-step", type=int, default=None, help="limite aux étapes <= N (essai rapide)")
    parser.add_argument("--target-recall", type=float, default=DEFAULT_TARGET_RECALL)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    print("Lecture des transactions PostgreSQL...")
    df = load_training_data(args.max_step)
    print(f"{len(df):,} transactions lues ({int(df['is_fraud'].sum()):,} fraudes)")

    bundle, report = train(df, args.target_recall)
    print_report(report)

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(bundle, args.model_path)
    args.report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Modèle : {args.model_path}")
    print(f"Rapport : {args.report_path}")


if __name__ == "__main__":
    main()
