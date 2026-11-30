"""
Comparaison de modèles sur le MÊME découpage temporel (expérience, hors production).

Exécution :
    python -m scripts.compare_models                  # données complètes
    python -m scripts.compare_models --max-step 300   # essai rapide

Règle identique pour tous : seuil choisi sur la VALIDATION (rappel visé),
puis mesure sur le TEST. Aucun modèle n'est sauvegardé.
"""

import argparse
import time

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.evaluate import choose_threshold, evaluate_model
from src.ml.features import prepare_features
from src.ml.split import temporal_split
from src.ml.train import load_training_data


def candidates() -> dict:
    return {
        "régression logistique (actuel)": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
        ]),
        "arbres boostés, classes pondérées": lambda: HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=200, random_state=42),
        "arbres boostés, sans pondération": lambda: HistGradientBoostingClassifier(
            max_iter=200, random_state=42),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-step", type=int, default=None)
    parser.add_argument("--target-recall", type=float, default=0.85)
    args = parser.parse_args()

    df = load_training_data(args.max_step)
    train_df, val_df, test_df = temporal_split(df)

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)
    X_test, y_test = prepare_features(test_df)

    print(f"{len(df):,} transactions")
    for name, y in (("train", y_train), ("validation", y_val), ("test", y_test)):
        print(f"  {name:<10} {len(y):>10,} lignes | {int(y.sum()):>6,} fraudes | taux {y.mean():.4%}")

    print(f"\n{'modèle':<36}{'PR-AUC val':>11}{'PR-AUC test':>12}{'rappel test':>12}{'précision test':>15}{'alertes test':>13}{'durée':>8}")

    for name, build in candidates().items():
        started = time.perf_counter()
        model = build().fit(X_train, y_train)
        elapsed = time.perf_counter() - started

        proba_val = model.predict_proba(X_val)[:, 1]
        proba_test = model.predict_proba(X_test)[:, 1]

        threshold = choose_threshold(y_val, proba_val, args.target_recall)
        val = evaluate_model(y_val, proba_val, threshold)
        test = evaluate_model(y_test, proba_test, threshold)

        print(
            f"{name:<36}{val['pr_auc']:>11.3f}{test['pr_auc']:>12.3f}"
            f"{test['recall']:>12.3f}{test['precision']:>15.3f}{test['alerts']:>13,}{elapsed:>7.0f}s"
        )


if __name__ == "__main__":
    main()
