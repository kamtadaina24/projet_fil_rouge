"""
Simulateur de flux : envoie des transactions une par une à l'API et mesure
le taux de succès et la latence.

Lancer (API démarrée, modèle entraîné) :
    python -m src.simulator.stream                       # 1 000 requêtes
    python -m src.simulator.stream --requests 200 --fraud-share 0.10

Objectifs mesurés : succès >= 99,9 % et latence p95 < 200 ms.
Sortie : reports/load_test.json

Les transactions envoyées sont ENREGISTRÉES (source_type = 'api') : elles
n'affectent pas l'entraînement, qui lit uniquement les lignes 'batch'.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CSV_PATH = Path("data/raw/paysim.csv")
OUTPUT_PATH = Path("reports/load_test.json")

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest", "oldbalanceDest", "isFraud"]

TARGET_SUCCESS_PCT = 99.9
TARGET_P95_MS = 200.0


def sample_transactions(csv_path: Path, n: int, fraud_share: float, seed: int) -> pd.DataFrame:
    """
    Échantillon reproductible : une part de vraies fraudes (pour exercer le
    chemin « alerte ») et le reste de transactions légitimes.
    """

    rng = np.random.default_rng(seed)
    frauds, legit = [], []

    for chunk in pd.read_csv(csv_path, usecols=COLUMNS, chunksize=500_000):
        frauds.append(chunk[chunk["isFraud"] == 1])
        # 0,5 % des légitimes suffisent largement pour tirer n lignes
        legit.append(chunk[chunk["isFraud"] == 0].sample(frac=0.005, random_state=int(rng.integers(1_000_000))))

    frauds = pd.concat(frauds)
    legit = pd.concat(legit)

    n_fraud = min(round(n * fraud_share), len(frauds))
    n_legit = min(n - n_fraud, len(legit))

    sample = pd.concat([
        frauds.sample(n_fraud, random_state=seed),
        legit.sample(n_legit, random_state=seed),
    ])

    return sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def to_payload(row: dict, event_id: str) -> dict:
    return {
        "external_event_id": event_id,
        "step": max(int(row["step"]), 1),
        "transaction_type": row["type"],
        "amount": float(row["amount"]),
        "origin_account_id": row["nameOrig"],
        "destination_account_id": row["nameDest"],
        "oldbalance_orig": float(row["oldbalanceOrg"]),
        "oldbalance_dest": float(row["oldbalanceDest"]),
        # isFraud n'est JAMAIS envoyé : l'API le refuse (champ inconnu)
    }


def run(api_url: str, n: int, fraud_share: float, seed: int, csv_path: Path) -> dict:
    sample = sample_transactions(csv_path, n, fraud_share, seed)
    run_id = f"sim-{int(time.time())}"

    session = requests.Session()   # connexion HTTP réutilisée, comme un vrai client
    latencies, successes, alerts, failures = [], 0, 0, {}

    for index, row in enumerate(sample.to_dict(orient="records")):
        payload = to_payload(row, f"{run_id}-{index}")
        started = time.perf_counter()

        try:
            response = session.post(f"{api_url}/predict", json=payload, timeout=5)
            elapsed = (time.perf_counter() - started) * 1000
            latencies.append(elapsed)

            if response.status_code == 200:
                successes += 1
                alerts += int(response.json()["alert"])
            else:
                failures[response.status_code] = failures.get(response.status_code, 0) + 1
        except requests.RequestException as error:
            latencies.append((time.perf_counter() - started) * 1000)
            failures[type(error).__name__] = failures.get(type(error).__name__, 0) + 1

    sent = len(sample)

    if sent < n:
        print(f"ATTENTION : {sent} transactions disponibles dans le CSV pour {n} demandées")

    success_pct = 100 * successes / sent
    p95 = float(np.percentile(latencies, 95))

    return {
        "requests_requested": n,
        "requests": sent,
        "success_pct": round(success_pct, 3),
        "failures": failures,
        "alerts": alerts,
        "latency_ms": {
            "mean": round(float(np.mean(latencies)), 1),
            "p50": round(float(np.percentile(latencies, 50)), 1),
            "p95": round(p95, 1),
            "p99": round(float(np.percentile(latencies, 99)), 1),
            "max": round(float(np.max(latencies)), 1),
        },
        "targets": {"success_pct": TARGET_SUCCESS_PCT, "p95_ms": TARGET_P95_MS},
        "success_target_met": success_pct >= TARGET_SUCCESS_PCT,
        "latency_target_met": p95 < TARGET_P95_MS,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Test de charge de l'API de scoring")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--fraud-share", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    args = parser.parse_args()

    if args.requests < 1 or not 0 <= args.fraud_share <= 1:
        parser.error("--requests >= 1 et 0 <= --fraud-share <= 1")

    random.seed(args.seed)

    try:
        requests.get(f"{args.api_url}/health", timeout=3).raise_for_status()
    except requests.RequestException:
        print("API injoignable : lancer d'abord  uvicorn src.api.main:app --port 8000")
        return 2

    result = run(args.api_url, args.requests, args.fraud_share, args.seed, args.csv)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    return 0 if result["success_target_met"] and result["latency_target_met"] else 1


if __name__ == "__main__":
    sys.exit(main())
