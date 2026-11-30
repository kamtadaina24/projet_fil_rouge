"""Tests du simulateur : charge utile, reproductibilité, aucune fuite de la cible."""

import pandas as pd
import pytest

from src.simulator.stream import sample_transactions, to_payload

ROW = {
    "step": 7, "type": "TRANSFER", "amount": 100.0, "nameOrig": "C1",
    "oldbalanceOrg": 100.0, "nameDest": "C2", "oldbalanceDest": 0.0, "isFraud": 1,
}


def test_payload_never_contains_the_target_nor_balances_after():
    payload = to_payload(ROW, "evt-1")

    assert "is_fraud" not in payload and "isFraud" not in payload
    assert "newbalance_orig" not in payload and "newbalance_dest" not in payload
    assert payload["external_event_id"] == "evt-1"
    assert payload["transaction_type"] == "TRANSFER"


def test_step_is_never_below_one():
    assert to_payload({**ROW, "step": 0}, "e")["step"] == 1


@pytest.fixture
def csv_file(tmp_path):
    rows = []
    for i in range(20000):
        rows.append({"step": 1 + i % 50, "type": "PAYMENT", "amount": 10.0 + i, "nameOrig": f"C{i}",
                     "oldbalanceOrg": 500.0, "newbalanceOrig": 400.0, "nameDest": f"M{i}",
                     "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
                     "isFraud": 1 if i % 100 == 0 else 0, "isFlaggedFraud": 0})
    path = tmp_path / "paysim.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_sample_is_reproducible_and_contains_requested_fraud_share(csv_file):
    first = sample_transactions(csv_file, 20, 0.25, seed=1)
    second = sample_transactions(csv_file, 20, 0.25, seed=1)

    pd.testing.assert_frame_equal(first, second)
    assert int(first["isFraud"].sum()) == 5
    assert len(first) == 20


def test_sample_with_no_fraud_share_contains_no_fraud(csv_file):
    assert sample_transactions(csv_file, 10, 0.0, seed=1)["isFraud"].sum() == 0
