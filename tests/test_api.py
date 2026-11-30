"""
Tests de l'API SANS base de données : le dépôt PostgreSQL et le journal
MongoDB sont remplacés par des faux (dependency_overrides).
"""

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.repository import AlertNotFound, EventConflict
from tests.conftest import make_bundle


class FakeRepository:
    def __init__(self):
        self.saved = []
        self.reviews = []
        self.conflict = False

    def save_event(self, tx, risk_score, decision_threshold, model_version, is_alert):
        if self.conflict:
            raise EventConflict("external_event_id déjà utilisé avec un contenu différent")

        self.saved.append(
            {"tx": tx, "score": risk_score, "threshold": decision_threshold,
             "version": model_version, "is_alert": is_alert}
        )
        return {"transaction_id": len(self.saved), "alert_id": 7 if is_alert else None, "replayed": False}

    def list_alerts(self, status, limit):
        return [{"alert_id": 1, "status": status, "limit": limit}]

    def add_review(self, alert_id, analyst_id, decision, comment):
        if alert_id == 404:
            raise AlertNotFound(alert_id)

        self.reviews.append((alert_id, analyst_id, decision, comment))
        return {"decision_id": 1, "alert_id": alert_id, "decision": decision, "decided_at": "2026-11-29T18:00:00+00:00"}

    def ping(self):
        pass


class FakeJournal:
    def __init__(self):
        self.events = []

    def log(self, event):
        self.events.append(event)


@pytest.fixture
def setup():
    repository, journal = FakeRepository(), FakeJournal()
    holder = {"bundle": make_bundle(threshold=0.5)}

    main.app.dependency_overrides[main.get_repository] = lambda: repository
    main.app.dependency_overrides[main.get_journal] = lambda: journal
    main.app.dependency_overrides[main.get_bundle] = lambda: holder["bundle"]

    yield TestClient(main.app), repository, journal, holder

    main.app.dependency_overrides.clear()


def payload(**changes):
    body = {
        "external_event_id": "evt-001",
        "step": 5,
        "transaction_type": "TRANSFER",
        "amount": 5000.0,
        "origin_account_id": "C100",
        "destination_account_id": "C200",
        "oldbalance_orig": 5000.0,
        "oldbalance_dest": 0.0,
    }
    body.update(changes)
    return body


def test_health_needs_no_model_or_database():
    main.app.dependency_overrides.clear()
    assert TestClient(main.app).get("/health").json() == {"status": "ok"}


def test_ready_returns_model_version(setup):
    client, *_ = setup
    assert client.get("/ready").json() == {"status": "ready", "model_version": "test-v1"}


def test_risky_transaction_creates_an_alert_with_explanation(setup):
    client, repository, journal, _ = setup

    response = client.post("/predict", json=payload())
    body = response.json()

    assert response.status_code == 200
    assert body["alert"] is True
    assert body["alert_id"] == 7
    assert body["recommendation"] == "verification_supplementaire"
    assert body["risk_score"] >= body["decision_threshold"]
    assert body["model_version"] == "test-v1"
    assert 1 <= len(body["explanation"]) <= 3
    assert all(set(item) == {"feature", "contribution"} for item in body["explanation"])
    assert repository.saved[0]["is_alert"] is True


def test_normal_transaction_is_authorized_without_alert(setup):
    client, repository, _, _ = setup

    body = client.post("/predict", json=payload(
        transaction_type="PAYMENT", destination_account_id="M200",
        amount=20.0, oldbalance_orig=9000.0,
    )).json()

    assert body["alert"] is False
    assert body["alert_id"] is None
    assert body["recommendation"] == "autoriser"
    assert body["explanation"] == []
    assert repository.saved[0]["is_alert"] is False


def test_score_equal_to_threshold_triggers_an_alert(setup):
    client, _, _, holder = setup

    score = client.post("/predict", json=payload()).json()["risk_score"]
    holder["bundle"]["threshold"] = score          # seuil exactement égal au score

    assert client.post("/predict", json=payload(external_event_id="evt-002")).json()["alert"] is True


def test_newbalance_never_changes_the_score(setup):
    client, *_ = setup

    first = client.post("/predict", json=payload()).json()["risk_score"]
    second = client.post("/predict", json=payload(
        external_event_id="evt-002", newbalance_orig=777.0, newbalance_dest=9999.0,
    )).json()["risk_score"]

    assert first == second


def test_journal_receives_the_prediction_after_the_response(setup):
    client, _, journal, _ = setup

    client.post("/predict", json=payload())

    event = journal.events[0]
    assert event["event_id"] == "evt-001"
    assert event["source"] == "api"
    assert event["model_version"] == "test-v1"
    assert event["predicted_fraud"] is True
    assert event["explanation"]


def test_replayed_event_is_not_logged_twice(setup):
    client, repository, journal, _ = setup

    original = repository.save_event
    repository.save_event = lambda *a, **k: {**original(*a, **k), "replayed": True}

    client.post("/predict", json=payload())
    assert journal.events == []


def test_conflicting_event_id_returns_409(setup):
    client, repository, journal, _ = setup
    repository.conflict = True

    response = client.post("/predict", json=payload())

    assert response.status_code == 409
    assert journal.events == []


@pytest.mark.parametrize("changes", [
    {"origin_account_id": "M100"},                 # un marchand ne peut pas émettre
    {"origin_account_id": "X100"},
    {"destination_account_id": "Z9"},
    {"transaction_type": "VIREMENT"},
    {"amount": -1},
    {"oldbalance_orig": -5},
    {"external_event_id": ""},
    {"external_event_id": "   "},
    {"external_event_id": "x" * 101},
    {"step": 0},
    {"is_fraud": 1},                               # champ interdit
    {"origin_account_id": "C" + "1" * 40},
])
def test_invalid_payload_is_rejected_before_any_database_access(setup, changes):
    client, repository, journal, _ = setup

    response = client.post("/predict", json=payload(**changes))

    assert response.status_code == 422
    assert repository.saved == []
    assert journal.events == []


def test_missing_external_event_id_is_rejected(setup):
    client, repository, _, _ = setup
    body = payload()
    del body["external_event_id"]

    assert client.post("/predict", json=body).status_code == 422
    assert repository.saved == []


def test_zero_amount_is_accepted_like_the_dataset(setup):
    client, *_ = setup
    assert client.post("/predict", json=payload(amount=0.0)).status_code == 200


def test_list_alerts_defaults_and_validation(setup):
    client, *_ = setup

    assert client.get("/alerts").json() == [{"alert_id": 1, "status": "PENDING", "limit": 50}]
    assert client.get("/alerts?status=ALL&limit=5").json()[0]["limit"] == 5
    assert client.get("/alerts?status=inconnu").status_code == 422
    assert client.get("/alerts?limit=0").status_code == 422
    assert client.get("/alerts?limit=201").status_code == 422


@pytest.mark.parametrize("decision", ["CONFIRMED_FRAUD", "FALSE_POSITIVE", "NEEDS_REVIEW"])
def test_review_accepts_the_three_decisions(setup, decision):
    client, repository, _, _ = setup

    response = client.patch("/alerts/3/review", json={"analyst_id": "analyste-1", "decision": decision})

    assert response.status_code == 200
    assert repository.reviews[-1][:3] == (3, "analyste-1", decision)


@pytest.mark.parametrize("body", [
    {"analyst_id": "a", "decision": "confirmed"},          # anciennes valeurs refusées
    {"analyst_id": "", "decision": "CONFIRMED_FRAUD"},
    {"analyst_id": "   ", "decision": "CONFIRMED_FRAUD"},
    {"decision": "CONFIRMED_FRAUD"},
    {"analyst_id": "a", "decision": "CONFIRMED_FRAUD", "status": "x"},
])
def test_review_rejects_invalid_bodies(setup, body):
    client, repository, _, _ = setup

    assert client.patch("/alerts/3/review", json=body).status_code == 422
    assert repository.reviews == []


def test_review_unknown_alert_returns_404(setup):
    client, *_ = setup

    response = client.patch("/alerts/404/review", json={"analyst_id": "a", "decision": "NEEDS_REVIEW"})

    assert response.status_code == 404


def test_database_outage_returns_503_without_details(setup):
    import psycopg2

    client, repository, _, _ = setup

    def broken(*args, **kwargs):
        raise psycopg2.OperationalError("connection to server at 10.0.0.5 password=secret failed")

    repository.save_event = broken
    safe_client = TestClient(main.app, raise_server_exceptions=False)

    response = safe_client.post("/predict", json=payload())

    assert response.status_code == 503
    assert "secret" not in response.text and "10.0.0.5" not in response.text


def test_nan_in_raw_json_is_rejected(setup):
    import json

    client, repository, _, _ = setup
    raw = json.dumps(payload()).replace('"amount": 5000.0', '"amount": NaN')

    response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert repository.saved == []


def test_transaction_type_changes_the_score(setup):
    client, *_ = setup

    transfer = client.post("/predict", json=payload()).json()["risk_score"]
    payment = client.post("/predict", json=payload(
        external_event_id="evt-002", transaction_type="PAYMENT",
    )).json()["risk_score"]

    assert transfer != payment


def test_model_inputs_are_only_the_four_known_before_the_transaction(setup, monkeypatch):
    client, *_ = setup
    received = {}
    real_build = main.build_features

    def spy(frame):
        received["columns"] = list(frame.columns)
        return real_build(frame)

    monkeypatch.setattr(main, "build_features", spy)

    client.post("/predict", json=payload(newbalance_orig=1.0, newbalance_dest=2.0, step=9))

    assert received["columns"] == ["transaction_type", "amount", "oldbalance_orig", "oldbalance_dest"]
