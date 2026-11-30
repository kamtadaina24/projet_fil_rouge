"""
Tests d'intégration : API + vrai PostgreSQL (schéma sql/01_schema.sql chargé).

Désactivés par défaut pour ne jamais toucher une base par accident :
    PowerShell :  $env:RUN_INTEGRATION="1"; python -m pytest -m integration -q
Ils ne créent / ne suppriment que des lignes dont l'identifiant commence par "it-".
"""

import os

import psycopg2
import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.repository import Repository
from src.config import pg_params
from tests.conftest import make_bundle

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1", reason="RUN_INTEGRATION=1 requis"),
]

ACCOUNTS = ("C990001", "C990002", "M990001")


class RecordingJournal:
    def __init__(self):
        self.events = []

    def log(self, event):
        self.events.append(event)


def cleanup(connection):
    with connection, connection.cursor() as cursor:
        cursor.execute("""
            DELETE FROM decisions_analyste WHERE alert_id IN (
                SELECT a.alert_id FROM alertes a JOIN transactions t USING (transaction_id)
                WHERE t.external_event_id LIKE 'it-%')""")
        cursor.execute("""
            DELETE FROM alertes WHERE transaction_id IN (
                SELECT transaction_id FROM transactions WHERE external_event_id LIKE 'it-%')""")
        cursor.execute("DELETE FROM transactions WHERE external_event_id LIKE 'it-%'")
        cursor.execute("""
            DELETE FROM comptes WHERE account_id = ANY(%s)
              AND NOT EXISTS (SELECT 1 FROM transactions
                              WHERE origin_account_id = comptes.account_id
                                 OR destination_account_id = comptes.account_id)""", (list(ACCOUNTS),))


@pytest.fixture
def env():
    connection = psycopg2.connect(**pg_params())
    cleanup(connection)

    repository = Repository.from_env()
    journal = RecordingJournal()
    holder = {"bundle": make_bundle(threshold=0.0)}      # seuil 0 : tout est alerte

    main.app.dependency_overrides[main.get_repository] = lambda: repository
    main.app.dependency_overrides[main.get_journal] = lambda: journal
    main.app.dependency_overrides[main.get_bundle] = lambda: holder["bundle"]

    yield TestClient(main.app), connection, holder, journal

    main.app.dependency_overrides.clear()
    repository.close()
    cleanup(connection)
    connection.close()


def body(event_id="it-001", **changes):
    data = {
        "external_event_id": event_id,
        "step": 3,
        "transaction_type": "TRANSFER",
        "amount": 1500.5,
        "origin_account_id": "C990001",
        "destination_account_id": "C990002",
        "oldbalance_orig": 1500.5,
        "oldbalance_dest": 0.0,
        "newbalance_orig": 0.0,
        "newbalance_dest": 1500.5,
    }
    data.update(changes)
    return data


def query(connection, sql, params=None):
    with connection, connection.cursor() as cursor:
        cursor.execute(sql, params)
        return cursor.fetchall()


def test_prediction_is_stored_with_accounts_and_alert(env):
    client, connection, _, _ = env

    result = client.post("/predict", json=body(transaction_type="TRANSFER")).json()

    assert result["alert"] is True and result["replayed"] is False

    row = query(connection, """
        SELECT t.source_type, t.is_fraud, t.source_file, t.amount, t.newbalance_orig,
               a.model_version, a.decision_threshold, a.risk_score
        FROM transactions t JOIN alertes a USING (transaction_id)
        WHERE t.external_event_id = 'it-001'""")[0]

    assert row[0] == "api" and row[1] is None and row[2] is None   # vérité terrain inconnue
    assert float(row[3]) == 1500.5 and float(row[4]) == 0.0
    assert row[5] == "test-v1" and float(row[6]) == 0.0
    assert 0 <= float(row[7]) <= 1

    kinds = dict(query(connection, "SELECT account_id, account_type FROM comptes WHERE account_id = ANY(%s)", (list(ACCOUNTS),)))
    assert kinds == {"C990001": "CUSTOMER", "C990002": "CUSTOMER"}


def test_merchant_destination_is_created_as_merchant(env):
    client, connection, _, _ = env

    client.post("/predict", json=body(transaction_type="PAYMENT", destination_account_id="M990001"))

    kinds = dict(query(connection, "SELECT account_id, account_type FROM comptes WHERE account_id = ANY(%s)", (list(ACCOUNTS),)))
    assert kinds["M990001"] == "MERCHANT"


def test_replay_creates_no_duplicate_and_returns_same_ids(env):
    client, connection, _, journal = env

    first = client.post("/predict", json=body()).json()
    second = client.post("/predict", json=body()).json()

    assert second["replayed"] is True
    assert second["transaction_id"] == first["transaction_id"]
    assert second["alert_id"] == first["alert_id"]
    assert query(connection, "SELECT count(*) FROM transactions WHERE external_event_id = 'it-001'")[0][0] == 1
    assert query(connection, "SELECT count(*) FROM alertes WHERE transaction_id = %s", (first["transaction_id"],))[0][0] == 1
    assert len(journal.events) == 1


def test_same_event_id_with_other_content_returns_409(env):
    client, connection, _, _ = env

    client.post("/predict", json=body())
    response = client.post("/predict", json=body(amount=99.0))

    assert response.status_code == 409
    assert query(connection, "SELECT count(*) FROM transactions WHERE external_event_id = 'it-001'")[0][0] == 1


def test_no_alert_row_below_threshold(env):
    client, connection, holder, _ = env
    holder["bundle"]["threshold"] = 1.0

    result = client.post("/predict", json=body(
        transaction_type="PAYMENT", destination_account_id="M990001", amount=10.0, oldbalance_orig=9000.0)).json()

    assert result["alert"] is False and result["alert_id"] is None
    assert query(connection, "SELECT count(*) FROM alertes WHERE transaction_id = %s", (result["transaction_id"],))[0][0] == 0


def test_failed_alert_insert_rolls_back_accounts_and_transaction(env):
    client, connection, holder, _ = env
    # model_version dépasse VARCHAR(50) : l'INSERT de l'alerte échoue APRÈS
    # l'insertion des comptes et de la transaction -> tout doit être annulé
    holder["bundle"]["model_version"] = "v" * 51

    response = TestClient(main.app, raise_server_exceptions=False).post("/predict", json=body("it-002"))

    assert response.status_code == 500
    assert query(connection, "SELECT count(*) FROM transactions WHERE external_event_id = 'it-002'")[0][0] == 0
    assert query(connection, "SELECT count(*) FROM comptes WHERE account_id = ANY(%s)", (list(ACCOUNTS),))[0][0] == 0


def test_alert_listing_and_human_review_history(env):
    client, connection, _, _ = env

    alert_id = client.post("/predict", json=body()).json()["alert_id"]

    pending = [a for a in client.get("/alerts?limit=200").json() if a["alert_id"] == alert_id]
    assert pending and pending[0]["status"] == "PENDING"
    assert pending[0]["external_event_id"] == "it-001"

    first = client.patch(f"/alerts/{alert_id}/review", json={"analyst_id": "analyste-1", "decision": "NEEDS_REVIEW", "comment": "à revoir"})
    second = client.patch(f"/alerts/{alert_id}/review", json={"analyst_id": "analyste-2", "decision": "CONFIRMED_FRAUD"})

    assert first.status_code == second.status_code == 200
    assert second.json()["decision_id"] > first.json()["decision_id"]

    # historique conservé : 2 lignes, statut = DERNIÈRE décision
    assert query(connection, "SELECT count(*) FROM decisions_analyste WHERE alert_id = %s", (alert_id,))[0][0] == 2

    listing = lambda status: [a["alert_id"] for a in client.get(f"/alerts?status={status}&limit=200").json()]
    assert alert_id in listing("CONFIRMED_FRAUD")
    assert alert_id not in listing("PENDING")
    assert alert_id not in listing("NEEDS_REVIEW")
    assert alert_id in listing("ALL")


def test_review_of_unknown_alert_returns_404(env):
    client, *_ = env

    assert client.patch("/alerts/999999999/review", json={"analyst_id": "a", "decision": "FALSE_POSITIVE"}).status_code == 404


def test_ready_checks_the_database(env):
    client, *_ = env

    assert client.get("/ready").json()["status"] == "ready"
