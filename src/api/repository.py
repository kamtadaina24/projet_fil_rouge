"""
Accès PostgreSQL de l'API.

Toute la logique SQL est ici : main.py ne contient aucune requête.
Une seule transaction par appel : comptes, transaction et alerte sont
enregistrés ensemble, ou pas du tout.
"""

import os
from contextlib import contextmanager
from decimal import Decimal

from psycopg2.pool import ThreadedConnectionPool

from src.config import pg_params


class EventConflict(Exception):
    """Même external_event_id, mais contenu différent."""


class AlertNotFound(Exception):
    """Alerte inexistante."""


def account_type(account_id: str) -> str:
    return "MERCHANT" if account_id.startswith("M") else "CUSTOMER"


class Repository:
    def __init__(self, pool: ThreadedConnectionPool):
        self._pool = pool

    @classmethod
    def from_env(cls) -> "Repository":
        # Un pool de connexions réutilisées : ouvrir une connexion par
        # requête ajoute plusieurs ms et fait exploser le p95 en charge.
        pool = ThreadedConnectionPool(
            minconn=1,
            maxconn=int(os.getenv("API_DB_POOL_MAX", "20")),
            options="-c statement_timeout=3000",
            **pg_params(),
        )
        return cls(pool)

    def close(self) -> None:
        self._pool.closeall()

    @contextmanager
    def _connection(self):
        connection = self._pool.getconn()

        try:
            yield connection
        finally:
            # Une connexion cassée n'est pas remise dans le pool
            self._pool.putconn(connection, close=bool(connection.closed))

    def ping(self) -> None:
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")

    # ------------------------------------------------------------------
    def save_event(
        self,
        tx,
        risk_score: float,
        decision_threshold: float,
        model_version: str,
        is_alert: bool,
    ) -> dict:
        """
        Enregistre comptes, transaction et (si besoin) alerte.

        Idempotent sur external_event_id : rejouer la même requête ne crée
        ni deuxième transaction ni deuxième alerte.
        """

        # Ordre fixe des comptes : évite les verrous croisés entre requêtes
        accounts = sorted(
            {
                (tx.origin_account_id, account_type(tx.origin_account_id)),
                (tx.destination_account_id, account_type(tx.destination_account_id)),
            }
        )

        with self._connection() as connection:
            with connection:  # commit si tout réussit, rollback sinon
                with connection.cursor() as cursor:
                    for account_id, kind in accounts:
                        cursor.execute(
                            "INSERT INTO comptes (account_id, account_type) "
                            "VALUES (%s, %s) ON CONFLICT (account_id) DO NOTHING",
                            (account_id, kind),
                        )

                    cursor.execute(
                        """
                        INSERT INTO transactions (
                            step, transaction_type, amount,
                            origin_account_id, destination_account_id,
                            oldbalance_orig, oldbalance_dest,
                            newbalance_orig, newbalance_dest,
                            source_type, external_event_id
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'api', %s)
                        ON CONFLICT (external_event_id) DO NOTHING
                        RETURNING transaction_id
                        """,
                        (
                            tx.step, tx.transaction_type, tx.amount,
                            tx.origin_account_id, tx.destination_account_id,
                            tx.oldbalance_orig, tx.oldbalance_dest,
                            tx.newbalance_orig, tx.newbalance_dest,
                            tx.external_event_id,
                        ),
                    )
                    row = cursor.fetchone()

                    if row is None:
                        return self._replay(cursor, tx)

                    transaction_id = row[0]
                    alert_id = None

                    if is_alert:
                        cursor.execute(
                            """
                            INSERT INTO alertes
                                (transaction_id, risk_score, decision_threshold, model_version)
                            VALUES (%s, %s, %s, %s)
                            RETURNING alert_id
                            """,
                            (
                                transaction_id,
                                round(risk_score, 6),
                                round(decision_threshold, 6),
                                model_version,
                            ),
                        )
                        alert_id = cursor.fetchone()[0]

                    return {"transaction_id": transaction_id, "alert_id": alert_id, "replayed": False}

    @staticmethod
    def _replay(cursor, tx) -> dict:
        cursor.execute(
            """
            SELECT transaction_id, transaction_type, amount,
                   origin_account_id, destination_account_id
            FROM transactions WHERE external_event_id = %s
            """,
            (tx.external_event_id,),
        )
        transaction_id, kind, amount, origin, destination = cursor.fetchone()

        same = (
            kind == tx.transaction_type
            and origin == tx.origin_account_id
            and destination == tx.destination_account_id
            and amount == Decimal(str(round(tx.amount, 2)))
        )

        if not same:
            raise EventConflict(
                "external_event_id déjà utilisé avec un contenu différent"
            )

        cursor.execute(
            "SELECT alert_id FROM alertes WHERE transaction_id = %s ORDER BY alert_id LIMIT 1",
            (transaction_id,),
        )
        alert = cursor.fetchone()

        return {
            "transaction_id": transaction_id,
            "alert_id": alert[0] if alert else None,
            "replayed": True,
        }

    # ------------------------------------------------------------------
    def list_alerts(self, status: str, limit: int) -> list[dict]:
        """
        Le statut d'une alerte est déduit de sa DERNIÈRE décision d'analyste
        (index idx_decisions_alerte_date) ; sans décision : PENDING.
        """

        query = """
            SELECT a.alert_id,
                   a.transaction_id,
                   a.risk_score::float8         AS risk_score,
                   a.decision_threshold::float8 AS decision_threshold,
                   a.model_version,
                   a.created_at,
                   t.external_event_id,
                   t.transaction_type,
                   t.amount::float8             AS amount,
                   t.origin_account_id,
                   t.destination_account_id,
                   COALESCE(d.decision, 'PENDING') AS status
            FROM alertes a
            JOIN transactions t USING (transaction_id)
            LEFT JOIN LATERAL (
                SELECT decision
                FROM decisions_analyste
                WHERE alert_id = a.alert_id
                ORDER BY decided_at DESC, decision_id DESC
                LIMIT 1
            ) d ON TRUE
            WHERE %(status)s = 'ALL' OR COALESCE(d.decision, 'PENDING') = %(status)s
            ORDER BY a.risk_score DESC, a.alert_id
            LIMIT %(limit)s
        """

        with self._connection() as connection:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(query, {"status": status, "limit": limit})
                    columns = [column[0] for column in cursor.description]
                    return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def add_review(self, alert_id: int, analyst_id: str, decision: str, comment: str | None) -> dict:
        """Ajoute une décision (historique conservé, jamais d'UPDATE)."""

        with self._connection() as connection:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO decisions_analyste (alert_id, analyst_id, decision, comment)
                        SELECT alert_id, %s, %s, %s FROM alertes WHERE alert_id = %s
                        RETURNING decision_id, decided_at
                        """,
                        (analyst_id, decision, comment, alert_id),
                    )
                    row = cursor.fetchone()

                    if row is None:
                        raise AlertNotFound(alert_id)

                    return {
                        "decision_id": row[0],
                        "alert_id": alert_id,
                        "decision": decision,
                        "decided_at": row[1].isoformat(),
                    }
