"""
Journal des prédictions dans MongoDB, sans jamais bloquer l'API.

PostgreSQL reste la source de vérité : une panne de MongoDB fait perdre
un journal technique, jamais une décision.
"""

import logging
import time

from src.etl.load_mongo import (
    create_mongo_indexes,
    get_mongo_client,
    get_prediction_collection,
    save_prediction,
)

logger = logging.getLogger("fraud.journal")

RETRY_AFTER_SECONDS = 30


class MongoJournal:
    def __init__(self, timeout_ms: int = 500):
        self._timeout_ms = timeout_ms
        self._collection = None
        self._retry_at = 0.0

    def _get_collection(self):
        if self._collection is None:
            # Un seul client réutilisé : un client par requête ferait
            # exploser la latence. Délai court : panne détectée vite.
            client = get_mongo_client(timeout_ms=self._timeout_ms)
            collection = get_prediction_collection(client)
            create_mongo_indexes(collection)
            self._collection = collection

        return self._collection

    def log(self, event: dict) -> None:
        # Disjoncteur : après un échec, on n'essaie plus pendant 30 s
        if time.monotonic() < self._retry_at:
            return

        try:
            save_prediction(self._get_collection(), event)
        except Exception as error:
            self._collection = None
            self._retry_at = time.monotonic() + RETRY_AFTER_SECONDS
            # Le type de l'erreur suffit : jamais de secret dans les logs
            logger.warning("Journal MongoDB indisponible (%s)", type(error).__name__)
