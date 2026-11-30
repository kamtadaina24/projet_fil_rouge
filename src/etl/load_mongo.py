
"""
Journalisation des prédictions de fraude dans MongoDB.

Base : fraud_logs
Collection : prediction_logs

PostgreSQL reste la source de vérité.
MongoDB conserve les journaux techniques des prédictions.
"""

import math
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient
from pymongo.errors import DuplicateKeyError


load_dotenv()


# ==================================================
# 1. CONNEXION
# ==================================================

def get_mongo_client(
    timeout_ms: int = 5000,
) -> MongoClient:
    """
    Crée un client MongoDB.

    Pour l'API, un seul client sera créé au démarrage
    et réutilisé pendant toute la durée de vie de l'app.
    """

    if type(timeout_ms) is not int or timeout_ms <= 0:
        raise ValueError(
            "timeout_ms doit être un entier positif"
        )

    username = os.getenv("MONGO_USER")
    password = os.getenv("MONGO_PASSWORD")

    if not username or not password:
        raise ValueError(
            "MONGO_USER et MONGO_PASSWORD "
            "doivent être définis dans .env"
        )

    return MongoClient(
        host=os.getenv("MONGO_HOST", "localhost"),
        port=int(os.getenv("MONGO_PORT", "27017")),
        username=username,
        password=password,
        authSource="admin",
        serverSelectionTimeoutMS=timeout_ms,
    )


def get_prediction_collection(client: MongoClient):
    """Retourne la collection des prédictions."""

    database_name = os.getenv(
        "MONGO_DB",
        "fraud_logs",
    )

    return client[database_name]["prediction_logs"]


# ==================================================
# 2. INDEX
# ==================================================

def create_mongo_indexes(collection) -> None:
    """Crée les index nécessaires."""

    collection.create_index(
        [("event_id", ASCENDING)],
        unique=True,
        name="uq_prediction_event_id",
    )

    collection.create_index(
        [("transaction_id", ASCENDING)],
        name="idx_prediction_transaction",
    )

    collection.create_index(
        [("created_at", ASCENDING)],
        name="idx_prediction_created_at",
    )


# ==================================================
# 3. VALIDATION
# ==================================================

def validate_prediction(prediction: dict) -> None:
    """Valide les données avant insertion."""

    if not isinstance(prediction, dict):
        raise TypeError(
            "La prédiction doit être un dictionnaire"
        )

    required_fields = {
        "event_id",
        "transaction_id",
        "risk_score",
        "decision_threshold",
        "predicted_fraud",
        "model_version",
        "source",
    }

    missing_fields = required_fields - prediction.keys()

    if missing_fields:
        raise ValueError(
            "Champs manquants : "
            + ", ".join(sorted(missing_fields))
        )

    event_id = prediction["event_id"]

    if not isinstance(event_id, str) or not event_id.strip():
        raise ValueError(
            "event_id doit être une chaîne non vide"
        )

    transaction_id = prediction["transaction_id"]

    if (
        type(transaction_id) is not int
        or transaction_id <= 0
    ):
        raise ValueError(
            "transaction_id doit être un entier positif"
        )

    for field in ("risk_score", "decision_threshold"):
        value = prediction[field]

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(
                f"{field} doit être un nombre fini entre 0 et 1"
            )

    if type(prediction["predicted_fraud"]) is not bool:
        raise ValueError(
            "predicted_fraud doit être un booléen"
        )

    expected_decision = (
        prediction["risk_score"]
        >= prediction["decision_threshold"]
    )

    if prediction["predicted_fraud"] != expected_decision:
        raise ValueError(
            "predicted_fraud ne correspond pas "
            "au seuil de décision"
        )

    for field in ("model_version", "source"):
        value = prediction[field]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field} doit être une chaîne non vide"
            )

    explanation = prediction.get("explanation", [])

    if not isinstance(explanation, list):
        raise ValueError(
            "explanation doit être une liste"
        )

    if not all(
        isinstance(item, dict)
        for item in explanation
    ):
        raise ValueError(
            "Chaque élément de explanation "
            "doit être un dictionnaire"
        )


# ==================================================
# 4. INSERTION
# ==================================================

def save_prediction(collection, prediction: dict) -> dict:
    """
    Enregistre une prédiction.

    Une même valeur event_id ne peut être insérée
    qu'une seule fois.
    """

    validate_prediction(prediction)

    # Construction explicite du document :
    # aucun champ supplémentaire n'est recopié.
    document = {
        "event_id": prediction["event_id"],
        "transaction_id": prediction["transaction_id"],
        "risk_score": float(prediction["risk_score"]),
        "decision_threshold": float(
            prediction["decision_threshold"]
        ),
        "predicted_fraud": prediction["predicted_fraud"],
        "model_version": prediction["model_version"],
        "source": prediction["source"],
        "explanation": [
            item.copy()
            for item in prediction.get("explanation", [])
        ],
        "created_at": datetime.now(timezone.utc),
    }

    try:
        result = collection.insert_one(document)

        return {
            "inserted": True,
            "document_id": str(result.inserted_id),
        }

    except DuplicateKeyError:
        return {
            "inserted": False,
            "document_id": None,
        }


# ==================================================
# 5. RECHERCHE
# ==================================================

def find_prediction(collection, event_id: str) -> dict | None:
    """Recherche un journal par event_id."""

    document = collection.find_one(
        {"event_id": event_id}
    )

    if document is None:
        return None

    document["_id"] = str(document["_id"])

    return document


# ==================================================
# 6. TEST MANUEL
# ==================================================

def main() -> None:
    """Teste MongoDB avec une prédiction fictive."""

    client = get_mongo_client()

    try:
        client.admin.command("ping")

        print("Connexion MongoDB réussie")

        collection = get_prediction_collection(client)

        create_mongo_indexes(collection)

        print("Index MongoDB vérifiés")

        prediction = {
            "event_id": "prediction-test-001",
            "transaction_id": 1,
            "risk_score": 0.92,
            "decision_threshold": 0.50,
            "predicted_fraud": True,
            "model_version": "fraud-model-test-v1",
            "source": "test",
            "explanation": [
                {
                    "feature": "amount",
                    "importance": 0.45,
                },
                {
                    "feature": "transaction_type",
                    "importance": 0.30,
                },
            ],
        }

        result = save_prediction(
            collection,
            prediction,
        )

        print("Résultat insertion :", result)

        saved_document = find_prediction(
            collection,
            prediction["event_id"],
        )

        print("Document enregistré :")
        print(saved_document)

    finally:
        client.close()


if __name__ == "__main__":
    main()
