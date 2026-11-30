import math

import pytest
from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from src.etl.load_mongo import (
    get_mongo_client,
    validate_prediction,
    save_prediction,
)


@pytest.fixture
def valid_prediction():
    return {
        "event_id": "event-001",
        "transaction_id": 123,
        "risk_score": 0.92,
        "decision_threshold": 0.50,
        "predicted_fraud": True,
        "model_version": "test-v1",
        "source": "test",
    }


def test_valid_prediction(valid_prediction):
    validate_prediction(valid_prediction)


def test_missing_field(valid_prediction):
    del valid_prediction["event_id"]
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


def test_empty_event_id(valid_prediction):
    valid_prediction["event_id"] = " "
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


@pytest.mark.parametrize("transaction_id", [0, -1, True, 1.5])
def test_invalid_transaction_id(valid_prediction, transaction_id):
    valid_prediction["transaction_id"] = transaction_id
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


@pytest.mark.parametrize("score", [1.2, -0.1, math.nan, math.inf, True])
def test_invalid_score(valid_prediction, score):
    valid_prediction["risk_score"] = score
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


def test_inconsistent_prediction(valid_prediction):
    valid_prediction["predicted_fraud"] = False
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


def test_explanation_optional(valid_prediction):
    validate_prediction(valid_prediction)


def test_valid_explanation(valid_prediction):
    valid_prediction["explanation"] = [{"feature": "amount", "importance": 0.45}]
    validate_prediction(valid_prediction)


@pytest.mark.parametrize("explanation", ["incorrect", {"feature": "amount"}, [123]])
def test_invalid_explanation(valid_prediction, explanation):
    valid_prediction["explanation"] = explanation
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


def test_duplicate_event(valid_prediction):
    class FakeCollection:
        def insert_one(self, document):
            raise DuplicateKeyError("duplicate event_id")

    result = save_prediction(FakeCollection(), valid_prediction)
    assert result["inserted"] is False
    assert result["document_id"] is None


def test_only_expected_fields_are_saved(valid_prediction):
    class FakeResult:
        inserted_id = ObjectId()

    class FakeCollection:
        def __init__(self):
            self.document = None

        def insert_one(self, document):
            self.document = document
            return FakeResult()

    collection = FakeCollection()
    valid_prediction["secret_field"] = "do-not-store"
    result = save_prediction(collection, valid_prediction)
    assert result["inserted"] is True
    assert "secret_field" not in collection.document
    assert set(collection.document) == {
        "event_id", "transaction_id", "risk_score", "decision_threshold",
        "predicted_fraud", "model_version", "source", "explanation", "created_at",
    }
    assert collection.document["explanation"] == []


# ---- tests ajoutés après revue ----
#from src.etl.load_mongo import get_mongo_client


def test_prediction_must_be_a_dict():
    with pytest.raises(TypeError):
        validate_prediction("pas un dictionnaire")


def test_score_equal_to_threshold_is_fraud(valid_prediction):
    valid_prediction["risk_score"] = 0.5
    valid_prediction["decision_threshold"] = 0.5
    valid_prediction["predicted_fraud"] = True
    validate_prediction(valid_prediction)             # >= : le seuil est inclus
    valid_prediction["predicted_fraud"] = False
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


@pytest.mark.parametrize("threshold", [1.2, -0.1, math.nan, True])
def test_invalid_threshold(valid_prediction, threshold):
    valid_prediction["decision_threshold"] = threshold
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


@pytest.mark.parametrize("value", [1, "True", None])
def test_predicted_fraud_must_be_a_real_boolean(valid_prediction, value):
    valid_prediction["predicted_fraud"] = value
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


@pytest.mark.parametrize("field", ["model_version", "source"])
@pytest.mark.parametrize("value", ["", "  ", 12, None])
def test_text_fields_must_be_non_empty_strings(valid_prediction, field, value):
    valid_prediction[field] = value
    with pytest.raises(ValueError):
        validate_prediction(valid_prediction)


def test_saved_explanation_is_a_copy(valid_prediction):
    class FakeResult:
        inserted_id = ObjectId()

    class FakeCollection:
        def insert_one(self, document):
            self.document = document
            return FakeResult()

    item = {"feature": "amount", "importance": 0.45}
    valid_prediction["explanation"] = [item]
    collection = FakeCollection()
    save_prediction(collection, valid_prediction)
    item["importance"] = 999                          # modifié après coup
    assert collection.document["explanation"][0]["importance"] == 0.45


def test_invalid_prediction_is_never_sent_to_mongo(valid_prediction):
    class FakeCollection:
        def insert_one(self, document):
            raise AssertionError("insert_one ne doit pas être appelé")

    valid_prediction["risk_score"] = 5
    with pytest.raises(ValueError):
        save_prediction(FakeCollection(), valid_prediction)


@pytest.mark.parametrize("timeout", [0, -5, 1.5, "5000", True])
def test_invalid_timeout(monkeypatch, timeout):
    monkeypatch.setenv("MONGO_USER", "u")
    monkeypatch.setenv("MONGO_PASSWORD", "p")
    with pytest.raises(ValueError):
        get_mongo_client(timeout_ms=timeout)


@pytest.mark.parametrize("missing", ["MONGO_USER", "MONGO_PASSWORD"])
def test_credentials_are_required(monkeypatch, missing):
    monkeypatch.setenv("MONGO_USER", "u")
    monkeypatch.setenv("MONGO_PASSWORD", "p")
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError) as error:
        get_mongo_client()
    assert missing in str(error.value) or "MONGO_USER" in str(error.value)
