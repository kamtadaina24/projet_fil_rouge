
import pandas as pd
import pytest

from src.etl.validate import validate_chunk


HASH = "a" * 64


@pytest.fixture
def chunk():
    """Crée un petit lot PaySim valide pour les tests."""
    return pd.DataFrame([
        {
            "step": 1,
            "type": "PAYMENT",
            "amount": 9839.64,
            "nameOrig": "C1231006815",
            "oldbalanceOrg": 170136.0,
            "newbalanceOrig": 160296.36,
            "nameDest": "M1979787155",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
            "isFraud": 0,
            "isFlaggedFraud": 0,
            "source_file": HASH,
            "source_row_number": 1,
        },
        {
            "step": 1,
            "type": "TRANSFER",
            "amount": 181.0,
            "nameOrig": "C1305486145",
            "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0,
            "nameDest": "C553264065",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
            "isFraud": 1,
            "isFlaggedFraud": 0,
            "source_file": HASH,
            "source_row_number": 2,
        },
    ])


# ==================================================
# 1. CAS VALIDES
# ==================================================

def test_valid_chunk_passes(chunk):
    result = validate_chunk(chunk)
    assert len(result) == 2


def test_zero_amount_is_accepted(chunk):
    """Les montants à zéro sont autorisés dans PaySim."""
    chunk.loc[0, "amount"] = 0.0
    validate_chunk(chunk)


def test_chunk_starting_after_1_is_accepted(chunk):
    """Un deuxième lot peut commencer à 500001."""
    chunk["source_row_number"] = [500_001, 500_002]
    validate_chunk(chunk)


def test_input_is_not_modified(chunk):
    before = chunk.copy(deep=True)

    validate_chunk(chunk)

    pd.testing.assert_frame_equal(chunk, before)


def test_valid_fraud_transaction_is_accepted(chunk):
    """Une transaction frauduleuse reste une donnée valide."""
    chunk.loc[0, "isFraud"] = 1
    validate_chunk(chunk)


# ==================================================
# 2. STRUCTURE DES DONNÉES
# ==================================================

def test_not_a_dataframe():
    with pytest.raises(TypeError):
        validate_chunk([1, 2, 3])


def test_missing_column(chunk):
    invalid = chunk.drop(columns=["amount"])

    with pytest.raises(
        ValueError,
        match="Colonnes manquantes",
    ):
        validate_chunk(invalid)


def test_empty_chunk(chunk):
    with pytest.raises(
        ValueError,
        match="vide",
    ):
        validate_chunk(chunk.iloc[0:0])


# ==================================================
# 3. VALEURS INVALIDES
# ==================================================

@pytest.mark.parametrize(
    "column, value, message",
    [
        ("type", "BITCOIN", "(?i)type de transaction"),
        ("amount", -1.0, "(?i)montant"),
        ("oldbalanceOrg", -5.0, "(?i)solde"),
        ("newbalanceOrig", -5.0, "(?i)solde"),
        ("oldbalanceDest", -5.0, "(?i)solde"),
        ("newbalanceDest", -5.0, "(?i)solde"),
        ("step", 0, "(?i)étape"),
        ("isFraud", 2, "isFraud"),
        ("isFlaggedFraud", -1, "isFlaggedFraud"),
        ("nameOrig", "M123", "émetteur"),
        ("nameOrig", "Cabc", "émetteur"),
        ("nameDest", "X123", "destinataire"),
        ("nameDest", "Mabc", "destinataire"),
        ("source_row_number", 0, "(?i)numéro de ligne"),
        ("source_file", "paysim.csv", "SHA-256"),
        ("source_file", "A" * 64, "SHA-256"),
    ],
)
def test_invalid_values_are_rejected(
    chunk,
    column,
    value,
    message,
):
    chunk.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        validate_chunk(chunk)


def test_non_integer_step_is_rejected(chunk):
    """Convertir step en float avant d'y insérer 1.5."""
    chunk["step"] = chunk["step"].astype(float)
    chunk.loc[0, "step"] = 1.5

    with pytest.raises(
        ValueError,
        match="(?i)étape",
    ):
        validate_chunk(chunk)


# ==================================================
# 4. VALEURS MANQUANTES ET NON FINIES
# ==================================================

def test_nan_amount_is_rejected(chunk):
    chunk.loc[1, "amount"] = float("nan")

    with pytest.raises(
        ValueError,
        match="(?i)manquante",
    ):
        validate_chunk(chunk)


@pytest.mark.parametrize(
    "value",
    [float("inf"), float("-inf")],
)
def test_infinite_amount_is_rejected(chunk, value):
    chunk.loc[0, "amount"] = value

    with pytest.raises(
        ValueError,
        match="Valeur numérique invalide",
    ):
        validate_chunk(chunk)


def test_missing_account_is_rejected(chunk):
    chunk.loc[0, "nameOrig"] = None

    with pytest.raises(
        ValueError,
        match="Valeur manquante",
    ):
        validate_chunk(chunk)


# ==================================================
# 5. NUMÉROTATION DES TRANSACTIONS
# ==================================================

def test_non_continuous_numbering(chunk):
    chunk["source_row_number"] = [1, 3]

    with pytest.raises(
        ValueError,
        match="non continue",
    ):
        validate_chunk(chunk)


def test_decimal_source_row_number_is_rejected(chunk):
    chunk["source_row_number"] = [1.5, 2.5]

    with pytest.raises(
        ValueError,
        match="Numéro de ligne source invalide",
    ):
        validate_chunk(chunk)


def test_duplicate_row_number_is_rejected(chunk):
    chunk["source_row_number"] = [1, 1]

    with pytest.raises(
        ValueError,
        match="non continue",
    ):
        validate_chunk(chunk)


# ==================================================
# 6. PROVENANCE SHA-256
# ==================================================

def test_several_hashes_in_one_chunk(chunk):
    chunk.loc[1, "source_file"] = "b" * 64

    with pytest.raises(
        ValueError,
        match="plusieurs empreintes",
    ):
        validate_chunk(chunk)


# ==================================================
# 7. QUALITÉ DES MESSAGES D'ERREUR
# ==================================================

def test_error_gives_count_and_first_row(chunk):
    chunk["source_row_number"] = [10, 11]
    chunk.loc[1, "amount"] = -3.0

    with pytest.raises(ValueError) as exc:
        validate_chunk(chunk)

    message = str(exc.value)

    assert "1 transaction" in message
    assert "11" in message


def test_error_reports_multiple_invalid_rows(chunk):
    chunk["amount"] = [-10.0, -20.0]
    chunk["source_row_number"] = [500_001, 500_002]

    with pytest.raises(ValueError) as exc:
        validate_chunk(chunk)

    message = str(exc.value)

    assert "2 transaction" in message
    assert "500001" in message
