"""
Schémas d'entrée et de sortie de l'API.

Pydantic valide AVANT tout accès à la base : un format invalide
renvoie 422 sans toucher PostgreSQL. Les contraintes SQL restent
la seconde ligne de défense.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

TransactionType = Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]

AlertStatus = Literal["PENDING", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "NEEDS_REVIEW", "ALL"]

AnalystDecision = Literal["CONFIRMED_FRAUD", "FALSE_POSITIVE", "NEEDS_REVIEW"]

# Montants : jamais NaN ni infini, bornés bien en dessous de NUMERIC(20, 2)
Money = Field(ge=0, le=1e12, allow_inf_nan=False)


class TransactionIn(BaseModel):
    """
    Transaction à scorer.

    is_fraud est volontairement absent : la vérité terrain n'existe pas
    encore au moment du scoring (extra="forbid" refuse tout champ inconnu).
    newbalance_* est accepté pour l'audit mais n'entre JAMAIS dans le modèle.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    external_event_id: str = Field(min_length=1, max_length=100)
    step: Optional[int] = Field(default=None, ge=1, le=2_147_483_647)  # borne de INTEGER
    transaction_type: TransactionType
    amount: float = Money
    origin_account_id: str = Field(pattern=r"^C[0-9]+$", max_length=30)
    destination_account_id: str = Field(pattern=r"^[CM][0-9]+$", max_length=30)
    oldbalance_orig: float = Money
    oldbalance_dest: float = Money
    newbalance_orig: Optional[float] = Field(default=None, ge=0, le=1e12, allow_inf_nan=False)
    newbalance_dest: Optional[float] = Field(default=None, ge=0, le=1e12, allow_inf_nan=False)


class PredictionOut(BaseModel):
    transaction_id: int
    external_event_id: str
    risk_score: float
    decision_threshold: float
    model_version: str
    alert: bool
    alert_id: Optional[int]
    recommendation: Literal["autoriser", "verification_supplementaire"]
    explanation: list[dict]
    replayed: bool


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    analyst_id: str = Field(min_length=1, max_length=100)
    decision: AnalystDecision
    comment: Optional[str] = Field(default=None, max_length=2000)


class ReviewOut(BaseModel):
    decision_id: int
    alert_id: int
    decision: AnalystDecision
    decided_at: str
