"""
API de scoring de fraude.

Lancer :  uvicorn src.api.main:app --port 8000
Docs   :  http://localhost:8000/docs

POST  /predict               score une transaction (idempotent sur external_event_id)
GET   /alerts                alertes, triées par risque, filtrées par statut
PATCH /alerts/{id}/review    décision d'un analyste (supervision humaine)
GET   /health  /ready        vivacité / disponibilité (modèle + base)
"""

import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import psycopg2
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.journal import MongoJournal
from src.api.repository import AlertNotFound, EventConflict, Repository
from src.api.schemas import (
    AlertStatus,
    PredictionOut,
    ReviewIn,
    ReviewOut,
    TransactionIn,
)
from src.ml.explain import FEATURE_GROUPS, top_contributions
from src.ml.features import build_features

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/fraud_model.joblib"))


# ----------------------------------------------------------------------
# Dépendances (remplaçables dans les tests)
# ----------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_bundle() -> dict:
    """Charge UNE fois le modèle produit par src.ml.train (notre propre fichier)."""

    bundle = joblib.load(MODEL_PATH)

    missing = {"pipeline", "threshold", "model_version", "reference"} - set(bundle)

    if missing:
        raise RuntimeError(
            f"Modèle invalide, clés manquantes : {sorted(missing)} (relancer python -m src.ml.train)"
        )

    return bundle


@lru_cache(maxsize=1)
def get_repository() -> Repository:
    return Repository.from_env()


@lru_cache(maxsize=1)
def get_journal() -> MongoJournal:
    return MongoJournal()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

    if get_repository.cache_info().currsize:
        get_repository().close()


app = FastAPI(
    title="Détection de fraude - PaySim",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error(request, error):
    # On ne renvoie QUE le champ et le motif, jamais la valeur reçue :
    # elle peut être non sérialisable (NaN) ou sensible.
    details = [
        {"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.exception_handler(psycopg2.OperationalError)
async def database_unavailable(request, error):
    # Message générique : aucun détail de connexion n'est exposé
    return JSONResponse(status_code=503, content={"detail": "Base de données indisponible"})


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(bundle: dict = Depends(get_bundle), repository: Repository = Depends(get_repository)):
    repository.ping()

    return {"status": "ready", "model_version": bundle["model_version"]}


@app.post("/predict", response_model=PredictionOut)
def predict(
    tx: TransactionIn,
    background_tasks: BackgroundTasks,
    bundle: dict = Depends(get_bundle),
    repository: Repository = Depends(get_repository),
    journal: MongoJournal = Depends(get_journal),
):
    # Seules les 4 informations connues AVANT la transaction entrent
    # dans le modèle (jamais newbalance_*, jamais is_fraud).
    frame = pd.DataFrame([{
        "transaction_type": tx.transaction_type,
        "amount": tx.amount,
        "oldbalance_orig": tx.oldbalance_orig,
        "oldbalance_dest": tx.oldbalance_dest,
    }])

    try:
        X = build_features(frame)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    score = float(bundle["pipeline"].predict_proba(X)[0, 1])
    threshold = float(bundle["threshold"])
    model_version = str(bundle["model_version"])
    is_alert = score >= threshold

    explanation = (
        top_contributions(bundle["pipeline"], X, bundle["reference"], groups=FEATURE_GROUPS)
        if is_alert
        else []
    )

    try:
        saved = repository.save_event(tx, score, threshold, model_version, is_alert)
    except EventConflict as error:
        raise HTTPException(status_code=409, detail=str(error))

    if not saved["replayed"]:
        # Après la réponse : la latence ne dépend pas de MongoDB
        background_tasks.add_task(journal.log, {
            "event_id": tx.external_event_id,
            "transaction_id": saved["transaction_id"],
            "risk_score": score,
            "decision_threshold": threshold,
            "predicted_fraud": is_alert,
            "model_version": model_version,
            "source": "api",
            "explanation": explanation,
        })

    return PredictionOut(
        transaction_id=saved["transaction_id"],
        external_event_id=tx.external_event_id,
        risk_score=score,
        decision_threshold=threshold,
        model_version=model_version,
        alert=is_alert,
        alert_id=saved["alert_id"],
        recommendation="verification_supplementaire" if is_alert else "autoriser",
        explanation=explanation,
        replayed=saved["replayed"],
    )


@app.get("/alerts")
def list_alerts(
    status: AlertStatus = "PENDING",
    limit: int = Query(50, ge=1, le=200),
    repository: Repository = Depends(get_repository),
):
    return repository.list_alerts(status, limit)


@app.patch("/alerts/{alert_id}/review", response_model=ReviewOut)
def review_alert(
    alert_id: int,
    body: ReviewIn,
    repository: Repository = Depends(get_repository),
):
    try:
        return repository.add_review(alert_id, body.analyst_id, body.decision, body.comment)
    except AlertNotFound:
        raise HTTPException(status_code=404, detail="Alerte introuvable")
