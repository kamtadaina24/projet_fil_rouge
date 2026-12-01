import os
import uuid

import pandas as pd
import requests
import streamlit as st

API_URL_DEFAULT = os.getenv("API_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 10

# Exemples prêts à l'emploi : un cas ordinaire, deux cas qui ressemblent
# au schéma de fraude de PaySim (le fraudeur vide le compte de la victime).
PRESETS = {
    "Paiement ordinaire": {
        "transaction_type": "PAYMENT",
        "amount": 150.0,
        "origin_account_id": "C1000001",
        "destination_account_id": "M2000001",
        "oldbalance_orig": 5000.0,
        "oldbalance_dest": 0.0,
    },
    "Virement qui vide le compte": {
        "transaction_type": "TRANSFER",
        "amount": 181000.0,
        "origin_account_id": "C1000002",
        "destination_account_id": "C2000002",
        "oldbalance_orig": 181000.0,
        "oldbalance_dest": 0.0,
    },
    "Retrait qui vide le compte": {
        "transaction_type": "CASH_OUT",
        "amount": 250000.0,
        "origin_account_id": "C1000003",
        "destination_account_id": "C2000003",
        "oldbalance_orig": 250000.0,
        "oldbalance_dest": 10000.0,
    },
}
TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
DECISIONS = ["CONFIRMED_FRAUD", "FALSE_POSITIVE", "NEEDS_REVIEW"]
STATUSES = ["PENDING", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "NEEDS_REVIEW", "ALL"]


# ==================================================
# 1. APPELS À L'API
# ==================================================

def call_api(method: str, path: str, **kwargs):
    """
    Appelle l'API et renvoie (code HTTP, corps JSON ou None, message d'erreur).
    Une panne réseau devient un message lisible, jamais une trace Python.
    """

    url = f"{st.session_state.api_url.rstrip('/')}{path}"
    try:
        response = requests.request(method, url, timeout=TIMEOUT_SECONDS, **kwargs)
    except requests.RequestException as error:
        return None, None, f"API injoignable ({type(error).__name__}). Est-elle démarrée ?"

    try:
        body = response.json()
    except ValueError:
        body = None
    return response.status_code, body, None


def explain_error(status: int, body) -> str:
    """Traduit les codes d'erreur de l'API en phrase pour l'utilisateur."""

    if status == 422:
        details = body.get("detail", []) if isinstance(body, dict) else []
        fields = ", ".join(".".join(str(part) for part in item.get("loc", [])[1:]) for item in details)
        return f"Données refusées par la validation (422) : {fields or 'voir le détail'}."
    if status == 409:
        return "Cet identifiant d'événement existe déjà avec un contenu différent (409)."
    if status == 503:
        return "Base de données indisponible (503). Le scoring n'a pas pu être enregistré."
    if status == 404:
        return "Alerte introuvable (404)."
    return f"Erreur inattendue de l'API (HTTP {status})."


# ==================================================
# 2. PAGE
# ==================================================

st.set_page_config(page_title="Détection de fraude PaySim", page_icon="🛡️", layout="wide")

if "api_url" not in st.session_state:
    st.session_state.api_url = API_URL_DEFAULT

with st.sidebar:
    st.header("API de scoring")
    st.session_state.api_url = st.text_input("Adresse de l'API", st.session_state.api_url)
    status, body, error = call_api("GET", "/ready")
    if error:
        st.error(error)
    elif status == 200:
        st.success("API prête")
        st.caption(f"Version du modèle : `{body.get('model_version', '?')}`")
    else:
        st.warning(f"API démarrée mais pas prête (HTTP {status}).")
    st.caption("Les données sont simulées (PaySim). Aucune donnée réelle.")

st.title("Détection de fraude – application de test")

tab_score, tab_alerts = st.tabs(["Scorer une transaction", "Alertes à traiter"])


# ==================================================
# 3. ONGLET « SCORER UNE TRANSACTION »
# ==================================================

with tab_score:
    st.write(
        "Choisissez un exemple ou saisissez une transaction, puis envoyez-la à l'API. "
        "Le score est calculé par le modèle ; une alerte est créée s'il dépasse le seuil."
    )

    preset_name = st.selectbox("Exemple", list(PRESETS), key="preset")
    preset = PRESETS[preset_name]

    with st.form("transaction"):
        left, right = st.columns(2)
        with left:
            transaction_type = st.selectbox(
                "Type de transaction",
                TRANSACTION_TYPES,
                index=TRANSACTION_TYPES.index(preset["transaction_type"]),
                key=f"type-{preset_name}",
            )
            amount = st.number_input(
                "Montant", min_value=0.0, value=preset["amount"], step=100.0, key=f"amount-{preset_name}"
            )
            origin = st.text_input(
                "Compte émetteur (C…)", preset["origin_account_id"], key=f"orig-{preset_name}"
            )
            destination = st.text_input(
                "Compte destinataire (C… ou M…)", preset["destination_account_id"], key=f"dest-{preset_name}"
            )
        with right:
            old_orig = st.number_input(
                "Solde émetteur avant", min_value=0.0, value=preset["oldbalance_orig"],
                step=100.0, key=f"oo-{preset_name}",
            )
            old_dest = st.number_input(
                "Solde destinataire avant", min_value=0.0, value=preset["oldbalance_dest"],
                step=100.0, key=f"od-{preset_name}",
            )
            st.caption(
                "Les soldes après transaction ne sont pas demandés : le modèle ne les utilise jamais "
                "(ils dépendent de la fraude, ce serait une fuite de données)."
            )
        submitted = st.form_submit_button("Envoyer à l'API", type="primary")

    if submitted:
        payload = {
            "external_event_id": f"demo-{uuid.uuid4().hex[:12]}",
            "transaction_type": transaction_type,
            "amount": amount,
            "origin_account_id": origin.strip(),
            "destination_account_id": destination.strip(),
            "oldbalance_orig": old_orig,
            "oldbalance_dest": old_dest,
        }
        status, body, error = call_api("POST", "/predict", json=payload)
        if error:
            st.error(error)
        elif status != 200:
            st.error(explain_error(status, body))
        else:
            st.session_state.last_prediction = body
            st.session_state.last_inputs = {"amount": amount, "old_orig": old_orig}

    result = st.session_state.get("last_prediction")
    if result:
        if result["alert"]:
            st.error(
                f"ALERTE n°{result['alert_id']} – vérification supplémentaire recommandée",
                icon="🚨",
            )
        else:
            st.success("Transaction autorisée", icon="✅")

        inputs = st.session_state.get("last_inputs") or {}
        if inputs.get("amount", 0) > inputs.get("old_orig", 0):
            st.warning(
                "Le montant dépasse le solde de l'émetteur. L'API évalue le risque de fraude, "
                "elle ne vérifie pas que le compte peut payer : ce contrôle relève d'une autre règle métier.",
                icon="⚠️",
            )

        col_score, col_threshold = st.columns(2)
        col_score.metric("Score de risque", f"{result['risk_score']:.6f}")
        col_threshold.metric("Seuil de décision", f"{result['decision_threshold']:.6f}")
        st.caption(f"Version du modèle : `{result['model_version']}`")

        if result["explanation"]:
            st.subheader("Pourquoi cette alerte ?")
            st.caption(
                "Chaque groupe de variables est remplacé par des valeurs de transactions légitimes ; "
                "la barre indique de combien le score baisse."
            )
            explanation = pd.DataFrame(result["explanation"]).set_index("feature")
            st.bar_chart(explanation["contribution"])
        with st.expander("Réponse brute de l'API"):
            st.json(result)


# ==================================================
# 4. ONGLET « ALERTES À TRAITER »
# ==================================================

with tab_alerts:
    st.write("Liste des alertes, de la plus risquée à la moins risquée. L'analyste enregistre sa décision.")

    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    col_status, col_limit = st.columns(2)
    alert_status = col_status.selectbox("Statut", STATUSES, key="alert_status")
    limit = col_limit.slider("Nombre maximum d'alertes", 5, 200, 50, key="alert_limit")

    status, body, error = call_api("GET", "/alerts", params={"status": alert_status, "limit": limit})
    if error:
        st.error(error)
    elif status != 200:
        st.error(explain_error(status, body))
    elif not body:
        st.info("Aucune alerte pour ce statut. Scorez un exemple suspect dans l'autre onglet.")
    else:
        alerts = pd.DataFrame(body)
        st.dataframe(
            alerts[
                ["alert_id", "status", "risk_score", "transaction_type", "amount",
                 "origin_account_id", "destination_account_id", "model_version", "created_at"]
            ],
            hide_index=True,
        )

        st.subheader("Enregistrer une décision")
        with st.form("review"):
            alert_id = st.selectbox("Alerte", alerts["alert_id"].tolist())
            analyst_id = st.text_input("Analyste", "analyste-demo")
            decision = st.selectbox("Décision", DECISIONS)
            comment = st.text_area("Commentaire (facultatif)", max_chars=2000)
            review_submitted = st.form_submit_button("Valider la décision")

        if review_submitted:
            payload = {"analyst_id": analyst_id.strip(), "decision": decision}
            if comment.strip():
                payload["comment"] = comment.strip()
            status, body, error = call_api("PATCH", f"/alerts/{alert_id}/review", json=payload)
            if error:
                st.error(error)
            elif status != 200:
                st.error(explain_error(status, body))
            else:
                # Le message est gardé en session : st.rerun() efface sinon tout ce qui vient d'être affiché.
                st.session_state.flash = (
                    f"Décision « {body['decision']} » enregistrée pour l'alerte {body['alert_id']}."
                )
                st.rerun()
