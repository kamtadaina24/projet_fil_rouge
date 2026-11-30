"""
Explication locale d'un score par REMPLACEMENT de groupes de variables.

Pour une transaction, on remplace tour à tour chaque GROUPE de variables par
les valeurs de transactions de RÉFÉRENCE (un échantillon de transactions
légitimes de l'entraînement) et on mesure de combien le score baisse en moyenne :

    contribution_g = score(transaction)
                     - moyenne des scores quand le groupe g prend les valeurs d'une référence

Positive : le groupe POUSSE le risque vers le haut.

Pourquoi des groupes et pas des variables isolées ? amount_log, amount_ratio,
empties_account et oldbalance_orig_log décrivent la même chose (le montant par
rapport au solde). En remplacer UNE seule ne change pas le score, les autres
compensent : l'explication serait vide. Les groupes correspondent en plus à
des notions que l'analyste comprend.

Pourquoi un échantillon de référence et pas une valeur « médiane » ? Pour une
variable binaire (empties_account), la médiane peut valoir 1 : « neutraliser »
reviendrait alors à ne rien changer.

Méthode valable pour n'importe quel modèle. Limite assumée : explication
approximative, non additive (les contributions ne se somment pas au score).
"""

import numpy as np
import pandas as pd

# Groupes de variables présentés à l'analyste (chaque variable dans un seul groupe)
FEATURE_GROUPS = {
    "montant_et_solde_emetteur": [
        "amount_log", "oldbalance_orig_log", "amount_ratio", "empties_account",
    ],
    "type_de_transaction": [
        "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER",
    ],
    "solde_destinataire": ["oldbalance_dest_log"],
}


def top_contributions(
    pipeline,
    X: pd.DataFrame,
    reference: pd.DataFrame,
    k: int = 3,
    groups: dict | None = None,
) -> list[dict]:
    """
    Retourne au plus k groupes qui font le plus varier le score (valeur absolue
    décroissante), pour la PREMIÈRE ligne de X. Les groupes sans effet ne sont
    pas listés.

    reference : transactions légitimes typiques (mêmes colonnes que X).
    groups    : {nom: [colonnes]} ; par défaut, chaque colonne est son propre groupe.

    Format compatible avec le champ explanation du journal MongoDB :
        [{"feature": "montant_et_solde_emetteur", "contribution": 0.42}, ...]
    """

    if len(X) != 1:
        raise ValueError("top_contributions explique une seule transaction à la fois")

    if type(k) is not int or k <= 0:
        raise ValueError("k doit être un entier positif")

    if not isinstance(reference, pd.DataFrame) or reference.empty:
        raise ValueError("reference doit être un DataFrame non vide")

    if sorted(reference.columns) != sorted(X.columns):
        raise ValueError("reference doit avoir exactement les colonnes de X")

    if groups is None:
        groups = {column: [column] for column in X.columns}

    grouped = [column for columns in groups.values() for column in columns]

    if sorted(grouped) != sorted(X.columns):
        raise ValueError("Chaque colonne doit appartenir à exactement un groupe")

    original = X.iloc[0].astype("float64")
    reference = reference[list(X.columns)].astype("float64").reset_index(drop=True)

    # 1 ligne d'origine + (groupes x références) lignes : UN seul appel au modèle
    rows = [original]

    for columns in groups.values():
        for _, ref in reference.iterrows():
            replaced = original.copy()
            replaced[columns] = ref[columns]
            rows.append(replaced)

    batch = pd.DataFrame(rows, columns=X.columns).reset_index(drop=True)
    scores = pipeline.predict_proba(batch)[:, 1]

    n_ref = len(reference)
    replaced_scores = scores[1:].reshape(len(groups), n_ref).mean(axis=1)
    contributions = scores[0] - replaced_scores

    names = list(groups)
    order = np.argsort(-np.abs(contributions))[:k]

    explanation = [
        {"feature": names[i], "contribution": round(float(contributions[i]), 4)}
        for i in order
    ]

    # Un groupe sans effet sur le score n'explique rien : on ne l'affiche pas
    return [item for item in explanation if item["contribution"] != 0.0]
