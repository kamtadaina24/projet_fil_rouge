
import pandas as pd

colonnes = [
    "type",
    "amount",
    "isFraud",
    "isFlaggedFraud"
]

df = pd.read_csv(
    "data/raw/paysim.csv",
    usecols=colonnes
)

print("\n--- MONTANTS NULS PAR TYPE ---")
print(
    df.loc[df["amount"] == 0, "type"]
    .value_counts()
)

print("\n--- FRAUDES PARMI LES MONTANTS NULS ---")
print(
    df.loc[df["amount"] == 0, "isFraud"]
    .value_counts()
)

print("\n--- TRANSACTIONS SIGNALEES ---")
print(df["isFlaggedFraud"].sum())

print("\n--- TABLEAU FRAUDE / SIGNAL ---")
print(
    pd.crosstab(
        df["isFraud"],
        df["isFlaggedFraud"]
    )
)
print(
    pd.crosstab(
        df["amount"] == 0,
        df["isFlaggedFraud"]
    )
)