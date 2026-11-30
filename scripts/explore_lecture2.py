import pandas as pd
colonnes = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFlaggedFraud",
]

df = pd.read_csv(
    "data/raw/paysim.csv",
    usecols=colonnes
)

print("\n--- DIMENSIONS ---")
print(df.shape)

print("\n--- TYPES ---")
print(df.dtypes)

print("\n--- VALEURS MANQUANTES ---")
print(df.isna().sum())

print("\n--- MONTANTS NEGATIFS ---")
print((df["amount"] < 0).sum())

print("\n--- MONTANTS NULS ---")
print((df["amount"] == 0).sum())

print("\n--- STATISTIQUES ---")
print(df.describe())
