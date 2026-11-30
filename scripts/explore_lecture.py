import pandas as pd

df = pd.read_csv("data/raw/paysim.csv", usecols=["step", "type", "nameOrig", "nameDest", "isFraud"])
#print(df.to_string(index=False))
print(df.head())
print(df.shape)
print(df.dtypes)
print(len(df))
print(df["isFraud" ].mean())
print(df.groupby("type")["isFraud"].mean())
print(df.isna().sum())
#nombre de compte distinct dans nameOrig
print(df["nameOrig"].nunique())
#repartition entre comptes clients C et comptes marchands M
print(df["nameOrig"].str[0].value_counts())
print(df["isFraud"].sum())
print(df["nameDest"].nunique())
print(df["nameDest"].str[0].value_counts())