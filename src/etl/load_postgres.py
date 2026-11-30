
"""
Chargement des données PaySim dans PostgreSQL.

Fonctionnement :
1. Réception des DataFrames transformés.
2. COPY vers des tables temporaires.
3. Insertion des comptes avant les transactions.
4. Gestion des doublons avec ON CONFLICT DO NOTHING.
5. COMMIT si tout réussit, ROLLBACK sinon.

Une transaction SQL est utilisée pour chaque lot.
"""

import csv
import io

import pandas as pd
import psycopg2
from psycopg2 import sql

from src.config import pg_params


# ==================================================
# 1. CONNEXION POSTGRESQL
# ==================================================

def get_connection():
    """
    Ouvre une connexion à PostgreSQL.

    Les paramètres sont lus depuis src/config.py.
    """
    return psycopg2.connect(**pg_params())


# ==================================================
# 2. DATAFRAME -> CSV EN MÉMOIRE
# ==================================================

def dataframe_to_csv_buffer(
    df: pd.DataFrame,
) -> io.StringIO:
    """
    Convertit un DataFrame en CSV pour COPY.

    Les valeurs manquantes sont représentées
    par une chaîne vide, interprétée comme NULL
    par PostgreSQL avec NULL ''.
    """

    buffer = io.StringIO()

    df.to_csv(
        buffer,
        index=False,
        header=False,
        na_rep="",
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )

    buffer.seek(0)

    return buffer


# ==================================================
# 3. COPY VERS UNE TABLE TEMPORAIRE
# ==================================================

def copy_dataframe(
    cursor,
    df: pd.DataFrame,
    table_name: str,
) -> None:
    """
    Copie les lignes d'un DataFrame vers PostgreSQL.

    L'ordre des colonnes est obtenu directement
    depuis df.columns.

    Cela évite les permutations silencieuses
    des soldes bancaires.
    """

    if df.empty:
        return

    columns = list(df.columns)

    query = sql.SQL(
        """
        COPY {} ({})
        FROM STDIN
        WITH (
            FORMAT CSV,
            NULL ''
        )
        """
    ).format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(
            sql.Identifier(column)
            for column in columns
        ),
    )

    buffer = dataframe_to_csv_buffer(df)

    cursor.copy_expert(
        query.as_string(cursor),
        buffer,
    )


# ==================================================
# 4. CHARGEMENT DES COMPTES
# ==================================================

def load_accounts(
    cursor,
    accounts: pd.DataFrame,
) -> int:
    """
    Insère les comptes dans PostgreSQL.

    Les comptes sont d'abord copiés dans
    une table temporaire.

    Les doublons déjà présents dans la table
    comptes sont ignorés.
    """

    if accounts.empty:
        return 0

    cursor.execute(
        """
        CREATE TEMP TABLE tmp_comptes (
            account_id VARCHAR(30),
            account_type VARCHAR(10)
        ) ON COMMIT DROP
        """
    )

    copy_dataframe(
        cursor,
        accounts,
        "tmp_comptes",
    )

    cursor.execute(
        """
        INSERT INTO comptes (
            account_id,
            account_type
        )
        SELECT DISTINCT
            account_id,
            account_type
        FROM tmp_comptes
        ON CONFLICT (account_id) DO NOTHING
        """
    )

    return cursor.rowcount


# ==================================================
# 5. CHARGEMENT DES TRANSACTIONS
# ==================================================

def load_transactions(
    cursor,
    transactions: pd.DataFrame,
) -> int:
    """
    Insère les transactions PaySim.

    La table temporaire reprend les types
    de la table transactions.

    transaction_id est supprimé de la table
    temporaire : PostgreSQL le génère lors
    de l'insertion définitive.

    Les doublons sont identifiés par :
        (source_file, source_row_number)
    """

    if transactions.empty:
        return 0

    cursor.execute(
        """
        CREATE TEMP TABLE tmp_transactions
        (
            LIKE transactions
            INCLUDING DEFAULTS
            EXCLUDING CONSTRAINTS
            EXCLUDING INDEXES
        )
        ON COMMIT DROP
        """
    )

    # CORRECTION IMPORTANTE :
    # La table temporaire ne doit pas exiger
    # transaction_id, généré dans la table finale.
    cursor.execute(
        """
        ALTER TABLE tmp_transactions
        DROP COLUMN transaction_id
        """
    )

    copy_dataframe(
        cursor,
        transactions,
        "tmp_transactions",
    )

    columns = list(transactions.columns)

    column_sql = sql.SQL(", ").join(
        sql.Identifier(column)
        for column in columns
    )

    query = sql.SQL(
        """
        INSERT INTO transactions ({columns})
        SELECT {columns}
        FROM tmp_transactions
        ON CONFLICT (
            source_file,
            source_row_number
        ) DO NOTHING
        """
    ).format(
        columns=column_sql,
    )

    cursor.execute(query)

    return cursor.rowcount


# ==================================================
# 6. CHARGEMENT COMPLET D'UN LOT
# ==================================================

def load_chunk(
    accounts: pd.DataFrame,
    transactions: pd.DataFrame,
) -> dict:
    """
    Charge un lot complet dans PostgreSQL.

    Ordre obligatoire :
        1. comptes
        2. transactions

    Atomicité du lot :
        succès -> COMMIT
        erreur -> ROLLBACK

    Retourne le nombre de lignes réellement
    insérées dans les tables définitives.
    """

    connection = get_connection()

    try:
        with connection:
            with connection.cursor() as cursor:

                inserted_accounts = load_accounts(
                    cursor,
                    accounts,
                )

                inserted_transactions = load_transactions(
                    cursor,
                    transactions,
                )

        return {
            "accounts_inserted": inserted_accounts,
            "transactions_inserted": inserted_transactions,
        }

    finally:
        connection.close()


# ==================================================
# 7. TEST MANUEL SUR 1 000 TRANSACTIONS
# ==================================================

if __name__ == "__main__":

    from src.etl.extract import extract_sample
    from src.etl.validate import validate_chunk
    from src.etl.transform import transform_chunk

    print(
        "Extraction des 1 000 premières transactions..."
    )

    df = extract_sample(nrows=1000)

    print("Validation du lot...")

    df = validate_chunk(df)

    print("Transformation du lot...")

    accounts, transactions = transform_chunk(df)

    print("Chargement PostgreSQL...")

    result = load_chunk(
        accounts,
        transactions,
    )

    print("Résultat :", result)
