""" import os

from dotenv import load_dotenv

load_dotenv()


def pg_params() -> dict:
    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5433")),
        "user": os.getenv("POSTGRES_USER", "fraud_user"),
        "password": os.getenv("POSTGRES_PASSWORD"),
        "dbname": os.getenv("POSTGRES_DB", "fraud_db"),
    } """
    



import os

from dotenv import load_dotenv

load_dotenv()


def pg_params() -> dict:
    """
    Retourne les paramètres de connexion PostgreSQL.

    Les variables sont lues depuis le fichier .env.
    """

    password = os.getenv("POSTGRES_PASSWORD")

    if not password:
        raise ValueError(
            "POSTGRES_PASSWORD est absent du fichier .env"
        )

    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5433")),
        "user": os.getenv("POSTGRES_USER", "fraud_user"),
        "password": password,
        "dbname": os.getenv("POSTGRES_DB", "fraud_db"),
    }
