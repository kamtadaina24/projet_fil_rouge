
"""
Orchestrateur ETL PaySim vers PostgreSQL.

Pipeline :
    Extraction -> Validation -> Transformation -> Chargement

Fonctionnalités :
- Traitement du CSV par lots.
- Chargement PostgreSQL idempotent.
- Reprise après interruption.
- Vérification finale des données.
- Création des index.
- Actualisation des statistiques PostgreSQL.

Exemples :
    python -m src.etl.run_etl --max-chunks 1
    python -m src.etl.run_etl --chunk-size 20000 --max-chunks 3
    python -m src.etl.run_etl --chunk-size 50000
"""

import argparse
import time
from pathlib import Path

from src.etl.extract import read_chunks, sha256_file
from src.etl.validate import validate_chunk
from src.etl.transform import transform_chunk
from src.etl.load_postgres import load_chunk, get_connection


# ==================================================
# 1. CONFIGURATION
# ==================================================

DEFAULT_CSV_PATH = Path("data/raw/paysim.csv")
DEFAULT_CHUNK_SIZE = 50_000


# ==================================================
# 2. VÉRIFICATION DES DONNÉES CHARGÉES
# ==================================================

def verify_loaded_data(
    file_hash: str,
    expected_rows: int,
    complete_file: bool,
) -> dict:
    """
    Vérifie les transactions chargées pour un fichier.

    Les transactions sont identifiées par leur
    empreinte SHA-256 (source_file).

    Pour un chargement complet :
    - COUNT(*) doit correspondre aux lignes lues.
    - MAX(source_row_number) doit correspondre
      au nombre de lignes lues.
    - Une seule empreinte doit être présente.

    Pour un chargement partiel :
    - Le contrôle est uniquement informatif.
    """

    connection = get_connection()

    try:
        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT
                    COUNT(*),
                    MAX(source_row_number),
                    COUNT(DISTINCT source_file)
                FROM transactions
                WHERE source_type = 'batch'
                  AND source_file = %s
                """,
                (file_hash,),
            )

            count, max_row, hash_count = cursor.fetchone()

        result = {
            "rows_in_database": count,
            "max_source_row_number": max_row,
            "distinct_hashes": hash_count,
        }

        if complete_file:

            if (
                count != expected_rows
                or max_row != expected_rows
                or hash_count != 1
            ):
                raise RuntimeError(
                    "Contrôle final échoué : "
                    f"attendu={expected_rows}, "
                    f"count={count}, "
                    f"max_row={max_row}, "
                    f"hashes={hash_count}"
                )

        return result

    finally:
        connection.close()


# ==================================================
# 3. CRÉATION DES INDEX
# ==================================================

def create_indexes() -> None:
    """
    Crée les index PostgreSQL après le chargement.

    Le fichier sql/02_indexes.sql doit utiliser
    CREATE INDEX IF NOT EXISTS pour permettre
    une relance sans erreur.

    Les index sont créés uniquement après un
    chargement complet.
    """

    sql_path = Path("sql/02_indexes.sql")

    if not sql_path.is_file():
        raise FileNotFoundError(
            f"Fichier SQL introuvable : {sql_path}"
        )

    sql_text = sql_path.read_text(
        encoding="utf-8"
    )

    connection = get_connection()

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(sql_text)

    finally:
        connection.close()


# ==================================================
# 4. ACTUALISATION DES STATISTIQUES
# ==================================================

def analyze_tables() -> None:
    """
    Actualise les statistiques PostgreSQL.

    PostgreSQL utilise ces statistiques pour
    optimiser les requêtes SQL.
    """

    connection = get_connection()

    try:
        with connection:
            with connection.cursor() as cursor:

                cursor.execute(
                    "ANALYZE comptes"
                )

                cursor.execute(
                    "ANALYZE transactions"
                )

    finally:
        connection.close()


# ==================================================
# 5. ORCHESTRATION DU PIPELINE ETL
# ==================================================

def run_etl(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_chunks: int | None = None,
) -> dict:
    """
    Exécute le pipeline ETL PaySim.

    Chaque lot est chargé dans une transaction
    SQL indépendante.

    En cas d'échec :
    - le lot en cours est annulé ;
    - les lots précédents restent en base ;
    - une relance ne crée pas de doublons.
    """

    csv_path = Path(csv_path)

    # Vérification du fichier source
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Fichier PaySim introuvable : {csv_path}"
        )

    # Vérification des paramètres
    if chunk_size <= 0:
        raise ValueError(
            "chunk_size doit être supérieur à zéro"
        )

    if max_chunks is not None and max_chunks <= 0:
        raise ValueError(
            "max_chunks doit être supérieur à zéro"
        )

    started_at = time.perf_counter()

    # Empreinte du fichier source
    file_hash = sha256_file(csv_path)

    # Compteurs
    total_read = 0
    total_accounts_inserted = 0
    total_transactions_inserted = 0
    chunks_processed = 0

    print("=" * 60)
    print("DÉMARRAGE ETL PAYSIM")
    print(f"Fichier : {csv_path}")
    print(f"SHA-256 : {file_hash}")
    print(f"Taille des lots : {chunk_size:,}")
    print(
        f"Limite de lots : "
        f"{max_chunks if max_chunks is not None else 'aucune'}"
    )
    print("=" * 60)

    # ==============================================
    # BOUCLE DE TRAITEMENT
    # ==============================================

    for chunk_number, df in enumerate(
        read_chunks(
            csv_path,
            chunk_size=chunk_size,
        ),
        start=1,
    ):

        chunk_started = time.perf_counter()

        # 1. VALIDATION
        validate_chunk(df)

        # 2. TRANSFORMATION
        accounts, transactions = transform_chunk(df)

        # 3. CHARGEMENT POSTGRESQL
        result = load_chunk(
            accounts,
            transactions,
        )

        # 4. MISE À JOUR DES COMPTEURS
        total_read += len(df)

        total_accounts_inserted += result[
            "accounts_inserted"
        ]

        total_transactions_inserted += result[
            "transactions_inserted"
        ]

        chunks_processed += 1

        # 5. AFFICHAGE DE LA PROGRESSION
        elapsed = time.perf_counter() - chunk_started

        print(
            f"Lot {chunk_number} | "
            f"Lignes lues : {len(df):,} | "
            f"Comptes insérés : "
            f"{result['accounts_inserted']:,} | "
            f"Transactions insérées : "
            f"{result['transactions_inserted']:,} | "
            f"Durée : {elapsed:.2f}s",
            flush=True,
        )

        # 6. LIMITE DU NOMBRE DE LOTS
        # Placée après le traitement pour éviter
        # de lire un lot supplémentaire.
        if (
            max_chunks is not None
            and chunk_number >= max_chunks
        ):
            break

    # ==============================================
    # CONTRÔLE FINAL
    # ==============================================

    complete_file = max_chunks is None

    print("\nVérification des données...")

    verification = verify_loaded_data(
        file_hash=file_hash,
        expected_rows=total_read,
        complete_file=complete_file,
    )

    print("Contrôle :", verification)

    # ==============================================
    # INDEX ET STATISTIQUES
    # ==============================================

    if complete_file:

        print(
            "\nCréation ou vérification "
            "des index PostgreSQL..."
        )

        create_indexes()

        print(
            "\nActualisation des "
            "statistiques PostgreSQL..."
        )

        analyze_tables()

    else:
        print(
            "\nChargement partiel : "
            "création des index et ANALYZE "
            "reportés au chargement complet."
        )

    # ==============================================
    # BILAN
    # ==============================================

    total_elapsed = (
        time.perf_counter() - started_at
    )

    summary = {
        "chunks_processed": chunks_processed,
        "rows_read": total_read,
        "accounts_inserted": total_accounts_inserted,
        "transactions_inserted": total_transactions_inserted,
        "elapsed_seconds": round(
            total_elapsed,
            2,
        ),
        "verification": verification,
    }

    print("=" * 60)
    print("ETL TERMINÉ")
    print(
        f"Lots traités : {chunks_processed}"
    )
    print(
        f"Lignes lues : {total_read:,}"
    )
    print(
        "Comptes nouvellement insérés : "
        f"{total_accounts_inserted:,}"
    )
    print(
        "Transactions nouvellement insérées : "
        f"{total_transactions_inserted:,}"
    )
    print(
        f"Durée totale : {total_elapsed:.2f}s"
    )
    print("=" * 60)

    return summary


# ==================================================
# 6. INTERFACE LIGNE DE COMMANDE
# ==================================================

def main() -> None:
    """
    Permet d'exécuter l'ETL depuis PowerShell.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Pipeline ETL PaySim vers PostgreSQL"
        )
    )

    parser.add_argument(
        "--csv",
        default=str(DEFAULT_CSV_PATH),
        help="Chemin du fichier CSV PaySim",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Nombre de lignes par lot",
    )

    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help=(
            "Nombre maximal de lots à traiter "
            "(optionnel)"
        ),
    )

    args = parser.parse_args()

    run_etl(
        csv_path=args.csv,
        chunk_size=args.chunk_size,
        max_chunks=args.max_chunks,
    )


# ==================================================
# 7. POINT D'ENTRÉE
# ==================================================

if __name__ == "__main__":
    main()
