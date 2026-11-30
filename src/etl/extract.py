
from pathlib import Path
import hashlib

import pandas as pd


CSV_PATH = Path("data/raw/paysim.csv")


def sha256_file(
    file_path: str | Path,
    block_size: int = 1024 * 1024,
) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}"
        )

    if block_size <= 0:
        raise ValueError("block_size doit être supérieur à zéro.")

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(
            lambda: file.read(block_size),
            b"",
        ):
            sha256.update(block)

    return sha256.hexdigest()


def extract_sample(
    path: str | Path = CSV_PATH,
    nrows: int = 1000,
) -> pd.DataFrame:
    """Lit un échantillon avec ses métadonnées de provenance."""
    path = Path(path)

    file_hash = sha256_file(path)
    df = pd.read_csv(path, nrows=nrows)

    df["source_file"] = file_hash
    df["source_row_number"] = range(1, len(df) + 1)

    return df


def read_chunks(
    path: str | Path = CSV_PATH,
    chunk_size: int = 500_000,
):
    """Lit le CSV par lots avec une numérotation continue."""
    path = Path(path)

    if chunk_size <= 0:
        raise ValueError("chunk_size doit être supérieur à zéro.")

    # Une seule empreinte pour tous les lots.
    file_hash = sha256_file(path)

    rows_read = 0

    for chunk in pd.read_csv(path, chunksize=chunk_size):
        size = len(chunk)

        chunk["source_file"] = file_hash
        chunk["source_row_number"] = range(
            rows_read + 1,
            rows_read + size + 1,
        )

        rows_read += size

        yield chunk


if __name__ == "__main__":
    print("=== Test de lecture par lots ===")

    for index, chunk in enumerate(
        read_chunks(chunk_size=500_000)
    ):
        print(
            f"Lot {index + 1} : "
            f"{len(chunk):,} transactions | "
            f"lignes {chunk['source_row_number'].iloc[0]:,} "
            f"à {chunk['source_row_number'].iloc[-1]:,}"
        )

        # Test limité aux deux premiers lots.
        if index == 1:
            break
