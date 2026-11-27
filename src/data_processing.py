"""Descarga, validacion y preparacion del dataset de marketing bancario."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "bank-full.csv"
ARCHIVE_FILE = RAW_DIR / "bank-marketing.zip"
PROCESSED_FILE = ROOT / "data" / "processed" / "bank_marketing_processed.csv"
DATASET_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
TARGET = "y"
MINIMUM_ROWS = 1_000
MINIMUM_COLUMNS = 10


def acquire_data() -> tuple[Path, pd.DataFrame]:
    """Descarga el archivo original de UCI si no existe y valida su estructura."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_FILE.exists():
        request = Request(DATASET_URL, headers={"User-Agent": "ProyectoML/1.0"})
        try:
            with urlopen(request, timeout=60) as response:
                ARCHIVE_FILE.write_bytes(response.read())
        except Exception as error:
            ARCHIVE_FILE.unlink(missing_ok=True)
            raise RuntimeError(
                f"No se pudo descargar el dataset desde {DATASET_URL}"
            ) from error

        try:
            with ZipFile(ARCHIVE_FILE) as archive:
                member = next(
                    (name for name in archive.namelist() if name.endswith("bank-full.csv")),
                    None,
                )
                if member is not None:
                    RAW_FILE.write_bytes(archive.read(member))
                else:
                    nested_zip = next(
                        (name for name in archive.namelist() if name.endswith("bank.zip")),
                        None,
                    )
                    if nested_zip is None:
                        raise ValueError("El archivo ZIP no contiene bank-full.csv ni bank.zip.")
                    with ZipFile(BytesIO(archive.read(nested_zip))) as bank_archive:
                        member = next(
                            (
                                name
                                for name in bank_archive.namelist()
                                if name.endswith("bank-full.csv")
                            ),
                            None,
                        )
                        if member is None:
                            raise ValueError("El archivo bank.zip no contiene bank-full.csv.")
                        RAW_FILE.write_bytes(bank_archive.read(member))
        except Exception:
            RAW_FILE.unlink(missing_ok=True)
            raise

    data = pd.read_csv(RAW_FILE, sep=";")
    if len(data) < MINIMUM_ROWS or data.shape[1] < MINIMUM_COLUMNS:
        raise ValueError(
            "El dataset no cumple el minimo exigido de "
            f"{MINIMUM_ROWS} filas y {MINIMUM_COLUMNS} columnas: "
            f"{data.shape[0]} filas x {data.shape[1]} columnas."
        )
    if TARGET not in data.columns:
        raise ValueError(f"No se encuentra la columna objetivo {TARGET!r}.")

    return RAW_FILE, data


def process_data() -> tuple[Path, pd.DataFrame]:
    """Limpia el dataset y guarda una tabla lista para dividir y modelar."""
    _, data = acquire_data()
    initial_rows = len(data)
    data = data.drop_duplicates().copy()

    # La duracion solo se conoce al terminar la llamada y filtraria la respuesta.
    data = data.drop(columns=["duration"], errors="ignore")

    # En el dataset, -1 significa que el cliente no fue contactado antes.
    if "pdays" in data.columns:
        data["previously_contacted"] = (data["pdays"] != -1).astype("int8")
        data["pdays"] = data["pdays"].replace(-1, float("nan"))

    data[TARGET] = data[TARGET].map({"no": 0, "yes": 1})
    if data[TARGET].isna().any():
        raise ValueError("La variable objetivo contiene valores distintos de 'yes'/'no'.")

    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_FILE, index=False)
    print(
        f"Datos procesados: {initial_rows:,} filas originales, "
        f"{len(data):,} filas sin duplicados y {data.shape[1]} columnas."
    )
    print(f"Archivo procesado: {PROCESSED_FILE}")
    return PROCESSED_FILE, data


if __name__ == "__main__":
    raw_path, raw_data = acquire_data()
    print(f"Dataset original: {raw_path}")
    print(f"Dimensiones originales: {raw_data.shape[0]:,} filas x {raw_data.shape[1]} columnas")
    process_data()
