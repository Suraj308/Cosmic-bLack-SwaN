"""Small, restartable CSV manifest helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

MANIFEST_COLUMNS = [
    "data_uri",
    "obs_id",
    "source_id",
    "sector",
    "product_filename",
    "local_path",
    "status",
    "message",
]


def read_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    frame = pd.read_csv(path, dtype={"data_uri": "string", "source_id": "string"})
    for column in MANIFEST_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    return frame[MANIFEST_COLUMNS]


def write_manifest(path: Path, rows: Iterable[dict]) -> pd.DataFrame:
    """Upsert rows by MAST data URI and atomically replace the CSV."""
    existing = read_manifest(path)
    incoming = pd.DataFrame(list(rows))
    if incoming.empty:
        return existing
    for column in MANIFEST_COLUMNS:
        if column not in incoming:
            incoming[column] = pd.NA
    merged = pd.concat([existing, incoming[MANIFEST_COLUMNS]], ignore_index=True)
    merged = merged.drop_duplicates(subset=["data_uri"], keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    merged.to_csv(temporary, index=False)
    temporary.replace(path)
    return merged

