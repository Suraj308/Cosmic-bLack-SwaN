"""Bulk cross-match TESS targets to Gaia DR3 variability classes and TESS-EBs."""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

GAIA_CLASS_TABLE = "vizier:I/358/vclassre"
TESS_EB_CATALOG_URL = "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"

GAIA_CLASS_MAP = {
    "ECL": "eclipsing_binary",
    "DSCT": "delta_scuti",
    "GDOR": "gamma_doradus",
    "CEP": "cepheid",
    "T2CEP": "type_ii_cepheid",
    "RR": "rr_lyrae",
    "RRL": "rr_lyrae",
    "LPV": "long_period_variable",
    "MIRA": "long_period_variable",
    "ROT": "rotation_modulated",
    "SOLARLIKE": "solar_like_oscillator",
    "S": "short_timescale_variable",
    "YSO": "young_stellar_object",
    "AGN": "active_galactic_nucleus",
    "CV": "cataclysmic_variable",
    "MICROLENSING": "microlensing_event",
}


def _normal_column(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _column(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lookup = {_normal_column(name): name for name in frame.columns}
    for name in names:
        if _normal_column(name) in lookup:
            return lookup[_normal_column(name)]
    return None


def _tic_string(value) -> str:
    if pd.isna(value):
        return ""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError, OverflowError):
        return str(value).strip()


def _download_tess_eb_catalog(path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(TESS_EB_CATALOG_URL, headers={"User-Agent": "CosmicBlackSwan/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as destination:
            while chunk := response.read(1024 * 1024):
                destination.write(chunk)
    frame = pd.read_csv(path, comment="#", low_memory=False)
    tic_column = _column(frame, ("tess_id", "tic", "tic_id"))
    if tic_column is None:
        raise ValueError(f"Could not find TIC ID column in the TESS-EB catalog. Found: {list(frame.columns)}")
    frame["source_id"] = frame[tic_column].map(_tic_string)
    return frame


def build_catalog_labels(data_root: Path, match_radius_arcsec: float = 2.0, minimum_gaia_score: float = 0.8) -> dict:
    """Cross-match source coordinates once in bulk and emit graded, traceable labels."""
    from astropy import units as u
    from astropy.table import Table
    from astroquery.xmatch import XMatch

    data_root = data_root.expanduser().resolve()
    features = pd.read_csv(data_root / "features.csv", dtype={"source_id": "string"})
    is_tic = features["source_id"].astype("string").str.fullmatch(r"\d{8,16}", na=False)
    features = features[is_tic]
    coordinates = features[["source_id", "ra_deg", "dec_deg"]].dropna().drop_duplicates("source_id").copy()
    coordinates = coordinates[np.isfinite(coordinates["ra_deg"]) & np.isfinite(coordinates["dec_deg"])]
    if coordinates.empty:
        raise ValueError("No finite TIC source coordinates are available for cross-matching")
    if not 0.1 <= match_radius_arcsec <= 10.0:
        raise ValueError("match_radius_arcsec must be between 0.1 and 10 arcsec")

    input_table = Table.from_pandas(coordinates.rename(columns={"ra_deg": "ra", "dec_deg": "dec"}))
    gaia_table = XMatch.query(
        cat1=input_table,
        cat2=GAIA_CLASS_TABLE,
        max_distance=match_radius_arcsec * u.arcsec,
        colRA1="ra",
        colDec1="dec",
    )
    gaia = gaia_table.to_pandas() if gaia_table is not None else pd.DataFrame()
    tess_eb_path = data_root / "catalogs" / "tess_ebs_v1.0.csv"
    tess_eb = _download_tess_eb_catalog(tess_eb_path)
    eb_sources = set(tess_eb["source_id"].dropna().astype(str))

    gaia_source_col = _column(gaia, ("source_id",)) if not gaia.empty else None
    gaia_class_col = _column(gaia, ("best_class_name", "bestclass", "class_name", "class")) if not gaia.empty else None
    gaia_score_col = _column(gaia, ("best_class_score", "bestclassscore", "class_score", "score")) if not gaia.empty else None
    dist_col = _column(gaia, ("angDist", "distance", "_r")) if not gaia.empty else None
    input_id_col = _column(gaia, ("source_id_1", "source_id", "source_id_1")) if not gaia.empty else None
    if not gaia.empty and (gaia_class_col is None or input_id_col is None):
        raise ValueError(f"Could not identify Gaia class / TIC columns in XMatch result: {list(gaia.columns)}")

    if not gaia.empty:
        gaia["_tic"] = gaia[input_id_col].map(_tic_string)
        gaia["_score"] = pd.to_numeric(gaia[gaia_score_col], errors="coerce") if gaia_score_col else np.nan
        gaia["_distance"] = pd.to_numeric(gaia[dist_col], errors="coerce") if dist_col else np.inf
        gaia = gaia.sort_values(["_tic", "_score", "_distance"], ascending=[True, False, True])

    output = []
    for source_id in coordinates["source_id"].astype(str):
        source_rows = gaia[gaia["_tic"] == source_id] if not gaia.empty else pd.DataFrame()
        best = source_rows.iloc[0] if len(source_rows) else None
        gaia_class = str(best[gaia_class_col]).strip() if best is not None and pd.notna(best[gaia_class_col]) else ""
        try:
            score = float(best["_score"]) if best is not None and pd.notna(best["_score"]) else None
        except (TypeError, ValueError):
            score = None
        eb_match = source_id in eb_sources
        sources, evidence = [], "none_found"
        if gaia_class and score is not None and score >= minimum_gaia_score:
            sources.append("Gaia DR3 vari_classifier_result via CDS XMatch (I/358/vclassre)")
            evidence = "single_catalog"
        if eb_match:
            sources.append("MAST TESS-EBs v1.0 catalog (TIC match)")
            evidence = "well_supported" if gaia_class and score is not None and score >= minimum_gaia_score else "single_catalog"

        class_label = ""
        if eb_match:
            class_label = "eclipsing_binary"
            if gaia_class and score is not None and score >= minimum_gaia_score:
                evidence = "well_supported" if gaia_class.upper() in {"ECL", "EB"} else "conflicting"
        elif gaia_class and score is not None and score >= minimum_gaia_score:
            class_label = GAIA_CLASS_MAP.get(gaia_class.upper(), re.sub(r"[^a-z0-9]+", "_", gaia_class.lower()).strip("_"))
        if evidence == "conflicting":
            class_label = ""
        output.append(
            {
                "source_id": source_id,
                "class_label": class_label,
                "evidence_level": evidence,
                "label_sources": "; ".join(sources),
                "gaia_class_name": gaia_class,
                "gaia_class_score": score,
                "gaia_match_distance_arcsec": float(best["_distance"]) if best is not None and pd.notna(best["_distance"]) else None,
                "tess_eb_catalog_match": bool(eb_match),
            }
        )
    labels = pd.DataFrame(output)
    labels_path = data_root / "labels.csv"
    labels.to_csv(labels_path, index=False)
    if not gaia.empty:
        gaia.to_csv(data_root / "catalogs" / "gaia_variability_xmatch.csv", index=False)
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_unique_tic_sources_with_coordinates": int(len(coordinates)),
        "gaia_crossmatch_records": int(len(gaia)),
        "tess_eb_catalog_unique_tics": int(len(eb_sources)),
        "minimum_gaia_classifier_score": minimum_gaia_score,
        "coordinate_match_radius_arcsec": match_radius_arcsec,
        "gaia_table": GAIA_CLASS_TABLE,
        "gaia_table_url": "https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=I/358/vclassre",
        "tess_eb_catalog_url": TESS_EB_CATALOG_URL,
        "label_evidence_counts": {str(key): int(value) for key, value in labels["evidence_level"].value_counts().items()},
        "class_counts": {str(key): int(value) for key, value in labels[labels["class_label"].ne("")]["class_label"].value_counts().items()},
        "note": "Unmatched sources remain unlabeled; Gaia single-catalog labels are not independent confirmation. TESS-EBs matching is TIC-ID based.",
        "labels_output": str(labels_path),
    }
    (data_root / "catalogs" / "catalog_labels_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run
