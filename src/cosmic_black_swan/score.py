"""Initial Isolation Forest ranking. Scores are triage ranks, not calibrated probabilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


NON_FEATURE_COLUMNS = {
    "source_id",
    "observation_id",
    "path",
    "flux_column",
    "ra_deg",
    "dec_deg",
}

QUALITY_FEATURE_COLUMNS = {
    "duration_days",
    "median_cadence_days",
    "quality_rejected_fraction",
    "valid_fraction",
    "longest_segment_fraction",
}


def score_isolation_forest(data_root: Path, contamination: float = 0.02, seed: int = 42) -> dict:
    data_root = data_root.expanduser().resolve()
    feature_path = data_root / "features.csv"
    if not feature_path.exists():
        raise FileNotFoundError(f"Missing {feature_path}. Run `cbs featurize` first.")
    frame = pd.read_csv(feature_path)
    feature_columns = [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column not in NON_FEATURE_COLUMNS
        and column not in QUALITY_FEATURE_COLUMNS
        and column not in {"sector", "camera", "ccd", "quality_fallback", "segment_count", "n_cadences_raw", "n_cadences_valid"}
    ]
    if len(frame) < 20 or not feature_columns:
        raise ValueError("Need at least 20 observations and numeric features for an initial ranking")
    x = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(quantile_range=(10.0, 90.0)),
        IsolationForest(
            n_estimators=300,
            max_samples="auto",
            contamination=contamination,
            random_state=seed,
            n_jobs=-1,
        ),
    )
    model.fit(x)
    detector = model[-1]
    transformed = model[:-1].transform(x)
    anomaly_score = -detector.decision_function(transformed)
    percentile = pd.Series(anomaly_score).rank(pct=True, method="average").to_numpy()
    audit_columns = [
        "camera",
        "ccd",
        *sorted(QUALITY_FEATURE_COLUMNS),
        "relative_rms",
    ]
    output_columns = ["source_id", "observation_id", "sector", "path"]
    output_columns.extend(column for column in audit_columns if column in frame and column not in output_columns)
    scored = frame[output_columns].copy()
    scored["isolation_forest_anomaly_score"] = anomaly_score
    scored["isolation_forest_percentile"] = percentile
    scored["candidate_score_v1"] = percentile
    scored = scored.sort_values("candidate_score_v1", ascending=False)

    output_dir = data_root / "scores"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "isolation_forest.csv"
    scored.to_csv(output_path, index=False)
    model_path = output_dir / "isolation_forest.joblib"
    joblib.dump(model, model_path)
    source_ids = frame["source_id"].astype("string")
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "sklearn.ensemble.IsolationForest",
        "model_version": "isolation-forest-event-shape-v2",
        "seed": seed,
        "contamination_parameter": contamination,
        "input_rows": int(len(frame)),
        "unique_sources": int(frame["source_id"].nunique()),
        "unique_tic_sources": int(source_ids[source_ids.str.fullmatch(r"\d{8,16}", na=False)].nunique()),
        "sector_observations": int(frame["observation_id"].nunique()),
        "numeric_feature_columns": feature_columns,
        "excluded_quality_columns": sorted(QUALITY_FEATURE_COLUMNS),
        "interpretation_note": "Instrument and data-quality fields are reported for review but excluded from the astrophysical anomaly score.",
        "score_interpretation": "within-run ranking only; not a probability, calibrated p-value, or measured FDR",
        "output": str(output_path),
        "model_file": str(model_path),
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run
