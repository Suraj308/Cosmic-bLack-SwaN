"""Small split-conformal utilities with explicit source-level grouping."""

from __future__ import annotations

import numpy as np
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from cosmic_black_swan.score import NON_FEATURE_COLUMNS, QUALITY_FEATURE_COLUMNS


def conformal_upper_tail_pvalues(calibration_scores, test_scores) -> np.ndarray:
    """Compute finite-sample upper-tail p-values from an independent calibration sample.

    The caller must provide one calibration score per independent unit (ideally one per TIC,
    after a frozen source-level split). These p-values are not automatically independent across
    tests and do not by themselves guarantee FDR control for TESS data.
    """
    calibration = np.asarray(calibration_scores, dtype=float)
    test = np.asarray(test_scores, dtype=float)
    calibration = calibration[np.isfinite(calibration)]
    if calibration.size == 0:
        raise ValueError("Calibration scores are empty")
    if not np.isfinite(test).all():
        raise ValueError("Test scores must all be finite")
    sorted_calibration = np.sort(calibration)
    # right-side insertion counts values <= score; subtract from n for the upper tail.
    n_greater_or_equal = calibration.size - np.searchsorted(sorted_calibration, test, side="left")
    return (n_greater_or_equal + 1.0) / (calibration.size + 1.0)


def benjamini_hochberg(pvalues, q: float = 0.05) -> np.ndarray:
    """BH rejection flags. Validity depends on p-value assumptions, not this implementation."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must be a finite one-dimensional array in [0, 1]")
    if not 0 < q < 1:
        raise ValueError("q must be between zero and one")
    order = np.argsort(p)
    thresholds = q * np.arange(1, len(p) + 1) / max(1, len(p))
    passed = np.flatnonzero(p[order] <= thresholds)
    rejected = np.zeros(len(p), dtype=bool)
    if passed.size:
        rejected[order[: passed[-1] + 1]] = True
    return rejected


def run_conformal_screen(data_root: Path, seed: int = 42) -> dict:
    """Rank held-out sources by tail position in a random sample of the same field.

    The reference field can contain anomalies. These scores support relative triage only;
    they are not calibrated against a vetted nominal population and do not control FDR.
    """
    data_root = data_root.expanduser().resolve()
    frame = pd.read_csv(data_root / "features.csv", dtype={"source_id": "string"})
    feature_columns = [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column not in NON_FEATURE_COLUMNS
        and column not in QUALITY_FEATURE_COLUMNS
        and column not in {"sector", "camera", "ccd", "quality_fallback", "segment_count", "n_cadences_raw", "n_cadences_valid"}
    ]
    # Exactly one observation per source makes the calibration/test unit explicit.
    frame = frame.sort_values(["source_id", "sector", "observation_id"]).drop_duplicates("source_id", keep="first").copy()
    source_ids = frame["source_id"].dropna().astype(str).unique()
    if len(source_ids) < 100:
        raise ValueError("Need at least 100 unique sources for a basic train/calibration/test split")
    rng = np.random.default_rng(seed)
    source_ids = rng.permutation(source_ids)
    n_train = int(0.6 * len(source_ids))
    n_calibration = int(0.2 * len(source_ids))
    train_sources = set(source_ids[:n_train])
    calibration_sources = set(source_ids[n_train : n_train + n_calibration])
    test_sources = set(source_ids[n_train + n_calibration :])
    train = frame[frame["source_id"].astype(str).isin(train_sources)]
    calibration = frame[frame["source_id"].astype(str).isin(calibration_sources)]
    test = frame[frame["source_id"].astype(str).isin(test_sources)]

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(quantile_range=(10.0, 90.0)),
        IsolationForest(n_estimators=400, contamination="auto", random_state=seed, n_jobs=-1),
    )
    model.fit(train[feature_columns])
    detector = model[-1]

    def anomaly_scores(partition):
        transformed = model[:-1].transform(partition[feature_columns])
        return -detector.decision_function(transformed)

    calibration_scores = anomaly_scores(calibration)
    test_scores = anomaly_scores(test)
    pvalues = conformal_upper_tail_pvalues(calibration_scores, test_scores)
    audit_columns = ["relative_rms", *sorted(QUALITY_FEATURE_COLUMNS)]
    output_columns = ["source_id", "observation_id", "sector", "camera", "ccd", "path"]
    output_columns.extend(column for column in audit_columns if column in test and column not in output_columns)
    output = test[output_columns].copy()
    output["iforest_anomaly_score"] = test_scores
    output["field_tail_pvalue"] = pvalues
    output["field_tail_rank"] = pd.Series(pvalues).rank(method="min", ascending=True).astype(int).to_numpy()
    output = output.sort_values(["field_tail_pvalue", "iforest_anomaly_score"], ascending=[True, False])
    score_dir = data_root / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    output_path = score_dir / "conformal_test.csv"
    output.to_csv(output_path, index=False)
    model_path = score_dir / "conformal_isolation_forest.joblib"
    joblib.dump(model, model_path)
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split_seed": seed,
        "unit": "one deterministic earliest-sector observation per unique TIC source",
        "training_unique_sources": int(len(train)),
        "calibration_unique_sources": int(len(calibration)),
        "test_unique_sources": int(len(test)),
        "calibration_minimum_attainable_pvalue": float(1.0 / (len(calibration) + 1)),
        "calibration_population": "random source-disjoint sample from the same observed field; may contain anomalies",
        "fdr_control_claim": False,
        "interpretation": "field-relative tail ranking for review; not a nominal-star p-value or FDR-controlled discovery list",
        "assumptions": [
            "source-level calibration and test observations are exchangeable samples from the same field",
            "the calibration field may contain rare or common anomalous observations, which can reduce ranking power",
            "one row per TIC reduces repeated-sector dependence but does not remove sector/camera/instrument distribution shift",
        ],
        "feature_columns": feature_columns,
        "excluded_quality_columns": sorted(QUALITY_FEATURE_COLUMNS),
        "output": str(output_path),
        "model_file": str(model_path),
    }
    (score_dir / "conformal_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run
