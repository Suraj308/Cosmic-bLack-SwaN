"""XGBoost supervised classifier for positively catalog-labeled variability classes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

from cosmic_black_swan.score import NON_FEATURE_COLUMNS, QUALITY_FEATURE_COLUMNS


LABEL_COLUMNS = {"source_id", "class_label", "evidence_level", "label_sources"}


def train_xgboost(
    data_root: Path,
    labels_path: Path,
    seed: int = 42,
    minimum_evidence: str = "single_catalog",
    minimum_gaia_score: float = 0.8,
) -> dict:
    """Train a known-class classifier using only explicitly supported labels.

    Unlabeled stars are excluded from training; they are never silently assigned a normal class.
    A source-level split prevents repeated sectors of the same TIC from leaking across partitions.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError("Install XGBoost with `pip install -e '.[boost]'`") from exc

    data_root = data_root.expanduser().resolve()
    features = pd.read_csv(data_root / "features.csv", dtype={"source_id": "string"})
    labels = pd.read_csv(labels_path, dtype={"source_id": "string", "class_label": "string"})
    missing = {"source_id", "class_label"} - set(labels.columns)
    if missing:
        raise ValueError(f"Label file is missing required columns: {sorted(missing)}")
    evidence_rank = {"well_supported": 3, "well-supported": 3, "single_catalog": 2, "tentative": 1}
    required_rank = evidence_rank.get(minimum_evidence.lower())
    if required_rank is None:
        raise ValueError("minimum_evidence must be well_supported, single_catalog, or tentative")
    if "evidence_level" in labels:
        ranks = labels["evidence_level"].astype("string").str.lower().map(evidence_rank).fillna(0)
        labels = labels[ranks >= required_rank]
    if "gaia_class_score" in labels and "label_sources" in labels:
        is_gaia = labels["label_sources"].astype("string").str.contains("Gaia DR3", na=False)
        score = pd.to_numeric(labels["gaia_class_score"], errors="coerce")
        labels = labels[~is_gaia | score.ge(minimum_gaia_score)]
    labels = labels.dropna(subset=["source_id", "class_label"])
    labels = labels[labels["class_label"].astype(str).str.strip().ne("")].drop_duplicates("source_id", keep="last")
    joined = features.merge(labels[["source_id", "class_label"]], on="source_id", how="inner", validate="many_to_one")
    excluded = NON_FEATURE_COLUMNS | QUALITY_FEATURE_COLUMNS | {
        "sector", "camera", "ccd", "quality_fallback", "segment_count",
        "n_cadences_raw", "n_cadences_valid",
    }
    numeric = [column for column in features.select_dtypes(include=[np.number]).columns if column not in excluded]
    if joined["class_label"].nunique() < 2 or joined["source_id"].nunique() < 10:
        raise ValueError("Need at least two supported classes and ten labeled sources")

    class_counts_per_source = joined.groupby("source_id")["class_label"].nunique()
    if class_counts_per_source.gt(1).any():
        raise ValueError("A source has conflicting class labels; resolve conflicts before classifier training")
    # Aggregate repeated sectors before fitting/evaluation so highly observed stars do
    # not receive extra training weight or dominate the reported test metrics.
    source_frame = joined.groupby("source_id", as_index=False)[numeric].median()
    source_frame["class_label"] = (
        joined.groupby("source_id")["class_label"].first().reindex(source_frame["source_id"]).to_numpy()
    )
    source_frame["observation_count"] = joined.groupby("source_id").size().reindex(source_frame["source_id"]).to_numpy()

    encoder = LabelEncoder()
    y = encoder.fit_transform(source_frame["class_label"].astype(str))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, test_idx = next(splitter.split(source_frame[numeric], y, groups=source_frame["source_id"].astype(str)))
    train_classes = np.unique(y[train_idx])
    if len(train_classes) != len(encoder.classes_):
        raise ValueError("A class is absent from the training split; revise the source-level split or labels")

    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )
    x = source_frame[numeric].replace([np.inf, -np.inf], np.nan)
    model.fit(x.iloc[train_idx], y[train_idx])
    probabilities = model.predict_proba(x.iloc[test_idx])
    predicted = probabilities.argmax(axis=1)
    truth = y[test_idx]
    metrics = {
        "source_disjoint_test_accuracy": float(accuracy_score(truth, predicted)),
        "source_disjoint_test_macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "classification_report": classification_report(
            truth,
            predicted,
            labels=np.arange(len(encoder.classes_)),
            target_names=encoder.classes_.tolist(),
            output_dict=True,
            zero_division=0,
        ),
    }
    predictions = source_frame.iloc[test_idx][["source_id", "observation_count"]].copy()
    predictions["true_class"] = encoder.inverse_transform(truth)
    predictions["predicted_class"] = encoder.inverse_transform(predicted)
    predictions["predicted_probability"] = probabilities.max(axis=1)
    for class_index, label in enumerate(encoder.classes_):
        predictions[f"probability_{label}"] = probabilities[:, class_index]

    output_dir = data_root / "scores"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "xgboost_labeled_test.csv", index=False)
    model_dir = data_root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(model_dir / "xgboost_catalog_classes.json")
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "XGBClassifier",
        "seed": seed,
        "minimum_label_evidence": minimum_evidence,
        "minimum_gaia_class_score": minimum_gaia_score,
        "feature_columns": numeric,
        "classes": encoder.classes_.tolist(),
        "labeled_sources": int(source_frame["source_id"].nunique()),
        "training_rows": int(len(train_idx)),
        "heldout_rows": int(len(test_idx)),
        "heldout_sources": int(source_frame.iloc[test_idx]["source_id"].nunique()),
        "evaluation_unit": "one median-aggregated feature row per unique TIC; repeated sectors do not overweight a source",
        "metrics": metrics,
        "interpretation": "known-class classifier; not an open-world novelty score and not trained on unlabeled-as-normal examples",
    }
    (output_dir / "xgboost_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run
