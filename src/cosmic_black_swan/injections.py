"""Synthetic injection/recovery and detector sensitivity summaries by TESS detector."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from cosmic_black_swan.features import event_shape_features


def _bands(sequence: np.ndarray) -> tuple[float, float, float, float]:
    centered = sequence - np.mean(sequence)
    power = np.abs(np.fft.rfft(centered * np.hanning(len(centered)))) ** 2
    if len(power) <= 4 or power.sum() <= 0:
        return 0.0, 0.0, 0.0, 0.0
    power[0] = 0.0
    total = float(power.sum()) + 1e-12
    n = len(power)
    low = float(power[1 : max(2, n // 16)].sum() / total)
    mid = float(power[max(2, n // 16) : max(3, n // 4)].sum() / total)
    high = float(power[max(3, n // 4) :].sum() / total)
    distribution = power[1:] / total
    positive = distribution[distribution > 0]
    entropy = float(-(positive * np.log(positive)).sum())
    return low, mid, high, entropy


def _inject(sequence: np.ndarray, family: str, amplitude_sigma: float, rng: np.random.Generator) -> np.ndarray:
    n = len(sequence)
    time = np.linspace(0.0, 1.0, n, endpoint=False)
    result = sequence.astype(np.float64, copy=True)
    phase = rng.uniform(0.0, 1.0)
    if family == "eclipse":
        period = rng.uniform(0.2, 0.7)
        duration = rng.uniform(0.008, 0.04)
        orbital = np.mod(time / period - phase + 0.5, 1.0) - 0.5
        half = duration / 2.0
        ingress = duration * 0.12
        primary = np.clip((half + ingress - np.abs(orbital)) / (2.0 * ingress), 0.0, 1.0)
        secondary_phase = np.mod(orbital - 0.5 + 0.5, 1.0) - 0.5
        secondary = np.clip((half + ingress - np.abs(secondary_phase)) / (2.0 * ingress), 0.0, 1.0)
        result -= amplitude_sigma * primary
        result -= amplitude_sigma * rng.uniform(0.0, 1.0) * secondary
    elif family == "flare":
        center = rng.uniform(0.05, 0.95)
        decay = rng.uniform(0.005, 0.08)
        flare = np.where(time >= center, np.exp(-(time - center) / decay), 0.0)
        rise = np.clip((time - (center - decay * 0.2)) / (decay * 0.2), 0.0, 1.0)
        result += amplitude_sigma * flare * rise
    elif family == "periodic":
        period = rng.uniform(0.04, 0.6)
        result += amplitude_sigma * np.sin(2.0 * np.pi * time / period + 2.0 * np.pi * phase)
    elif family == "step_artifact":
        onset = rng.uniform(0.1, 0.9)
        sign = rng.choice([-1.0, 1.0])
        result += sign * amplitude_sigma * (time >= onset)
    else:
        raise ValueError(f"Unknown injection family: {family}")
    return result.astype(np.float32)


def _update_features(row: pd.Series, sequence: np.ndarray) -> dict:
    scale = max(float(row["relative_robust_sigma"]), 1e-8)
    standardized = sequence.astype(np.float64)
    relative = standardized * scale
    differences = np.diff(standardized)
    lag1 = float(np.corrcoef(standardized[:-1], standardized[1:])[0, 1]) if len(standardized) > 2 else 0.0
    if not np.isfinite(lag1):
        lag1 = 0.0
    low, mid, high, entropy = _bands(standardized)
    return {
        "relative_rms": float(np.sqrt(np.mean(relative**2))),
        "relative_robust_sigma": float(1.4826 * np.median(np.abs(relative - np.median(relative)))),
        "standardized_skew": float(skew(standardized, bias=False)),
        "standardized_kurtosis": float(kurtosis(standardized, bias=False)),
        "positive_excursion_sigma": float(np.quantile(standardized, 0.999)),
        "negative_excursion_sigma": float(np.quantile(standardized, 0.001)),
        "fraction_abs_over_3sigma": float(np.mean(np.abs(standardized) > 3.0)),
        "median_abs_diff_sigma": float(np.median(np.abs(differences))),
        "lag1_autocorrelation": lag1,
        "periodogram_low_power": low,
        "periodogram_mid_power": mid,
        "periodogram_high_power": high,
        "periodogram_entropy": entropy,
        **event_shape_features(standardized),
    }


def injection_recovery(
    data_root: Path,
    sample_size: int = 2000,
    amplitudes_sigma: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
    seed: int = 42,
) -> dict:
    """Inject templates into held-out sources using a threshold from separate calibration sources."""
    data_root = data_root.expanduser().resolve()
    feature_path = data_root / "features.csv"
    series_path = data_root / "series.npy"
    run_path = data_root / "scores" / "run.json"
    if not all(path.exists() for path in [feature_path, series_path, run_path]):
        raise FileNotFoundError("Run featurize and score before injection recovery")
    frame = pd.read_csv(feature_path, dtype={"source_id": "string"})
    run = json.loads(run_path.read_text(encoding="utf-8"))
    feature_columns = run["numeric_feature_columns"]
    sequences = np.load(series_path, mmap_mode="r")
    if len(frame) != len(sequences):
        raise ValueError("Feature and sequence rows must be aligned")
    if len(frame) < 50 or sample_size < 1:
        raise ValueError("Need at least 50 observations and a positive injection sample size")

    rng = np.random.default_rng(seed)
    source_ids = frame["source_id"].astype(str).to_numpy()
    unique_sources = rng.permutation(np.unique(source_ids))
    if len(unique_sources) < 20:
        raise ValueError("Need at least 20 unique sources for source-disjoint injection calibration")
    n_train = max(1, int(0.6 * len(unique_sources)))
    n_calibration = max(1, int(0.2 * len(unique_sources)))
    if n_train + n_calibration >= len(unique_sources):
        n_calibration = max(1, len(unique_sources) - n_train - 1)
    train_sources = set(unique_sources[:n_train])
    calibration_sources = set(unique_sources[n_train : n_train + n_calibration])
    test_sources = set(unique_sources[n_train + n_calibration :])
    train_indices = np.flatnonzero(np.isin(source_ids, list(train_sources)))

    def one_observation_per_source(source_group: set[str]) -> np.ndarray:
        indices = []
        for source_id in sorted(source_group):
            choices = np.flatnonzero(source_ids == source_id)
            indices.append(int(rng.choice(choices)))
        return np.asarray(indices, dtype=int)

    calibration_indices = one_observation_per_source(calibration_sources)
    test_indices = one_observation_per_source(test_sources)
    feature_matrix = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(quantile_range=(10.0, 90.0)),
        IsolationForest(n_estimators=300, max_samples="auto", contamination="auto", random_state=seed, n_jobs=-1),
    )
    model.fit(feature_matrix.iloc[train_indices])
    calibration_features = model[:-1].transform(feature_matrix.iloc[calibration_indices])
    calibration_scores = -model[-1].decision_function(calibration_features)
    threshold = float(np.quantile(calibration_scores, 0.99))
    sample_size = min(sample_size, len(test_indices))
    selected = np.sort(rng.choice(test_indices, size=sample_size, replace=False))
    families = ("eclipse", "flare", "periodic", "step_artifact")
    output_rows = []
    for row_index in selected:
        base_row = frame.iloc[row_index]
        base_sequence = np.asarray(sequences[row_index], dtype=np.float32)
        for family in families:
            for amplitude in amplitudes_sigma:
                injected = _inject(base_sequence, family, float(amplitude), rng)
                feature_values = base_row.to_dict()
                feature_values.update(_update_features(base_row, injected))
                model_input = pd.DataFrame([{column: feature_values.get(column, np.nan) for column in feature_columns}])
                transformed = model[:-1].transform(model_input)
                anomaly_score = float(-model[-1].decision_function(transformed)[0])
                output_rows.append(
                    {
                        "source_id": base_row["source_id"],
                        "observation_id": base_row["observation_id"],
                        "sector": int(base_row["sector"]),
                        "camera": int(base_row["camera"]),
                        "ccd": int(base_row["ccd"]),
                        "injection_family": family,
                        "amplitude_sigma": float(amplitude),
                        "anomaly_score": anomaly_score,
                        "recovered_at_frozen_1pct_threshold": bool(anomaly_score >= threshold),
                    }
                )
    injections = pd.DataFrame(output_rows)
    injections.to_csv(data_root / "scores" / "injection_recovery_rows.csv", index=False)
    grouping = ["sector", "camera", "ccd", "injection_family", "amplitude_sigma"]
    summary = (
        injections.groupby(grouping, dropna=False)
        .agg(injections=("recovered_at_frozen_1pct_threshold", "size"), recall=("recovered_at_frozen_1pct_threshold", "mean"))
        .reset_index()
    )
    summary["baseline_threshold_score"] = threshold
    summary["interpretation"] = "synthetic-template recovery on sampled real backgrounds; not a complete instrument blind-spot map"
    summary.to_csv(data_root / "scores" / "blindspot_sensitivity_map.csv", index=False)
    result = {
        "injections": int(len(injections)),
        "background_sources_sampled": int(frame.iloc[selected]["source_id"].nunique()),
        "train_unique_sources": int(len(train_sources)),
        "calibration_unique_sources": int(len(calibration_sources)),
        "test_unique_sources": int(len(test_sources)),
        "evaluation_protocol": "fit Isolation Forest on training sources, freeze threshold at calibration-source 99th percentile, inject into one held-out observation per test source",
        "frozen_threshold_baseline_quantile": 0.99,
        "threshold_score": threshold,
        "injection_families": list(families),
        "amplitudes_sigma": list(amplitudes_sigma),
        "grouping": grouping,
        "map_file": str(data_root / "scores" / "blindspot_sensitivity_map.csv"),
        "caveat": "Sensitivity maps only cover these injected templates and sampled sector/camera/CCD backgrounds; validate with target-pixel data and full pipeline injections.",
    }
    (data_root / "scores" / "injection_recovery_run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
