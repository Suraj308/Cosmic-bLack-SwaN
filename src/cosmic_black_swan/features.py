"""TESS light-curve quality handling and deterministic feature extraction."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.stats import kurtosis, skew

SEQUENCE_LENGTH = 512


def _unique_tic_count(source_ids: pd.Series) -> int:
    values = source_ids.astype("string")
    return int(values[values.str.fullmatch(r"\d{8,16}", na=False)].nunique())


def _header_value(hdul, key: str, default=""):
    for hdu in hdul:
        if key in hdu.header:
            value = hdu.header.get(key)
            if value is not None:
                return value
    return default


def _source_id(hdul, path: Path) -> str:
    tic = _header_value(hdul, "TICID", None)
    if tic is not None:
        try:
            return str(int(tic))
        except (TypeError, ValueError):
            pass
    object_name = str(_header_value(hdul, "OBJECT", ""))
    match = re.search(r"(?:TIC\s*)?(\d{8,16})", object_name, re.IGNORECASE)
    if match:
        return str(int(match.group(1)))
    match = re.search(r"_(\d{8,16})-s\d{4}_", path.name, re.IGNORECASE)
    if match:
        return str(int(match.group(1)))
    return "unknown-" + hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:12]


def _longest_run(time: np.ndarray, flux: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    if len(time) < 3:
        return time, flux, 1
    differences = np.diff(time)
    positive = differences[differences > 0]
    cadence = float(np.median(positive)) if positive.size else 0.0
    if cadence <= 0:
        return time, flux, 1
    breaks = np.flatnonzero((differences <= 0) | (differences > 5.0 * cadence)) + 1
    bounds = np.r_[0, breaks, len(time)]
    runs = [(int(bounds[i]), int(bounds[i + 1])) for i in range(len(bounds) - 1)]
    start, end = max(runs, key=lambda span: span[1] - span[0])
    return time[start:end], flux[start:end], len(runs)


def _uniform_bin_average(time: np.ndarray, values: np.ndarray, bins: int) -> np.ndarray:
    edges = np.linspace(float(time[0]), float(time[-1]), bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    indices = np.searchsorted(edges, time, side="right") - 1
    indices = np.clip(indices, 0, bins - 1)
    counts = np.bincount(indices, minlength=bins)
    totals = np.bincount(indices, weights=values, minlength=bins)
    occupied = counts > 0
    averages = np.empty(bins, dtype=np.float64)
    averages[occupied] = totals[occupied] / counts[occupied]
    averages[~occupied] = np.interp(centers[~occupied], centers[occupied], averages[occupied])
    return averages.astype(np.float32)


def _periodogram_bands(sequence: np.ndarray) -> tuple[float, float, float, float]:
    centered = sequence - np.mean(sequence)
    power = np.abs(np.fft.rfft(centered * np.hanning(len(centered)))) ** 2
    if len(power) <= 4 or float(power.sum()) <= 0:
        return 0.0, 0.0, 0.0, 0.0
    power[0] = 0.0
    total = float(power.sum()) + 1e-12
    n = len(power)
    low = float(power[1 : max(2, n // 16)].sum() / total)
    mid = float(power[max(2, n // 16) : max(3, n // 4)].sum() / total)
    high = float(power[max(3, n // 4) :].sum() / total)
    distribution = power[1:] / total
    entropy = float(-(distribution[distribution > 0] * np.log(distribution[distribution > 0])).sum())
    return low, mid, high, entropy


def event_shape_features(sequence: np.ndarray) -> dict[str, float]:
    """Summarize positive/negative excursions on the fixed-length sequence.

    These features are computed on the same 512-bin sequence used by injection
    recovery, so baseline and injected values share the same representation.
    They provide simple morphology cues for dips, flares, and sharp edges.
    """
    values = np.asarray(sequence, dtype=np.float64).reshape(-1)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    if values.size == 0:
        output = {"positive_max_step_sigma": 0.0, "negative_max_step_sigma": 0.0}
        for polarity, direction in (("positive", "above"), ("negative", "below")):
            for threshold in (2.0, 4.0):
                for metric in ("occupancy", "excess_area", "longest_run_fraction", "event_count"):
                    output[f"{polarity}_{metric}_{direction}_{threshold:g}sigma"] = 0.0
        return output

    output: dict[str, float] = {}
    differences = np.diff(values)
    output["positive_max_step_sigma"] = (
        float(max(0.0, np.max(differences))) if differences.size else 0.0
    )
    output["negative_max_step_sigma"] = (
        float(max(0.0, -np.min(differences))) if differences.size else 0.0
    )

    for polarity, direction, sign in (("positive", "above", 1.0), ("negative", "below", -1.0)):
        excursions = sign * values
        for threshold in (2.0, 4.0):
            active = excursions >= threshold
            transitions = np.diff(np.r_[False, active, False].astype(np.int8))
            starts = np.flatnonzero(transitions == 1)
            ends = np.flatnonzero(transitions == -1)
            longest_run = int(np.max(ends - starts)) if starts.size else 0
            suffix = f"{threshold:g}sigma"
            output[f"{polarity}_occupancy_{direction}_{suffix}"] = float(np.mean(active))
            output[f"{polarity}_excess_area_{direction}_{suffix}"] = float(
                np.maximum(excursions - threshold, 0.0).mean()
            )
            output[f"{polarity}_longest_run_fraction_{direction}_{suffix}"] = float(
                longest_run / values.size
            )
            output[f"{polarity}_event_count_{direction}_{suffix}"] = float(starts.size)
    return output


def extract_one(path: Path) -> tuple[dict, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(path, memmap=True) as hdul:
            if len(hdul) < 2 or hdul[1].data is None:
                raise ValueError("No TESS light-curve table in FITS extension 1")
            data = hdul[1].data
            names = {name.upper(): name for name in data.names}
            if "TIME" not in names:
                raise ValueError("Missing TIME column")
            flux_name = "PDCSAP_FLUX" if "PDCSAP_FLUX" in names else "SAP_FLUX"
            if flux_name not in names:
                raise ValueError("Missing PDCSAP_FLUX and SAP_FLUX columns")
            time = np.asarray(data[names["TIME"]], dtype=np.float64)
            flux = np.asarray(data[names[flux_name]], dtype=np.float64)
            quality = np.asarray(data[names["QUALITY"]], dtype=np.int64) if "QUALITY" in names else np.zeros(len(time), dtype=np.int64)
            source_id = _source_id(hdul, path)
            sector = int(_header_value(hdul, "SECTOR", 0) or 0)
            camera = int(_header_value(hdul, "CAMERA", 0) or 0)
            ccd = int(_header_value(hdul, "CCD", 0) or 0)
            ra_deg = float(_header_value(hdul, "RA_OBJ", np.nan))
            dec_deg = float(_header_value(hdul, "DEC_OBJ", np.nan))

    finite = np.isfinite(time) & np.isfinite(flux)
    base_valid = finite & (quality == 0)
    quality_fallback = False
    if int(base_valid.sum()) < 32:
        base_valid = finite
        quality_fallback = True
    if int(base_valid.sum()) < 32:
        raise ValueError(f"Only {int(base_valid.sum())} usable cadences")

    selected_time = time[base_valid]
    selected_flux = flux[base_valid]
    order = np.argsort(selected_time)
    selected_time = selected_time[order]
    selected_flux = selected_flux[order]
    unique = np.r_[True, np.diff(selected_time) > 0]
    selected_time = selected_time[unique]
    selected_flux = selected_flux[unique]
    if len(selected_time) < 32:
        raise ValueError("Fewer than 32 distinct valid timestamps")

    median_flux = float(np.median(selected_flux))
    if not np.isfinite(median_flux) or abs(median_flux) < 1e-15:
        raise ValueError("Flux median is zero or invalid")
    relative = selected_flux / median_flux - 1.0
    center = float(np.median(relative))
    mad = float(np.median(np.abs(relative - center)))
    robust_sigma = max(1.4826 * mad, float(np.std(relative)) * 1e-3, 1e-8)
    standardized = (relative - center) / robust_sigma

    run_time, run_flux, segment_count = _longest_run(selected_time, standardized)
    if len(run_time) < 16:
        run_time, run_flux = selected_time, standardized
    sequence = _uniform_bin_average(run_time, run_flux, SEQUENCE_LENGTH)
    sequence = np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0)
    morphology_features = event_shape_features(sequence)

    low_power, mid_power, high_power, spectral_entropy = _periodogram_bands(sequence)
    differences = np.diff(standardized)
    lag1 = float(np.corrcoef(standardized[:-1], standardized[1:])[0, 1]) if len(standardized) > 2 else 0.0
    if not np.isfinite(lag1):
        lag1 = 0.0
    cadence = float(np.median(np.diff(selected_time)))
    features = {
        "source_id": source_id,
        "observation_id": f"{source_id}-s{sector:04d}-cam{camera}-ccd{ccd}",
        "sector": sector,
        "camera": camera,
        "ccd": ccd,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "path": str(path.resolve()),
        "flux_column": flux_name,
        "n_cadences_raw": int(len(time)),
        "n_cadences_valid": int(len(selected_time)),
        "quality_rejected_fraction": float(1.0 - base_valid.sum() / max(1, finite.sum())) if not quality_fallback else 0.0,
        "quality_fallback": int(quality_fallback),
        "valid_fraction": float(base_valid.sum() / max(1, len(time))),
        "duration_days": float(selected_time[-1] - selected_time[0]),
        "median_cadence_days": cadence,
        "longest_segment_fraction": float(len(run_time) / len(selected_time)),
        "segment_count": int(segment_count),
        "relative_rms": float(np.sqrt(np.mean(relative**2))),
        "relative_robust_sigma": float(robust_sigma),
        "standardized_skew": float(skew(standardized, bias=False)) if len(standardized) > 3 else 0.0,
        "standardized_kurtosis": float(kurtosis(standardized, bias=False)) if len(standardized) > 4 else 0.0,
        "positive_excursion_sigma": float(np.quantile(standardized, 0.999)),
        "negative_excursion_sigma": float(np.quantile(standardized, 0.001)),
        "fraction_abs_over_3sigma": float(np.mean(np.abs(standardized) > 3.0)),
        "median_abs_diff_sigma": float(np.median(np.abs(differences))) if len(differences) else 0.0,
        "lag1_autocorrelation": lag1,
        "periodogram_low_power": low_power,
        "periodogram_mid_power": mid_power,
        "periodogram_high_power": high_power,
        "periodogram_entropy": spectral_entropy,
        **morphology_features,
    }
    return features, sequence


def featurize(data_root: Path, append: bool = False) -> dict:
    """Extract features; append mode retains prior feature/sequence rows for batch processing."""
    from tqdm.auto import tqdm

    data_root = data_root.expanduser().resolve()
    manifest_path = data_root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}. Run `cbs fetch` first.")
    manifest = pd.read_csv(manifest_path, dtype={"source_id": "string"})
    existing_features = None
    existing_sequences = None
    existing_observations: set[str] = set()
    existing_paths: set[str] = set()
    feature_output = data_root / "features.csv"
    sequence_output = data_root / "series.npy"
    if append and (feature_output.exists() or sequence_output.exists()):
        if not feature_output.exists() or not sequence_output.exists():
            raise FileNotFoundError("Append mode requires both existing features.csv and series.npy")
        existing_features = pd.read_csv(feature_output, dtype={"source_id": "string"})
        existing_sequences = np.load(sequence_output, mmap_mode="r")
        if len(existing_features) != len(existing_sequences):
            raise ValueError("Existing features.csv and series.npy rows are misaligned")
        existing_observations = set(existing_features["observation_id"].astype(str))
        existing_paths = set(existing_features["path"].astype(str))
    paths = []
    if "local_path" in manifest:
        paths.extend(Path(value) for value in manifest.loc[manifest["status"].eq("COMPLETE"), "local_path"].dropna())
    paths.extend((data_root / "raw").rglob("*_lc.fits"))
    paths.extend((data_root / "raw").rglob("*-lc.fits"))
    files = sorted({path.resolve() for path in paths if path.exists() and path.suffix.lower() == ".fits"})
    if append and existing_paths:
        files = [path for path in files if str(path) not in existing_paths]
    if not files:
        if append and existing_features is not None:
            inventory = {
                "processed_lightcurve_files": int(len(existing_features)),
                "unique_sources": int(existing_features["source_id"].nunique()),
                "unique_tic_sources": _unique_tic_count(existing_features["source_id"]),
                "sector_observations": int(existing_features["observation_id"].nunique()),
                "newly_processed_files": 0,
                "feature_failures": 0,
                "append_mode": True,
                "sequence_length": int(existing_sequences.shape[1]),
                "sequence_resampling": "mean within 512 uniform bins over the longest continuous run; empty bins are interpolated",
            }
            (data_root / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
            return inventory
        raise FileNotFoundError(f"No local light-curve FITS files found under {data_root / 'raw'}")

    rows: list[dict] = []
    sequences: list[np.ndarray] = []
    errors: list[dict] = []
    for path in tqdm(files, desc="Featurizing TESS LCs"):
        try:
            feature_row, sequence = extract_one(path)
            if append and feature_row["observation_id"] in existing_observations:
                continue
            rows.append(feature_row)
            sequences.append(sequence)
        except Exception as exc:
            errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})

    if not rows and existing_features is None:
        raise RuntimeError("No valid light curves could be featurized; inspect data/feature_errors.csv")
    new_frame = pd.DataFrame(rows)
    new_sequences = np.stack(sequences).astype(np.float32) if sequences else np.empty((0, SEQUENCE_LENGTH), dtype=np.float32)
    if append and existing_features is not None:
        frame = pd.concat([existing_features, new_frame], ignore_index=True)
        combined_sequences = np.concatenate([np.asarray(existing_sequences), new_sequences], axis=0)
        frame.to_csv(feature_output, index=False)
        np.save(sequence_output, combined_sequences.astype(np.float32), allow_pickle=False)
    else:
        frame = new_frame
        frame.to_csv(feature_output, index=False)
        np.save(sequence_output, new_sequences, allow_pickle=False)
    error_path = data_root / "feature_errors.csv"
    successful_paths = {str(row["path"]) for row in rows}
    new_errors = pd.DataFrame(errors, columns=["path", "error"])
    if append and error_path.exists():
        old_errors = pd.read_csv(error_path)
        old_errors = old_errors[~old_errors["path"].astype(str).isin(successful_paths)]
        new_errors = pd.concat([old_errors, new_errors], ignore_index=True).drop_duplicates("path", keep="last")
    new_errors.to_csv(error_path, index=False)
    inventory = {
        "processed_lightcurve_files": int(len(frame)),
        "unique_sources": int(frame["source_id"].nunique()),
        "unique_tic_sources": _unique_tic_count(frame["source_id"]),
        "sector_observations": int(frame["observation_id"].nunique()),
        "newly_processed_files": int(len(rows)),
        "feature_failures": int(len(new_errors)),
        "append_mode": bool(append),
        "sequence_length": int(SEQUENCE_LENGTH),
        "flux_choice": "PDCSAP_FLUX when present, else SAP_FLUX",
        "quality_policy": "finite and quality==0; finite-only fallback if fewer than 32 valid samples",
        "sequence_resampling": "mean within 512 uniform bins over the longest continuous run; empty bins are interpolated",
    }
    (data_root / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return inventory
