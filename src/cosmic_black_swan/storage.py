"""Careful local-disk reclamation after a completed Google Drive snapshot."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from cosmic_black_swan.cloud_drive import _file_sha256
from cosmic_black_swan.manifest import read_manifest, write_manifest


def prune_archived_lightcurves(data_root: Path, snapshot_id: str) -> dict:
    """Remove local raw light-curve FITS only after a matching Drive snapshot receipt.

    Processed features/sequences and target-pixel files are retained. FITS products that
    failed feature extraction are kept on disk. Original raw products remain recoverable
    from the referenced Drive snapshot.
    """
    root = data_root.expanduser().resolve()
    token = snapshot_id.strip()
    if not re.fullmatch(r"\d{8}T\d{12}Z", token):
        raise ValueError("snapshot_id must be a timestamp returned by `cbs drive-backup`")
    receipt_path = root / "checkpoints" / f"drive_{token}.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"No local completed Drive backup receipt for snapshot {token}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("snapshot_id") != token or not receipt.get("manifest_drive_file_id"):
        raise ValueError("Drive backup receipt is incomplete or does not match the requested snapshot")
    uploaded_hashes = {item["path"]: item["sha256"] for item in receipt.get("files", [])}

    manifest_path = root / "manifest.csv"
    feature_path = root / "features.csv"
    if not manifest_path.exists() or not feature_path.exists():
        raise FileNotFoundError("Need manifest.csv and features.csv before pruning local FITS files")
    manifest = read_manifest(manifest_path)
    features = pd.read_csv(feature_path, dtype={"source_id": "string"})
    feature_names = {Path(str(value)).name for value in features["path"].dropna()}
    raw_root = (root / "raw").resolve()
    rows_to_archive = manifest[manifest["status"].astype("string").isin(["COMPLETE", "ARCHIVED"])].copy()
    paths_to_remove: list[tuple[int, Path, str]] = []
    retained: list[dict] = []

    for index, row in rows_to_archive.iterrows():
        filename_value = row.get("product_filename", "")
        filename = "" if pd.isna(filename_value) else str(filename_value).strip()
        if not filename:
            raise ValueError(f"Manifest row {index} has no product filename; refusing to prune")
        already_archived = str(row.get("status", "")) == "ARCHIVED"
        stored_path = Path(str(row.get("local_path", ""))).expanduser()
        candidate = stored_path.resolve() if stored_path.is_file() else None
        if candidate is None or (raw_root not in candidate.parents):
            matches = list(raw_root.rglob(filename)) if raw_root.exists() else []
            matches = [item.resolve() for item in matches if item.is_file()]
            if already_archived and not matches:
                continue  # A prior interrupted prune already removed this source file.
            if len(matches) != 1:
                raise FileNotFoundError(f"Could not uniquely locate raw light-curve file {filename} under {raw_root}")
            candidate = matches[0]
        if raw_root not in candidate.parents:
            raise ValueError(f"Refusing to prune a path outside {raw_root}: {candidate}")
        relative = candidate.relative_to(root).as_posix()
        expected_hash = uploaded_hashes.get(relative)
        if not expected_hash:
            retained.append({"path": relative, "reason": "not included in selected Drive snapshot"})
            continue
        if _file_sha256(candidate) != expected_hash:
            retained.append({"path": relative, "reason": "local file hash differs from selected Drive snapshot"})
            continue
        if candidate.name not in feature_names:
            retained.append({"path": relative, "reason": "no matching row in features.csv; likely feature extraction failure"})
            continue
        paths_to_remove.append((index, candidate, relative))

    updated_rows = []
    for index, _, _ in paths_to_remove:
        updated_rows.append(
            {
                "data_uri": manifest.loc[index, "data_uri"],
                "local_path": "",
                "status": "ARCHIVED",
                "message": f"Raw FITS archived in Google Drive snapshot {token}; derived features retained.",
            }
        )
    if updated_rows:
        # Record archival before unlinking so a session interruption is restartable.
        write_manifest(manifest_path, updated_rows)
    removed = []
    for _, path, relative in paths_to_remove:
        path.unlink(missing_ok=True)
        removed.append(relative)

    audit_dir = root / "checkpoints"
    audit_dir.mkdir(parents=True, exist_ok=True)
    errors_path = root / "feature_errors.csv"
    retained_feature_failures = len(pd.read_csv(errors_path)) if errors_path.exists() else 0
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_id": token,
        "raw_lightcurve_files_removed": len(removed),
        "removed_paths": removed,
        "feature_failures_retained": int(retained_feature_failures),
        "raw_files_retained": retained,
        "note": "Source FITS are recoverable from the Drive snapshot; features.csv and series.npy remain local and in later snapshots.",
    }
    audit_path = audit_dir / f"pruned_{token}.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return {
        "audit": str(audit_path),
        "snapshot_id": token,
        "raw_lightcurve_files_removed": len(removed),
        "raw_files_retained": retained,
        "paths": removed,
    }
