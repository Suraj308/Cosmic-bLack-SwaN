"""Resumable, sector-stratified downloads of TESS light-curve products from MAST."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import pandas as pd

from cosmic_black_swan.manifest import read_manifest, write_manifest


def parse_sectors(spec: str) -> list[int]:
    """Parse values such as '1-4,10,12-14'."""
    sectors: set[int] = set()
    for part in spec.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            start, end = (int(value) for value in item.split("-", maxsplit=1))
            if start > end:
                raise ValueError(f"Invalid descending sector range: {item}")
            sectors.update(range(start, end + 1))
        else:
            sectors.add(int(item))
    if not sectors or min(sectors) < 1:
        raise ValueError("Provide one or more positive TESS sector numbers")
    return sorted(sectors)


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _tic_from_filename(filename: str) -> str:
    name = Path(filename).name
    # TESS-SPOC HLSP convention: ..._<16-digit TIC>-sNNNN_...
    match = re.search(r"_(\d{8,16})-s(\d{4})_", name, flags=re.IGNORECASE)
    if match:
        return str(int(match.group(1)))
    # Mission SPOC convention: ...-sNNNN-<TIC>-<camera/CCD>-...
    match = re.search(r"-s\d{4}-(\d{8,16})-", name, flags=re.IGNORECASE)
    return str(int(match.group(1))) if match else ""


def _stable_key(seed: int, uri: str) -> str:
    return hashlib.sha256(f"{seed}:{uri}".encode("utf-8")).hexdigest()


def _mast_table_frame(table) -> pd.DataFrame:
    frame = table.to_pandas()
    frame.columns = [str(column) for column in frame.columns]
    return frame


def fetch_tess(
    data_root: Path,
    sectors: list[int],
    max_lightcurves: int,
    per_sector_cap: int,
    seed: int = 42,
    batch_size: int = 64,
    pause_seconds: float = 0.2,
) -> dict:
    """Query MAST and download up to the requested number of unique light-curve files."""
    try:
        from astroquery.mast import Observations
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies first: pip install -e .") from exc

    data_root = data_root.expanduser().resolve()
    raw_dir = data_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_root / "manifest.csv"
    current = read_manifest(manifest_path)
    complete_mask = current["status"].astype("string").isin(["COMPLETE", "ARCHIVED"])
    known = set(current.loc[complete_mask, "data_uri"].dropna().astype(str))
    completed = int(complete_mask.sum())
    remaining = max(0, max_lightcurves - completed)
    if remaining == 0:
        return {"downloaded_or_complete": completed, "requested_total": max_lightcurves}

    pending_rows: list[dict] = []
    selected_product_rows = []
    queried_products = 0
    for sector in sectors:
        if remaining <= 0:
            break
        observations = Observations.query_criteria(
            obs_collection="TESS",
            dataproduct_type="timeseries",
            sequence_number=int(sector),
        )
        if observations is None or len(observations) == 0:
            continue
        products = Observations.get_product_list(observations)
        if products is None or len(products) == 0:
            continue
        frame = _mast_table_frame(products)
        if "productFilename" not in frame or "dataURI" not in frame:
            continue
        is_lc = frame["productFilename"].astype("string").str.lower().str.endswith("lc.fits")
        if "productSubGroupDescription" in frame:
            subgroup = frame["productSubGroupDescription"].astype("string").str.upper()
            is_lc &= subgroup.eq("LC") | subgroup.isna()
        frame = frame.loc[is_lc].copy()
        frame["dataURI"] = frame["dataURI"].astype("string")
        frame = frame[frame["dataURI"].notna() & ~frame["dataURI"].astype(str).isin(known)]
        if frame.empty:
            continue

        # Prefer a pipeline product with an explicit TIC ID; stable ordering makes reruns repeatable.
        frame["_source_id"] = frame["productFilename"].map(_tic_from_filename)
        frame["_product_row_index"] = frame.index
        if "obsID" in frame:
            frame["_obs_id"] = frame["obsID"].map(_text)
        else:
            frame["_obs_id"] = ""
        frame["_priority"] = frame["productFilename"].astype(str).str.contains(
            "hlsp_tess-spoc", case=False
        ).astype(int)
        frame["_key"] = frame["dataURI"].astype(str).map(lambda uri: _stable_key(seed, uri))
        frame = frame.sort_values(["_source_id", "_priority", "_key"], ascending=[True, False, True])
        # Avoid counting multiple pipeline reductions of the same TIC in one sector as multiple stars.
        if frame["_source_id"].ne("").any():
            identified = frame[frame["_source_id"].ne("")].drop_duplicates("_source_id", keep="first")
            unidentified = frame[frame["_source_id"].eq("")]
            frame = pd.concat([identified, unidentified], ignore_index=True)
        frame = frame.sort_values("_key")
        sector_limit = min(per_sector_cap, remaining)
        chosen = frame.head(sector_limit)
        queried_products += len(frame)
        for product_index, row in chosen.iterrows():
            uri = _text(row.get("dataURI"))
            if not uri or uri in known:
                continue
            pending_rows.append(
                {
                    "data_uri": uri,
                    "obs_id": _text(row.get("_obs_id")),
                    "source_id": _text(row.get("_source_id")),
                    "sector": int(sector),
                    "product_filename": _text(row.get("productFilename")),
                    "local_path": "",
                    "status": "PENDING",
                    "message": "",
                }
            )
            selected_product_rows.append(products[[int(row["_product_row_index"])]] )
            known.add(uri)
            remaining -= 1
        if pause_seconds:
            time.sleep(pause_seconds)

    # Persist the selected sample before downloads so interrupted runs are diagnosable.
    if pending_rows:
        write_manifest(manifest_path, pending_rows)

    # Download in batches using the original MAST product rows. Astroquery returns one
    # manifest row for each input product, including its local path and status.
    failed_rows: list[dict] = []
    for offset in range(0, len(pending_rows), batch_size):
        batch = pending_rows[offset : offset + batch_size]
        product_batch = selected_product_rows[offset : offset + batch_size]
        try:
            from astropy.table import vstack

            product_table = vstack(product_batch, metadata_conflicts="silent")
            result_table = Observations.download_products(
                product_table,
                download_dir=str(raw_dir),
                flat=True,
                cache=True,
                verbose=False,
            )
            for index, row in enumerate(batch):
                path_value = result_table["Local Path"][index]
                status_value = _text(result_table["Status"][index])
                message_value = _text(result_table["Message"][index])
                path_text = _text(path_value)
                local_path = Path(path_text) if path_text else None
                if local_path is not None and not local_path.is_absolute():
                    local_path = Path.cwd() / local_path
                exists = bool(local_path is not None and local_path.exists())
                row["local_path"] = path_text
                row["status"] = "COMPLETE" if exists and status_value in {"COMPLETE", "SKIPPED"} else "FAILED"
                row["message"] = "" if row["status"] == "COMPLETE" else message_value or status_value
                if not exists:
                    failed_rows.append(row.copy())
        except Exception as exc:  # keep already completed products and make the failure visible
            for row in batch:
                row["status"] = "FAILED"
                row["message"] = f"{type(exc).__name__}: {exc}"
                failed_rows.append(row.copy())
        write_manifest(manifest_path, batch)
        if pause_seconds:
            time.sleep(pause_seconds)

    final = read_manifest(manifest_path)
    tracked = int(final["status"].astype("string").isin(["COMPLETE", "ARCHIVED"]).sum())
    selected_uris = {row["data_uri"] for row in pending_rows}
    new_complete_mask = final["data_uri"].astype(str).isin(selected_uris) & final["status"].astype("string").eq("COMPLETE")
    newly_completed = int(new_complete_mask.sum())
    return {
        "downloaded_or_complete": tracked,
        "newly_completed": newly_completed,
        "newly_selected": len(pending_rows),
        "newly_failed": len(failed_rows),
        "queried_lightcurve_products": queried_products,
        "manifest": str(manifest_path),
    }
