"""Target-pixel download and a first-pass aperture/neighborhood contamination audit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from cosmic_black_swan.catalogs import query_gaia_vizier


def _download_tpf(data_root: Path, source_id: str, ra_deg: float, dec_deg: float, sector: int | None):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Observations

    center = SkyCoord(ra_deg * u.deg, dec_deg * u.deg, frame="icrs")
    observations = Observations.query_region(center, radius=3.0 * u.arcsec, obs_collection="TESS")
    if observations is None or len(observations) == 0:
        raise RuntimeError("MAST returned no nearby TESS observations")
    products = Observations.get_product_list(observations)
    frame = products.to_pandas()
    lc_mask = frame["productFilename"].astype("string").str.lower().str.endswith("tp.fits")
    if "productSubGroupDescription" in frame:
        subgroup = frame["productSubGroupDescription"].astype("string").str.upper()
        lc_mask &= subgroup.eq("TP") | subgroup.isna()
    selected = products[np.flatnonzero(lc_mask.to_numpy())]
    if len(selected) == 0:
        raise RuntimeError("MAST returned no target-pixel FITS products for this source")
    if sector is not None:
        filename = frame.loc[lc_mask, "productFilename"].astype(str)
        sector_mask = filename.str.contains(fr"-s{int(sector):04d}-|s{int(sector):04d}_", case=False, regex=True)
        selected = selected[np.flatnonzero(sector_mask.to_numpy())]
        if len(selected) == 0:
            raise RuntimeError(f"No target-pixel FITS product found for sector {sector}")
    raw_dir = data_root / "raw" / "target-pixels"
    raw_dir.mkdir(parents=True, exist_ok=True)
    result = Observations.download_products(selected, download_dir=str(raw_dir), flat=True, cache=True, verbose=False)
    downloaded = []
    for row in result:
        local = Path(str(row["Local Path"]))
        if not local.is_absolute():
            local = Path.cwd() / local
        if str(row["Status"]).strip().upper() in {"COMPLETE", "SKIPPED"} and local.exists():
            downloaded.append(local)
    if not downloaded:
        raise RuntimeError("MAST target-pixel download did not return a completed local file")
    return downloaded


def _audit_one(path: Path, source_id: str, gaia: dict | None) -> dict:
    with fits.open(path, memmap=True) as hdul:
        if len(hdul) < 3 or hdul[1].data is None or hdul[2].data is None:
            raise ValueError("Target-pixel FITS needs light-curve and aperture extensions")
        data = hdul[1].data
        names = {name.upper(): name for name in data.names}
        if "FLUX" not in names:
            raise ValueError("Target-pixel product is missing FLUX")
        flux = np.asarray(data[names["FLUX"]], dtype=np.float64)
        if flux.ndim != 3:
            raise ValueError(f"Expected cadence,row,column FLUX cube; received {flux.shape}")
        if "FLUX_BKG" in names:
            flux = flux - np.asarray(data[names["FLUX_BKG"]], dtype=np.float64)
        aperture = np.asarray(hdul[2].data)
        # TESS APERTURE bit value 2 marks the optimal photometric aperture.
        optimal_mask = (aperture.astype(np.int64) & 2) > 0
        if not optimal_mask.any():
            raise ValueError("No selected pixels in the TPF aperture mask")
        median_image = np.nanmedian(flux, axis=0)
        positive = np.clip(median_image, 0.0, None)
        aperture_flux = float(np.nansum(positive[optimal_mask]))
        outside_flux = float(np.nansum(positive[~optimal_mask]))
        total_flux = aperture_flux + outside_flux
        outside_flux_fraction = outside_flux / total_flux if total_flux > 0 else None
        header = hdul[2].header
        wcs = WCS(header)
        ra_obj = header.get("RA_OBJ", hdul[0].header.get("RA_OBJ"))
        dec_obj = header.get("DEC_OBJ", hdul[0].header.get("DEC_OBJ"))
        target_pixel = None
        if ra_obj is not None and dec_obj is not None:
            x, y = wcs.world_to_pixel_values(float(ra_obj), float(dec_obj))
            target_pixel = {"x_zero_based": float(x), "y_zero_based": float(y)}
        quality = np.asarray(data[names["QUALITY"]], dtype=np.int64) if "QUALITY" in names else np.zeros(flux.shape[0], dtype=np.int64)
        sector = int(header.get("SECTOR", hdul[0].header.get("SECTOR", 0)) or 0)
        camera = int(header.get("CAMERA", hdul[0].header.get("CAMERA", 0)) or 0)
        ccd = int(header.get("CCD", hdul[0].header.get("CCD", 0)) or 0)

    neighbors = []
    if gaia:
        records = gaia.get("records", [])
        try:
            wcs = WCS(header)
            for record in records:
                ra = record.get("RA_ICRS")
                dec = record.get("DE_ICRS")
                if ra is None or dec is None:
                    continue
                x, y = wcs.world_to_pixel_values(float(ra), float(dec))
                x_near, y_near = int(round(x)), int(round(y))
                inside = 0 <= y_near < optimal_mask.shape[0] and 0 <= x_near < optimal_mask.shape[1] and bool(optimal_mask[y_near, x_near])
                separation_px = (
                    float(np.hypot(x - target_pixel["x_zero_based"], y - target_pixel["y_zero_based"]))
                    if target_pixel
                    else None
                )
                try:
                    magnitude = float(record.get("Gmag"))
                except (TypeError, ValueError):
                    magnitude = None
                neighbors.append(
                    {
                        "source_id": record.get("Source"),
                        "ra_deg": float(ra),
                        "dec_deg": float(dec),
                        "g_magnitude": magnitude,
                        "x_pixel": float(x),
                        "y_pixel": float(y),
                        "separation_from_target_pixels": separation_px,
                        "nearest_pixel_in_optimal_aperture": inside,
                        "likely_target_match": bool(separation_px is not None and separation_px < 0.5),
                    }
                )
        except Exception as exc:
            neighbors.append({"audit_error": f"{type(exc).__name__}: {exc}"})

    bright_neighbors = [
        item for item in neighbors
        if item.get("nearest_pixel_in_optimal_aperture")
        and item.get("g_magnitude") is not None
        and not item.get("likely_target_match", False)
    ]
    return {
        "file": str(path.resolve()),
        "source_id": str(source_id),
        "sector": sector,
        "camera": camera,
        "ccd": ccd,
        "cadences": int(flux.shape[0]),
        "pixels_per_frame": int(flux.shape[1] * flux.shape[2]),
        "optimal_aperture_pixels": int(optimal_mask.sum()),
        "aperture_positive_flux_fraction_of_cutout": float(aperture_flux / total_flux) if total_flux > 0 else None,
        "outside_aperture_positive_flux_fraction_of_cutout": outside_flux_fraction,
        "quality_zero_cadence_fraction": float(np.mean(quality == 0)),
        "target_pixel": target_pixel,
        "gaia_query_radius_arcsec": gaia.get("radius_arcsec") if gaia else None,
        "gaia_neighbors_within_query_radius": neighbors,
        "bright_gaia_neighbors_in_optimal_aperture": bright_neighbors,
        "interpretation": "cutout/aperture screening proxy; Gaia completeness, WCS, PRF wings, and target association require human review",
    }


def run_pixel_audit(data_root: Path, source_id: str, sector: int | None = None) -> dict:
    data_root = data_root.expanduser().resolve()
    features = pd.read_csv(data_root / "features.csv", dtype={"source_id": "string"})
    rows = features[features["source_id"].astype(str) == str(source_id)]
    if rows.empty:
        raise ValueError(f"Source {source_id} is not present in features.csv")
    ra, dec = rows["ra_deg"].dropna(), rows["dec_deg"].dropna()
    if not len(ra) or not len(dec):
        raise ValueError("No finite RA_OBJ/DEC_OBJ coordinates in the light-curve headers")
    downloaded = _download_tpf(data_root, source_id, float(ra.iloc[0]), float(dec.iloc[0]), sector)
    gaia = query_gaia_vizier(
        float(ra.iloc[0]), float(dec.iloc[0]), radius_arcsec=60.0, max_rows=1000
    )
    results = [_audit_one(path, source_id, gaia) for path in downloaded]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_id": str(source_id),
        "sector_filter": sector,
        "gaia_query": gaia,
        "target_pixel_products": results,
        "review_status": "screened_by_proxy; human pixel inspection still required",
    }
    output_dir = data_root / "pixel_audits"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"TIC_{source_id}.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return {"report": str(output), "products_audited": len(results), "source_id": str(source_id)}
