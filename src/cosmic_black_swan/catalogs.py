"""Traceable live SIMBAD and Gaia DR3 via VizieR queries."""
from __future__ import annotations

import csv
import io
import time
from datetime import datetime, timezone

import numpy as np


def _plain(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "isoformat"):
        return value.isoformat()
    try:
        if bool(np.ma.is_masked(value)):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return value.item()
    except (AttributeError, ValueError):
        return str(value)


def _rows(table, limit: int = 20) -> list[dict]:
    if table is None:
        return []
    return [{str(name): _plain(row[name]) for name in table.colnames} for row in table[:limit]]


def _parse_asu_tsv(text: str, limit: int = 20) -> list[dict]:
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    parsed = []
    for line in lines:
        try:
            cells = next(csv.reader([line], delimiter="\t"))
        except Exception:
            cells = line.split()
        parsed.append([cell.strip() for cell in cells])
    header_index = next((i for i, cells in enumerate(parsed) if any(cell.lower() == "source" for cell in cells)), None)
    if header_index is None:
        return []
    header = parsed[header_index]
    records = []
    for cells in parsed[header_index + 1:]:
        if not cells or all(not cell or set(cell) <= {"-", " "} for cell in cells):
            continue
        if len(cells) != len(header):
            continue
        records.append({key: value for key, value in zip(header, cells)})
    return records[:limit]


def query_simbad(source_id: str, ra_deg: float | None = None, dec_deg: float | None = None) -> dict:
    """Make a live 5 arcsec SIMBAD coordinate query at the Harvard mirror."""
    evidence_id = f"SIMBAD:{source_id}"
    base = {
        "evidence_id": evidence_id,
        "catalog": "SIMBAD",
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
        "query": f"TIC {source_id}",
        "query_method": "live 5 arcsec coordinate cone",
        "mirror": "simbad.harvard.edu",
    }
    if ra_deg is None or dec_deg is None or not np.isfinite([ra_deg, dec_deg]).all():
        return {**base, "status": "query_failed", "error": "No finite candidate coordinates were available."}
    try:
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astroquery.simbad import Simbad
        simbad = Simbad()
        simbad.server = "simbad.harvard.edu"
        simbad.timeout = 20
        coord = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
        result = simbad.query_region(coord, radius=5.0 * u.arcsec)
        return {
            **base,
            "status": "query_succeeded",
            "center_icrs_deg": {"ra": float(ra_deg), "dec": float(dec_deg)},
            "record_count_returned": 0 if result is None else int(len(result)),
            "records": _rows(result),
            "source_url": "https://simbad.harvard.edu/simbad/sim-script",
        }
    except Exception as exc:
        return {**base, "status": "query_failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"}


def query_gaia_vizier(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 5.0,
    max_rows: int = 5,
) -> dict:
    """Query VizieR's live Gaia DR3 ASU TSV endpoint; retry once after a timeout."""
    import requests
    if not -90.0 <= float(dec_deg) <= 90.0 or not 0.0 <= float(ra_deg) < 360.0:
        raise ValueError("Coordinates must be ICRS degrees")
    if not 0.1 <= float(radius_arcsec) <= 60.0:
        raise ValueError("For this catalog query, radius_arcsec must be within 0.1 to 60 arcsec")
    if not 1 <= int(max_rows) <= 1000:
        raise ValueError("max_rows must be between 1 and 1000")
    evidence_id = f"VIZIER-GAIA-DR3:{ra_deg:.6f}:{dec_deg:.6f}"
    queried = datetime.now(timezone.utc).isoformat()
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    params = {
        "-source": "I/355/gaiadr3",
        "-c.ra": f"{float(ra_deg):.8f}",
        "-c.dec": f"{float(dec_deg):.8f}",
        "-c.rs": f"{float(radius_arcsec):g}",
        "-out": "Source,RA_ICRS,DE_ICRS,Gmag",
        "-out.max": str(int(max_rows)),
    }
    errors = []
    for timeout in ((8, 30), (8, 60)):
        started = time.time()
        try:
            response = requests.get(
                url,
                params=params,
                headers={"User-Agent": "CosmicSwanLiveCatalogCheck/1.0"},
                timeout=timeout,
            )
            response.raise_for_status()
            text = response.text
            if "Source" not in text or "gaiadr3" not in text.lower() or "<html" in text[:500].lower():
                raise RuntimeError(f"Unexpected VizieR TSV response (HTTP {response.status_code}, {len(text)} characters)")
            records = _parse_asu_tsv(text, limit=int(max_rows))
            return {
                "evidence_id": evidence_id,
                "catalog": "VizieR I/355/gaiadr3 (Gaia DR3)",
                "status": "query_succeeded",
                "queried_at_utc": queried,
                "query_method": "live VizieR ASU TSV cone search",
                "mirror": "vizier.cfa.harvard.edu",
                "endpoint": "/viz-bin/asu-tsv",
                "center_icrs_deg": {"ra": float(ra_deg), "dec": float(dec_deg)},
                "radius_arcsec": float(radius_arcsec),
                "http_status": int(response.status_code),
                "record_count_returned": len(records),
                "records": records,
                "raw_response_preview": text[:1800],
                "source_url": response.url,
                "attempt_errors_before_success": errors,
                "seconds": round(time.time() - started, 2),
            }
        except Exception as exc:
            errors.append({"error": f"{type(exc).__name__}: {str(exc)[:350]}", "timeout_seconds": timeout[1]})
    return {
        "evidence_id": evidence_id,
        "catalog": "VizieR I/355/gaiadr3 (Gaia DR3)",
        "status": "query_failed",
        "queried_at_utc": queried,
        "query_method": "live VizieR ASU TSV cone search",
        "mirror": "vizier.cfa.harvard.edu",
        "center_icrs_deg": {"ra": float(ra_deg), "dec": float(dec_deg)},
        "radius_arcsec": float(radius_arcsec),
        "record_count_returned": None,
        "records": [],
        "attempt_errors": errors,
        "interpretation": "The live service request timed out or errored; this is not a zero-match result.",
        "source_url": url,
    }


def query_catalogs(source_id: str, ra_deg: float | None, dec_deg: float | None, radius_arcsec: float = 5.0) -> list[dict]:
    evidence = [query_simbad(source_id, ra_deg, dec_deg)]
    if ra_deg is not None and dec_deg is not None and np.isfinite([ra_deg, dec_deg]).all():
        evidence.append(query_gaia_vizier(float(ra_deg), float(dec_deg), radius_arcsec))
    return evidence
