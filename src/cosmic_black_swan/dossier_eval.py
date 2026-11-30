"""Evaluate traceable dossier evidence coverage and human-annotated claim support."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _split_ids(value) -> set[str]:
    if pd.isna(value) or not str(value).strip():
        return set()
    return {item.strip() for item in str(value).split(";") if item.strip()}


def evaluate_dossiers(dossiers_dir: Path, annotations_path: Path, output_path: Path) -> dict:
    """Annotations require source_id, required_evidence_ids, reviewed_claims, supported_claims.

    Exact citation-ID validity can be checked automatically. Whether cited evidence actually
    entails a sentence requires a human annotation; the code keeps those measures separate.
    """
    dossiers_dir = dossiers_dir.expanduser().resolve()
    annotations = pd.read_csv(annotations_path, dtype={"source_id": "string"})
    required_columns = {"source_id", "required_evidence_ids", "reviewed_claims", "supported_claims"}
    if not required_columns.issubset(annotations.columns):
        raise ValueError(f"Annotation CSV must contain {sorted(required_columns)}")
    results = []
    for annotation in annotations.itertuples(index=False):
        source_id = str(annotation.source_id)
        path = dossiers_dir / f"TIC_{source_id}.json"
        if not path.exists():
            results.append({"source_id": source_id, "dossier_found": False})
            continue
        dossier = json.loads(path.read_text(encoding="utf-8"))
        retrieved_ids = {item.get("evidence_id") for item in dossier.get("catalog_queries", []) if item.get("evidence_id")}
        required_ids = _split_ids(annotation.required_evidence_ids)
        recall = len(required_ids & retrieved_ids) / len(required_ids) if required_ids else None
        narrative = (dossier.get("llm") or {}).get("narrative") or {}
        claims = narrative.get("claims", []) if isinstance(narrative, dict) else []
        citation_validity = sum(bool(claim.get("citation_ids_valid")) for claim in claims) / len(claims) if claims else None
        reviewed = int(annotation.reviewed_claims) if pd.notna(annotation.reviewed_claims) else 0
        supported = int(annotation.supported_claims) if pd.notna(annotation.supported_claims) else 0
        results.append(
            {
                "source_id": source_id,
                "dossier_found": True,
                "catalog_evidence_recall": recall,
                "claim_citation_id_validity": citation_validity,
                "human_reviewed_claims": reviewed,
                "human_supported_claims": supported,
                "human_claim_faithfulness": supported / reviewed if reviewed else None,
                "human_unsupported_claim_rate": 1.0 - supported / reviewed if reviewed else None,
            }
        )
    result_frame = pd.DataFrame(results)
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(output_path, index=False)
    summary = {
        "dossiers_evaluated": int(result_frame["dossier_found"].sum()) if "dossier_found" in result_frame else 0,
        "mean_catalog_evidence_recall": float(result_frame["catalog_evidence_recall"].dropna().mean()) if "catalog_evidence_recall" in result_frame and result_frame["catalog_evidence_recall"].notna().any() else None,
        "mean_citation_id_validity": float(result_frame["claim_citation_id_validity"].dropna().mean()) if "claim_citation_id_validity" in result_frame and result_frame["claim_citation_id_validity"].notna().any() else None,
        "mean_human_claim_faithfulness": float(result_frame["human_claim_faithfulness"].dropna().mean()) if "human_claim_faithfulness" in result_frame and result_frame["human_claim_faithfulness"].notna().any() else None,
        "output": str(output_path),
        "semantic_faithfulness_note": "citation-ID validity is mechanical; semantic faithfulness is reported only from human-reviewed claim annotations",
    }
    output_path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
