"""Command line interface for the initial auditable data and ranking pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cosmic_black_swan.fetch import fetch_tess, parse_sectors
from cosmic_black_swan.features import featurize
from cosmic_black_swan.score import score_isolation_forest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cbs", description="Cosmic Black Swan TESS pipeline")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download a deterministic sample of TESS light curves from MAST")
    fetch.add_argument("--data-root", type=Path, required=True)
    fetch.add_argument("--sectors", default="1-96", help="sector list/ranges, e.g. 1-4,10,12-14")
    fetch.add_argument("--max-lightcurves", type=int, default=500, help="target total, including earlier successful downloads")
    fetch.add_argument("--per-sector-cap", type=int, default=250)
    fetch.add_argument("--seed", type=int, default=42)
    fetch.add_argument("--batch-size", type=int, default=64)
    fetch.add_argument("--pause-seconds", type=float, default=0.2)

    features = commands.add_parser("featurize", help="extract quality-aware features and fixed-length series")
    features.add_argument("--data-root", type=Path, required=True)
    features.add_argument("--append", action="store_true", help="preserve prior feature rows while processing newly downloaded batches")

    score = commands.add_parser("score", help="fit and apply the initial Isolation Forest ranking")
    score.add_argument("--data-root", type=Path, required=True)
    score.add_argument("--contamination", type=float, default=0.02)
    score.add_argument("--seed", type=int, default=42)

    transformer = commands.add_parser("train-transformer", help="train masked-patch Transformer on source-disjoint stars")
    transformer.add_argument("--data-root", type=Path, required=True)
    transformer.add_argument("--epochs", type=int, default=20)
    transformer.add_argument("--batch-size", type=int, default=64)
    transformer.add_argument("--learning-rate", type=float, default=3e-4)
    transformer.add_argument("--mask-fraction", type=float, default=0.15)
    transformer.add_argument("--seed", type=int, default=42)

    xgb = commands.add_parser("train-xgboost", help="train a source-disjoint catalog-labeled class model")
    xgb.add_argument("--data-root", type=Path, required=True)
    xgb.add_argument("--labels", type=Path, required=True, help="CSV with source_id,class_label and optional evidence_level")
    xgb.add_argument("--seed", type=int, default=42)
    xgb.add_argument("--minimum-evidence", choices=["well_supported", "single_catalog", "tentative"], default="single_catalog")
    xgb.add_argument("--minimum-gaia-score", type=float, default=0.8)

    simulate = commands.add_parser("simulate", help="generate prior-predictive physical simulations")
    simulate.add_argument("--data-root", type=Path, required=True)
    simulate.add_argument("--family", choices=["binary", "white_dwarf", "zeeman"], required=True)
    simulate.add_argument("--parameter-draws", type=int, default=100_000)
    simulate.add_argument("--noise-realizations", type=int, default=1)
    simulate.add_argument("--sequence-length", type=int, default=1297)
    simulate.add_argument("--chunk-size", type=int, default=512)
    simulate.add_argument("--seed", type=int, default=42)

    infer = commands.add_parser("infer-physics", help="run NumPyro NUTS for a real/synthetic modality-specific CSV")
    infer.add_argument("--data-root", type=Path, required=True)
    infer.add_argument("--family", choices=["binary", "white_dwarf", "zeeman"], required=True)
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--warmup", type=int, default=1000)
    infer.add_argument("--samples", type=int, default=1500)
    infer.add_argument("--chains", type=int, default=4)
    infer.add_argument("--field-max-gauss", type=float, default=20_000.0)
    infer.add_argument("--seed", type=int, default=42)

    flow = commands.add_parser("train-flow", help="train/evaluate a conditional RealNVP on supported synthetic families")
    flow.add_argument("--simulation-dir", type=Path, required=True)
    flow.add_argument("--epochs", type=int, default=60)
    flow.add_argument("--batch-size", type=int, default=512)
    flow.add_argument("--learning-rate", type=float, default=1e-3)
    flow.add_argument("--eval-sources", type=int, default=1000)
    flow.add_argument("--posterior-samples", type=int, default=256)
    flow.add_argument("--seed", type=int, default=42)

    flow_infer = commands.add_parser("infer-flow", help="draw a synthetic-input posterior from a trained RealNVP")
    flow_infer.add_argument("--model", type=Path, required=True)
    flow_infer.add_argument("--observation", type=Path, required=True, help="NumPy .npy vector in the simulator's input representation")
    flow_infer.add_argument("--output", type=Path, required=True)
    flow_infer.add_argument("--samples", type=int, default=5000)
    flow_infer.add_argument("--seed", type=int, default=42)

    injections = commands.add_parser("injection-recovery", help="measure synthetic recovery by sector/camera/CCD")
    injections.add_argument("--data-root", type=Path, required=True)
    injections.add_argument("--sample-size", type=int, default=2000)
    injections.add_argument("--amplitudes-sigma", default="1,2,4,8")
    injections.add_argument("--seed", type=int, default=42)

    planner = commands.add_parser("plan-observations", help="rank observing actions by posterior-particle EIG")
    planner.add_argument("--particles", type=Path, required=True, help="NumPyro posterior NPZ or particle CSV")
    planner.add_argument("--actions", type=Path, required=True, help="CSV of duration_days,cadence_days,photometric_noise")
    planner.add_argument("--output", type=Path, required=True)
    planner.add_argument("--predictive-draws", type=int, default=128)
    planner.add_argument("--seed", type=int, default=42)

    conformal = commands.add_parser("conformal-screen", help="rank held-out sources by field-relative conformal tail score")
    conformal.add_argument("--data-root", type=Path, required=True)
    conformal.add_argument("--seed", type=int, default=42)

    dossier = commands.add_parser("dossier", help="write a candidate dossier with SIMBAD/VizieR provenance")
    dossier.add_argument("--data-root", type=Path, required=True)
    dossier.add_argument("--source-id", required=True)
    dossier.add_argument("--with-llm", action="store_true", help="enable Gemini function calling; requires GEMINI_API_KEY")
    dossier.add_argument("--llm-model", default="gemini-3.8-flash")
    dossier.add_argument("--radius-arcsec", type=float, default=5.0)

    pixel = commands.add_parser("pixel-audit", help="download target-pixel files and screen aperture/neighbors")
    pixel.add_argument("--data-root", type=Path, required=True)
    pixel.add_argument("--source-id", required=True)
    pixel.add_argument("--sector", type=int)

    dossier_eval = commands.add_parser("evaluate-dossiers", help="score citation recall and human-reviewed factual support")
    dossier_eval.add_argument("--dossiers-dir", type=Path, required=True)
    dossier_eval.add_argument("--annotations", type=Path, required=True)
    dossier_eval.add_argument("--output", type=Path, required=True)

    catalog_labels = commands.add_parser("catalog-labels", help="cross-match Gaia variability classes and TESS-EB labels")
    catalog_labels.add_argument("--data-root", type=Path, required=True)
    catalog_labels.add_argument("--match-radius-arcsec", type=float, default=2.0)
    catalog_labels.add_argument("--minimum-gaia-score", type=float, default=0.8)

    drive_backup = commands.add_parser("drive-backup", help="shard and upload a full run snapshot to private Google Drive")
    drive_backup.add_argument("--data-root", type=Path, required=True)
    drive_backup.add_argument("--shard-size-mb", type=int, default=512)
    drive_backup.add_argument("--folder-name", default="Cosmic Black Swan")

    drive_restore = commands.add_parser("drive-restore", help="restore a Drive snapshot returned by drive-backup")
    drive_restore.add_argument("--snapshot-id", required=True)
    drive_restore.add_argument("--destination", type=Path, required=True)
    drive_restore.add_argument("--folder-name", default="Cosmic Black Swan")

    prune = commands.add_parser("prune-raw", help="remove feature-processed raw FITS after a verified Drive backup")
    prune.add_argument("--data-root", type=Path, required=True)
    prune.add_argument("--snapshot-id", required=True, help="snapshot ID returned by cbs drive-backup")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "fetch":
        if args.max_lightcurves < 1 or args.per_sector_cap < 1 or args.batch_size < 1:
            raise SystemExit("max-lightcurves, per-sector-cap, and batch-size must be positive")
        result = fetch_tess(
            data_root=args.data_root,
            sectors=parse_sectors(args.sectors),
            max_lightcurves=args.max_lightcurves,
            per_sector_cap=args.per_sector_cap,
            seed=args.seed,
            batch_size=args.batch_size,
            pause_seconds=args.pause_seconds,
        )
    elif args.command == "featurize":
        result = featurize(args.data_root, append=args.append)
    elif args.command == "train-transformer":
        from cosmic_black_swan.transformer import train_transformer

        result = train_transformer(
            args.data_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            mask_fraction=args.mask_fraction,
            seed=args.seed,
        )
    elif args.command == "train-xgboost":
        from cosmic_black_swan.classifier import train_xgboost

        result = train_xgboost(
            args.data_root,
            args.labels,
            seed=args.seed,
            minimum_evidence=args.minimum_evidence,
            minimum_gaia_score=args.minimum_gaia_score,
        )
    elif args.command == "simulate":
        from cosmic_black_swan.simulate import simulate_prior_predictive

        result = simulate_prior_predictive(
            args.data_root / "simulations",
            args.family,
            parameter_draws=args.parameter_draws,
            noise_realizations=args.noise_realizations,
            sequence_length=args.sequence_length,
            chunk_size=args.chunk_size,
            seed=args.seed,
        )
    elif args.command == "infer-physics":
        from cosmic_black_swan.inference import run_numpyro_nuts

        result = run_numpyro_nuts(
            args.family,
            args.input,
            args.data_root / "physics_posteriors",
            warmup=args.warmup,
            samples=args.samples,
            chains=args.chains,
            field_max_gauss=args.field_max_gauss,
            seed=args.seed,
        )
    elif args.command == "train-flow":
        from cosmic_black_swan.flows import train_conditional_flow

        result = train_conditional_flow(
            args.simulation_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            eval_sources=args.eval_sources,
            posterior_samples=args.posterior_samples,
            seed=args.seed,
        )
    elif args.command == "infer-flow":
        from cosmic_black_swan.flows import sample_flow_posterior

        result = sample_flow_posterior(args.model, args.observation, args.output, samples=args.samples, seed=args.seed)
    elif args.command == "injection-recovery":
        from cosmic_black_swan.injections import injection_recovery

        amplitudes = tuple(float(value) for value in args.amplitudes_sigma.split(",") if value.strip())
        result = injection_recovery(
            args.data_root,
            sample_size=args.sample_size,
            amplitudes_sigma=amplitudes,
            seed=args.seed,
        )
    elif args.command == "plan-observations":
        from cosmic_black_swan.planner import plan_from_files

        result = plan_from_files(
            args.particles,
            args.actions,
            args.output,
            predictive_draws=args.predictive_draws,
            seed=args.seed,
        )
    elif args.command == "conformal-screen":
        from cosmic_black_swan.conformal import run_conformal_screen

        result = run_conformal_screen(args.data_root, seed=args.seed)
    elif args.command == "dossier":
        from cosmic_black_swan.dossier import build_dossier

        result = build_dossier(
            args.data_root,
            args.source_id,
            with_llm=args.with_llm,
            llm_model=args.llm_model,
            radius_arcsec=args.radius_arcsec,
        )
    elif args.command == "pixel-audit":
        from cosmic_black_swan.pixel_audit import run_pixel_audit

        result = run_pixel_audit(args.data_root, args.source_id, sector=args.sector)
    elif args.command == "evaluate-dossiers":
        from cosmic_black_swan.dossier_eval import evaluate_dossiers

        result = evaluate_dossiers(args.dossiers_dir, args.annotations, args.output)
    elif args.command == "catalog-labels":
        from cosmic_black_swan.catalog_labels import build_catalog_labels

        result = build_catalog_labels(
            args.data_root,
            match_radius_arcsec=args.match_radius_arcsec,
            minimum_gaia_score=args.minimum_gaia_score,
        )
    elif args.command == "drive-backup":
        from cosmic_black_swan.cloud_drive import backup_to_google_drive

        result = backup_to_google_drive(args.data_root, shard_size_mb=args.shard_size_mb, folder_name=args.folder_name)
    elif args.command == "drive-restore":
        from cosmic_black_swan.cloud_drive import restore_from_google_drive

        result = restore_from_google_drive(args.snapshot_id, args.destination, folder_name=args.folder_name)
    elif args.command == "prune-raw":
        from cosmic_black_swan.storage import prune_archived_lightcurves

        result = prune_archived_lightcurves(args.data_root, args.snapshot_id)
    else:
        result = score_isolation_forest(args.data_root, contamination=args.contamination, seed=args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
