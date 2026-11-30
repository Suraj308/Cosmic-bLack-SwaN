# Cosmic Black Swan

An evidence-first research prototype for ranking unusual NASA TESS light curves and investigating selected candidates. A high score means “inspect this”; it does not mean discovery, novelty, a calibrated probability, or new physics.

## Evidence status against the résumé items

| Résumé item | Evidence collected | Limits to state with the result |
| --- | --- | --- |
| 20K+ NASA TESS light curves and Isolation Forest | A saved checkpoint contains 20,000 observation/product rows and 16,450 unique numeric TICs; Isolation Forest scoring was run on the 20K set. | 20K is the observation/product count, not 20K unique stars. |
| XGBoost, conformal FDR and masked Transformer | The XGBoost evidence used 375 labeled sources (281 train, 94 held out; accuracy 0.660, macro-F1 0.243). Transformer scoring covered 4,035 observations / 3,670 sources; Spearman correlation with relative RMS was -0.082. Day 12 implemented split-conformal p-values plus BY. Day 17 measured FDR and power sensitivity across prespecified random family sizes. | XGBoost macro-F1 shows weak class performance; Transformer results are a scoring check, not a validated anomaly-recovery result. Day 12's full 500-hypothesis power was 0.4% at q=0.10. Day 17 found 11.82% power at size 50, q=0.10, under a controlled synthetic mixture; this does not justify score-based post-selection or claim real-catalog FDR. |
| Bayesian binary / white-dwarf / Zeeman models, NUTS, normalizing flows and simulations | The Kaggle simulator ran 100,000 prior draws per family (300,000 total). Day 15's white-dwarf flow achieved 91.36% empirical 90% interval coverage against a same-simulator numerical reference. Day 16's conformalized flow intervals reached 89.33–90.61% coverage across binary and Zeeman parameters on held-out synthetic data. | Row 87483 remains unresolved. Day 16 intervals are marginally calibrated on synthetic test groups and wider than raw intervals; neither the models nor their coverage are validated on real stars. |
| EIG planning, detector sensitivity mapping, SIMBAD/VizieR dossiers and LLM tools | A synthetic EIG comparison scored 0.05645 nats vs 0.01889 for random. Day 14 tested 58,720 injections on 3,670 held-out backgrounds across 660 sector/camera/CCD locations. One live dossier captured SIMBAD, VizieR and two Gemini claims with evidence IDs; an assistant evidence audit supported both claims against their saved query records. Day 18 downloaded target-pixel files for TIC 11521787 in sectors 8 and 9. | 88% of fine detector bins have fewer than 10 tests; mapping is feature-sequence based, not pixel-level. EIG is one synthetic comparison. Dossier review covered one target and two claims; independent human review remains outstanding. The first Day 18 pixel metrics used the wrong TESS aperture bit and are preliminary. The corrected bit-2 audit processed two sectors successfully, but Gaia TAP was under maintenance and the VizieR response could not be parsed; the empty neighbor table is not a Gaia non-detection. See `evidence/day18-gaia-retry/DAY18_REVIEW.md`. |

The repository now includes executed Kaggle experiments as well as the source package. Treat the saved run outputs as the authority for each reported metric, and preserve their configuration, data counts and interpretation limits with the project.

### Day 14 detector sensitivity map — completed

**Cosmic Swan Finale 8** completed the full 58,720-injection run in 234 seconds. The saved results include 10,560 sector/camera/CCD/family/amplitude bins, raw injection rows, a report, plots and summary JSON under `evidence/day14-detector-blindspot/kaggle-output/`. The per-sector bins are sparse, so a pooled camera/CCD table was also derived from the same raw rows. These are synthetic feature-sequence results; they do not represent a full pixel-level detector simulation.

The two Gemini claims in the existing one-target dossier have now been checked against the saved SIMBAD and Gaia DR3 responses; the review counts and audit note are in `evidence/day11-live-candidate-dossiers/`. This was an assistant evidence audit, not independent human validation. No new Gemini request or Kaggle run was needed. The Day 18 pixel audit has now run with the corrected aperture bit; its Gaia cross-match remains unresolved due to upstream service/response issues.

## Data units and sources

- **Source:** one TIC identifier. Count unique `source_id` values separately.
- **Observation:** one source/product/sector light curve. Repeated sectors are repeated observations, not new stars.
- **Candidate:** a source promoted for human investigation after ranking and artifact review.
- **Segment:** the selected contiguous valid run used to build a fixed-length sequence. The pipeline avoids interpolating over long gaps.

Light-curve products are discovered through NASA MAST's TESS collection and saved with product URI, filename, sector, local path, status and source ID in `manifest.csv`. The downloader samples deterministically within a requested sector range, resumes from completed manifest entries, and keeps failed products visible. It does not guarantee the requested number will exist or fit in a session. MAST references: [TESS-SPOC products](https://archive.stsci.edu/hlsp/tess-spoc), [TESS bulk downloads](https://archive.stsci.edu/tess/bulk_downloads.html), and [Astroquery MAST observations](https://astroquery.readthedocs.io/en/latest/mast/mast_obsquery.html).

Catalog-label generation uses Gaia DR3 variability classes through CDS XMatch and the MAST TESS Eclipsing Binaries catalog. Unmatched sources stay unlabeled. Label evidence is graded; absence of a catalog match is never treated as a confirmed normal class. A catalog cross-match is useful for training/evaluation but is not independent astrophysical confirmation.

## Run locally

Python 3.10 or newer is required. Base setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Install optional dependencies only for the stages you intend to run:

```powershell
python -m pip install -e ".[deep,boost,physics,cloud,investigator]"
```

`deep` provides PyTorch, `boost` XGBoost, `physics` NumPyro/JAX, `cloud` Google Drive checkpoint support, and `investigator` Gemini API support.

## Kaggle quick start

Use the included notebook at `notebooks/Cosmic_Black_Swan_Kaggle.ipynb` as the starting point.

1. Create a private Kaggle Dataset containing the source ZIP, then attach it as a notebook input. Create a Kaggle notebook with Internet enabled for MAST/CDS catalog access; select a GPU for Transformer training. Kaggle currently documents 20 GB of saved `/kaggle/working` output and finite session runtime, so keep active data in `/kaggle/working/cbs-data` and checkpoint after meaningful stages. See [Kaggle notebook technical specifications](https://www.kaggle.com/docs/notebooks).
2. Run the notebook setup cell to locate/extract the project ZIP and install the package.
3. Run the 300-file pilot first. Review the FITS manifest, feature summaries and top-ranked light curves before scaling up.
4. Enable Drive checkpoints only after completing the OAuth setup below. Store credentials as Kaggle Secrets; never put them in the input Dataset, notebook source, or Git.
5. Scale in resumable batches. Use the resulting manifest to report the achieved count, not the CLI target.

The user's 400 GB Google Drive is separate storage; Kaggle does not automatically mount it. This package uses the Google Drive API to upload and restore checksummed tar shards. Shards are content-addressed so identical shards can be reused across snapshots. Snapshots are complete indexes of the current data tree, and changed files consume additional Drive space. For a corpus too large to keep in Kaggle's local disk, process batches, back up each batch, then use `cbs prune-raw` to remove only feature-processed light-curve FITS. The source FITS remain in the Drive snapshot; `features.csv`, `series.npy`, manifests, and scores remain on the active data tree.

### Optional Google Drive OAuth setup

The Google One/Gemini consumer subscription is not itself a Drive API credential or a Gemini API key. Drive checkpointing needs Google OAuth; Gemini tool calling separately needs a Gemini API key and applicable API billing/quota. See Google's [Gemini API key guide](https://ai.google.dev/gemini-api/docs/api-key) and [billing guide](https://ai.google.dev/gemini-api/docs/billing/).

To enable Drive snapshots:

1. In Google Cloud Console, create/select a project and enable the Google Drive API.
2. Configure the OAuth consent screen and add your Google account as a test user if the app remains in testing.
3. Create an OAuth client ID of type **Desktop app** and download its client JSON to your own computer.
4. Install `google-auth-oauthlib` locally, then create a user token. Keep both JSON files outside this repository:

   ```powershell
   python -m pip install google-auth-oauthlib
   python scripts/make_drive_token.py --client-secrets "C:\private\client_secret.json" --output "C:\private\cbs_drive_token.json"
   ```

5. Add a Kaggle Secret named `GOOGLE_DRIVE_OAUTH_TOKEN_JSON`, with the full contents of `cbs_drive_token.json` as its value. Enable that secret for the notebook. Optionally add `GOOGLE_DRIVE_FOLDER_ID`; otherwise the client creates/finds an app-owned `Cosmic Black Swan` folder.
6. In the notebook, load the secret into the environment with `kaggle_secrets.UserSecretsClient`. Then run `cbs drive-backup --data-root /kaggle/working/cbs-data` and save the returned `snapshot_id`. Restore with `cbs drive-restore --snapshot-id <snapshot_id> --destination /kaggle/working/cbs-data`.

The API scope is `drive.file`. The token file grants access to files created by this app; protect and revoke it like a password. A Google Drive secret is not needed to run the local pilot.

For Gemini, create a key for the Gemini API separately, add it to Kaggle Secrets as `GEMINI_API_KEY`, enable it only for the notebook, and pass `--with-llm` to `cbs dossier`. Gemini responses are draft notes with citation IDs; a human still reviews claim support. The default model ID is `gemini-3.8-flash` at the time this package was assembled; model availability can change, so pass `--llm-model` if Google changes the endpoint. Reference: [Gemini API models](https://ai.google.dev/gemini-api/docs/models).

## Staged execution

Set a data root for commands. On Kaggle, use `/kaggle/working/cbs-data`.

### Stage A — Pilot and provenance

```bash
cbs fetch --data-root /kaggle/working/cbs-data --sectors 1-10 --max-lightcurves 300 --per-sector-cap 100
cbs featurize --data-root /kaggle/working/cbs-data
cbs score --data-root /kaggle/working/cbs-data --contamination 0.02
```

Inspect `manifest.csv`, `features.csv`, `scores/isolation_forest.csv`, sample raw curves and missing-data behavior. Then repeat `fetch` with larger cumulative targets until the *achieved usable product count* and unique TIC count meet your chosen resume wording. Example: `--max-lightcurves 20000` requests a cumulative total of 20,000 successful products; it does not claim 20,000 unique stars. Keep failures and exclusions visible; never report the requested count as the achieved count.

The event-shape feature revision adds positive/negative excursion occupancy, excess area, longest run, and event counts at 2- and 4-sigma thresholds, plus maximum upward/downward steps. These are measured on the same fixed-length sequence for real and injected curves. They are intended to improve morphology sensitivity; only a rerun of the held-out injection benchmark can establish whether recovery actually improves.

For each batch, increase `--max-lightcurves` cumulatively (for example 2,000, then 4,000, then 6,000). The first backup is the recoverable source archive. Pruning verifies a matching Drive receipt and file hashes, removes only raw FITS with matching processed feature rows, and leaves feature failures or unverified files untouched. The second backup records the pruned resumable data tree.

```bash
cbs fetch --data-root /kaggle/working/cbs-data --sectors 1-96 --max-lightcurves 2000
cbs featurize --data-root /kaggle/working/cbs-data --append
cbs score --data-root /kaggle/working/cbs-data
cbs drive-backup --data-root /kaggle/working/cbs-data
# Copy snapshot_id from the successful backup output:
cbs prune-raw --data-root /kaggle/working/cbs-data --snapshot-id <snapshot_id>
cbs drive-backup --data-root /kaggle/working/cbs-data
```

After restarting Kaggle, restore the latest **post-prune** snapshot to `/kaggle/working/cbs-data`, then continue with a higher cumulative fetch target. Keep earlier **pre-prune** snapshot IDs if you need the original raw light curves later. Never prune before a successful backup; the command refuses without a matching local Drive receipt.

### Stage B — Labels and supervised baseline

```bash
cbs catalog-labels --data-root /kaggle/working/cbs-data --match-radius-arcsec 2
cbs train-xgboost --data-root /kaggle/working/cbs-data --labels /kaggle/working/cbs-data/labels.csv --minimum-evidence single_catalog
```

`catalog-labels` writes evidence levels and query provenance. Before fitting, inspect label balance, cross-match ambiguity and the chosen evidence threshold. The XGBoost split is grouped by source. Report macro-F1, per-class precision/recall, confusion matrix and the split; do not score it against labels used to train it.

### Stage C — Self-supervised representation and candidate screening

```bash
cbs train-transformer --data-root /kaggle/working/cbs-data --epochs 20
cbs conformal-screen --data-root /kaggle/working/cbs-data
cbs injection-recovery --data-root /kaggle/working/cbs-data --sample-size 2000 --amplitudes-sigma 1,2,4,8
```

The Transformer scores held-out sources using masked-patch reconstruction residuals. Its run report includes a Spearman audit against raw relative RMS because noise-dominated curves can receive large reconstruction errors. The fixed-length preprocessing averages samples into bins over the longest continuous segment; validate short-event recovery with injections at the actual cadence.

The conformal command uses one earliest-sector observation per source, then makes source-disjoint training, calibration and test partitions. Calibration comes from a random sample of the same field, which may contain anomalies; its tail values are for relative triage only. They are not nominal-star p-values and are not passed to Benjamini-Hochberg as an FDR claim. The discrete p-value floor is recorded in `conformal_run.json`.

The separate Day 12 benchmark, run in the Kaggle notebook **Cosmic Swan Finale 5**, evaluates split-conformal upper-tail p-values with Benjamini–Yekutieli (BY) correction on repeated catalogs containing 10% controlled synthetic injections into held-out TESS backgrounds. On 20,000 observations (16,450 unique numeric TICs after selecting one row per source), 100 catalogs of 500 hypotheses produced empirical mean FDP/FDR of 0 at q=0.05 with 0% injection power, and 0.0018 at q=0.10 (bootstrap 95% interval 0 to 0.0055) with 0.4% injection power. The score ranking separated injected from unmodified backgrounds well (AUC about 0.80–1.00 across the tested families and amplitudes), but BY selected only a small fraction of strong periodic injections. Day 17 reanalyzed the saved p-values using random, stratified subcatalogs with prespecified family sizes. At q=0.10, the 50-hypothesis families had 2.32% mean FDR (cluster-bootstrap 95% interval 1.55–3.16%) and 11.82% mean injection power, versus 0.18% mean FDR and 0.40% power for the original 500-hypothesis family. These sensitivity results apply only when family size is fixed before inspecting p-values; they do not justify selecting the top-scoring 50 from a larger family. This is evidence that the conformal/BY procedure was implemented and exercised on controlled synthetic data; it is not a measured FDR for real astrophysical discoveries or the full TESS catalog. Day 12 artifacts are under `evidence/day12-conformal-fdr-benchmark/`; Day 17's run log and parsed metrics are under `evidence/day17-fdr-catalog-size-audit/`.

In review queues show Isolation Forest, Transformer, catalog classifier, field-tail rank, injection-sensitivity context, and pixel-audit status as separate fields. Quality and detector fields are retained for review but excluded from the Isolation Forest and XGBoost features. Event-shape features are morphology summaries, not an event classifier. The injection map describes only tested templates and sampled sector/camera/CCD backgrounds; it is not a complete automatic artifact veto or full instrument blind-spot survey.

### Stage D — Physics simulators and inference

```bash
cbs simulate --data-root /kaggle/working/cbs-data --family binary --parameter-draws 100000 --noise-realizations 1
cbs train-flow --simulation-dir /kaggle/working/cbs-data/simulations/binary --epochs 60
```

The default binary simulation has a 27-day baseline and 1,297 samples, approximately 30-minute cadence. `simulation_metadata.json` reports eclipse-width, baseline-coverage and period-sampling diagnostics; unresolved events remain part of the declared prior and should not be mistaken for informative recovery. The simulator records **unique parameter draws** and **noise realizations per draw** separately. The flow's held-out coverage report is synthetic validation under the declared priors, not proof of correct real-star inference.

The binary and Zeeman flow inputs are the simulator's raw relative-flux or normalized-spectrum arrays. They are not connected to `series.npy`, which contains 512-point robust-standardized TESS segments. `infer-flow` should therefore be used only with observations generated and represented by the same simulator. A real-data bridge and real-star coverage test are not implemented. The package CLI's `cbs train-flow` currently covers binary and Zeeman families. The separate Day 15 notebook `Cosmic_Swan_Day15_White_Dwarf_Flow.ipynb` now trains a one-dimensional conditional affine normalizing flow for white-dwarf mass from radius and radius uncertainty, reusing the saved 100,000 Day 7 simulations; its outputs are preserved in `evidence/day15-white-dwarf-flow/`. Run separate NUTS analyses for binary photometry, independently measured white-dwarf radii, and spectra. Example NUTS inputs:

The original Day 7 flow run was undercovered, and its binary validation NLL rose sharply by epoch 20. The Day 13 refit reused the saved binary and Zeeman simulations, trained with an 80/10/10 parameter-draw split, stopped on validation NLL, and evaluated coverage on untouched test groups. Coverage improved on all 13 parameters, but every 90% point estimate remained below nominal and 8 Wilson intervals excluded 90%. The complete downloaded Day 13 Kaggle output is preserved under `evidence/day13-flow-recovery/kaggle-output/`, including both `.pt` model checkpoints, per-family run metadata, the untouched-test coverage CSV, summary, report and NLL plot. The exact `flows.py` used by the Kaggle run is preserved under `evidence/day13-flow-recovery/kaggle-source/` and its SHA256 matches the packaged source file. Day 15's white-dwarf flow achieved 91.36% empirical coverage for nominal 90% intervals on 10,000 untouched synthetic draws, with a group-bootstrap 95% interval of 90.79–91.88%; its median interval width was 98.14% of the numerical-grid reference. This is slightly conservative and remains validation under the simulator, not on real stars. The saved Kaggle output and detailed interpretation are in `evidence/day15-white-dwarf-flow/`.

The Day 16 follow-up reused the same saved binary and Zeeman simulations. It split parameter IDs into 70/10/10/10 train, validation, calibration and untouched test sets, then applied per-parameter split-conformal interval expansion. Across 8 binary parameters, mean raw 90% coverage was 85.29% and mean conformal test coverage was 89.95%; across 5 Zeeman parameters, these were 83.87% and 89.84%. All 13 adjusted estimates fell between 89.33% and 90.61%. Mean median interval widths grew by about 6% for binary and 16% for Zeeman. This addresses the observed *marginal synthetic* undercoverage at the cost of wider intervals; it does not show conditional or real-star calibration. The complete Kaggle output and run log are preserved in `evidence/day16-flow-calibration/`.

- Binary CSV columns: `time_days,flux,flux_err`.
- White-dwarf CSV columns: one row with `radius_solar,radius_error_solar`.
- Zeeman CSV columns: `wavelength_angstrom,normalized_flux,flux_err`.

Use `cbs infer-physics --family <binary|white_dwarf|zeeman> --input <csv> --data-root ...`. Binary fits use a Box Least Squares period search to warm-start NUTS. The saved run includes basic R-hat, effective sample size and divergence checks, but a passing check does not establish mixing across distinct period modes. Preserve traces and posterior predictive plots. The Zeeman simulator and fit share field, velocity, depth, width and noise prior ranges; the toy model omits an instrumental line-spread function and real line identification. Fix the model family and priors before fitting real candidates; report failure of tested models as model inadequacy, not evidence of new physics.

### Stage E — Pixel-level candidate review and investigation

```bash
cbs pixel-audit --data-root /kaggle/working/cbs-data --source-id <TIC_ID> --sector <SECTOR>
cbs dossier --data-root /kaggle/working/cbs-data --source-id <TIC_ID>
cbs plan-observations --particles <posterior.csv> --actions <project-root>/actions_template.csv --output /kaggle/working/cbs-data/planning/eig.csv
```

The target-pixel audit checks aperture pixels and nearby Gaia sources for the selected target. Manually inspect centroid behavior, neighboring stars, scattered light and known spacecraft/systematic events before promoting a candidate. The EIG planner requires posterior particles and a concrete action table. It reports the finite-particle entropy ceiling and withholds its selected action when the top estimate is within 2% of that ceiling. Compare it against random choice and, where archived follow-up outcomes exist, a retrospective policy test.

For the existing TIC 11521787 dossier, the corrected audit output is recorded under `evidence/day18-gaia-retry/`. It used the saved **Cosmic 20000 swan v2** `cbs-data/features.csv`, downloaded two target-pixel products, and applied TESS optimal aperture bit 2. Gaia TAP was in maintenance and the VizieR response wrapper was not parsed, so Gaia neighbors remain unknown. Do not interpret the empty Gaia CSV as no nearby stars. See `evidence/day18-gaia-retry/DAY18_REVIEW.md` for the metrics and limits.

Candidate dossiers contain catalog query times, exact evidence IDs and source links. Optional Gemini function calling:

```bash
cbs dossier --data-root /kaggle/working/cbs-data --source-id <TIC_ID> --with-llm --llm-model gemini-3.8-flash
cbs evaluate-dossiers --dossiers-dir /kaggle/working/cbs-data/dossiers --annotations <project-root>/dossier_annotations_template.csv --output /kaggle/working/cbs-data/dossiers/evaluation.json
```

LLM evaluation requires human annotations for claim entailment. Valid citation IDs alone do not establish faithful summaries.

## Main output layout

```text
<data-root>/
  manifest.csv                 # one row per MAST product; includes failed downloads
  raw/                         # original FITS products
  features.csv                 # one row per usable product/observation
  series.npy                   # fixed-length normalized sequences
  labels.csv                   # graded catalog labels, not unlabeled negatives
  scores/                      # models, calibration screens, injections and run metadata
  simulations/<family>/        # parameters, observations and prior metadata
  physics_posteriors/<family>/ # NUTS samples and run metadata
  dossiers/                    # traceable JSON/Markdown reports
```

## Claim checklist before editing a resume

- State whether the count is light-curve products, sector-level observations, or unique TIC sources.
- Keep train/calibration/test groups disjoint by source. If multiple sectors per source are retained, disclose the grouping and dependence handling.
- Keep five catalog label states distinct: well-supported, single-catalog, tentative, none found, conflicting.
- Report class-specific held-out metrics and recall at prespecified false-positive rates, plus injection-recovery results by signal family and detector location.
- Do not describe the field-relative tail rank as FDR control. The Day 12 BY result applies only to controlled synthetic injections on sampled TESS backgrounds and has very low power; a real-catalog FDR claim still requires an appropriate nominal reference population and independent labeled benchmarks.
- For simulations, report unique prior draws separately from added noise realizations. Keep boundary stress tests separate from prior-drawn training data.
- For the strongest candidates, inspect pixel files and neighboring sources; preserve the audit record.
- For physical fits, state the observing modality, priors, convergence, posterior predictive checks, and limits of each simplified model.
- For EIG and LLM claims, report planner baselines and human-reviewed citation faithfulness.

Until these reports exist, describe the work as a prototype or implementation, not completed performance. Never claim a discovery or new physics based on a high anomaly score alone.






### Final portfolio closeout

Use `notebooks/Cosmic_Swan_Final_Evidence_and_Resume_Map.ipynb` to consolidate the completed implementation evidence for all three résumé points. It runs without inputs, Internet, secrets, or GPU and writes a Markdown report, CSV, and JSON summary under `cosmic-swan-final-closeout`. The report keeps the synthetic-validation, low-power, unresolved-sampler, single-dossier, and Day 18 Gaia-service limitations explicit.
