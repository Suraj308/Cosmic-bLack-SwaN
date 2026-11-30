# Cosmic Black Swan — Project Closeout

## Status

The project is an executed research prototype with saved Kaggle runs. The three résumé bullets describe implemented components, but several evaluations have narrow scope or weak performance. Keep the limits below with any presentation of results. The Day 18 corrected pixel audit has now run; its Gaia cross-match remains unavailable because the live endpoints failed during the run.

## Evidence mapped to the three résumé bullets

### 1. TESS machine-learning pipeline

- The selected checkpoint contains 20,000 observation/product rows and 16,450 unique numeric TICs after source filtering. Isolation Forest scored the 20K set.
- The XGBoost labeled subset had 375 sources: 281 train and 94 held out. Reported held-out accuracy was 0.660 and macro-F1 was 0.243; the macro-F1 indicates weak class performance.
- Transformer scoring covered 4,035 observations from 3,670 sources. Its Spearman correlation with relative RMS was -0.082. This is a scoring audit, not an independent recovery benchmark.
- Day 12 evaluated split-conformal upper-tail p-values with Benjamini–Yekutieli (BY) on 100 catalogs of 500 hypotheses, each with 10% synthetic injections. The selected 20K checkpoint had 16,450 source-level TICs, split into 9,870 training, 3,290 calibration and 3,290 held-out backgrounds.
- At q=0.05, empirical mean FDR was 0 with 0% injection power. At q=0.10, mean FDR was 0.001818 (bootstrap 95% interval 0–0.005455) and power was 0.004 (0.4%). Only 2% of catalogs had a discovery. The q=0.05 result is vacuous because it made no discoveries.
- The anomaly score ranked injected examples above unmodified backgrounds in this synthetic benchmark: AUC ranged from about 0.80 to 1.00 by injection family and amplitude. BY still selected only a small fraction of strong periodic injections.
- Day 17 reanalyzed the saved Day 12 p-values at random, stratified family sizes with exactly 10% injected hypotheses. For prespecified size 50 at q=0.10, mean FDR was 0.0232 (cluster-bootstrap 95% interval 0.0155–0.0316) and mean injection power was 0.1182. At size 500, the Day 12 values remain 0.0018 mean FDR (95% interval 0–0.0055) and 0.004 power. The smaller-family result does not permit score-based selection from a larger set; family size must be fixed before inspecting p-values. It is not an independent new benchmark, because it reuses the saved Day 12 predictions.
- Scope: this is a controlled synthetic-injection benchmark on sampled TESS backgrounds, not a measured real-catalog astrophysical FDR. Practical discovery power at the tested BY settings is very low.

### 2. Physics-based Bayesian inference and simulations

- The simulator ran 100,000 prior draws per family for binary, white-dwarf and Zeeman cases: 300,000 draws total.
- NumPyro NUTS recovery was exercised on synthetic cases. After marginalizing noise, row 4923 had max R-hat 1.0066, minimum ESS 398.7 and zero divergences, while about 71% of draws still reached maximum tree depth.
- The original flow's nominal 90% intervals covered only 59.3–71.5% of binary truths and 75.0–81.0% of Zeeman truths. Binary validation NLL rose from 13.74 at epoch 1 to 28.11 at epoch 20, consistent with overfitting.
- Row 87483 remains unresolved, with severe sampler geometry problems. The Day 13 flow refit improved coverage on all 13 parameters, but all point estimates remained below 90%; 8 Wilson intervals were entirely below 90%. Flow calibration remains incomplete.
- Day 15 added a dedicated one-dimensional conditional affine normalizing flow for white-dwarf mass using the saved 100,000-draw Day 7 simulation. Training used 80,000 groups, validation 10,000 and untouched testing 10,000. Nominal 50% coverage was 50.57% (group-bootstrap 95% interval 49.55–51.50%). Nominal 90% coverage was 91.36% (90.79–91.88%), slightly conservative; the numerical-grid reference achieved 90.22% (89.63–90.80%). The flow's median 90% interval width was 98.14% of the grid reference, and the median posterior-median discrepancy was 0.00512 solar masses.
- Day 16 revisited the binary and Zeeman flow intervals with separate 10,000-group calibration and 10,000-group untouched test sets. Raw nominal 90% coverage averaged 85.29% across the 8 binary parameters and 83.87% across the 5 Zeeman parameters. Per-parameter split-conformal calibration raised test coverage to 89.60–90.61% for binary (mean 89.95%) and 89.33–90.49% for Zeeman (mean 89.84%). Median interval widths increased by a mean 6.0% for binary and 16.0% for Zeeman. This is marginal coverage on exchangeable synthetic draws; it does not guarantee conditional coverage across parameter regimes or real-star calibration. Binary early stopping selected epoch 4, while Zeeman selected epoch 9.
- The validation is conditional and synthetic. The white-dwarf model is a simplified mass-radius inference; Zeeman fitting assumes an identified line and omits full instrumental modeling. These runs do not establish real-star validity.

### 3. Candidate investigation, EIG, detector sensitivity and catalog tools

- In one synthetic EIG comparison, the selected action scored 0.05645 nats versus 0.01889 nats for a random-action baseline.
- Day 14 completed 58,720 feature-sequence injections across 3,670 source-disjoint held-out TESS backgrounds, 4 signal families and 4 amplitudes. It covered 660 sector/camera/CCD locations with test sources (689 locations exist in the full feature set) and reported 10,560 fine-grained sensitivity bins. Overall recovery was near the 1% frozen-score threshold for 1-sigma signals; at 4 sigma it ranged from 2.8% for eclipses and 4.7% for flares to 100% for periodic signals and 96.9% for step artifacts. At 8 sigma, eclipse and flare recovery was 53.2% and 85.9%.
- Fine-grained estimates are sparse: 88.0% of sector/camera/CCD/family/amplitude bins contain fewer than 10 injections. Pooling across sectors produces 16 camera/CCD cells with 168–301 held-out sources per cell; these aggregate results are included alongside the fine map. This remains feature-sequence synthetic testing, not pixel-level instrument simulation or real-sky FDR.
- In one live dossier, SIMBAD and VizieR both returned records and Gemini function calling generated two claims with evidence IDs. An assistant evidence audit checked both against the saved responses: the SIMBAD record was 0.0018 arcsec from the TIC query coordinate, and the single Gaia DR3 row was 0.2392 arcsec inside its 5-arcsec cone. Both statements were supported as scoped to those saved query responses. This is one-target evidence, not broad Gemini faithfulness validation or independent human review. Some separate VizieR attempts timed out.
- The first Day 18 pixel-audit attempt selected every pixel because it tested APERTURE bit value 1; its 100% aperture-flux fractions are invalid and preserved only as preliminary evidence. The corrected Day 18 Gaia Retry run tests the optimal TESS aperture with bit value 2 and audited two target-pixel files for TIC 11521787: Sector 8 used 28 aperture pixels and reported a 0.972852 positive median-cutout flux fraction; Sector 9 used 23 pixels and reported 0.971456. These are descriptive image fractions, not calibrated contamination probabilities. The target marker falls within the plotted aperture in both sectors. However, Gaia TAP returned its maintenance page and the VizieR response wrapper was not parsed; Gaia row count is null and the neighbor CSV is empty. The run therefore does not establish that the target has zero Gaia neighbors. The output and review are in `evidence/day18-gaia-retry/`. Independent human review of Gemini faithfulness remains outstanding.

## Remaining candidate-investigation validation

The two cited claims in `evidence/day11-live-candidate-dossiers/TIC_11521787.md` have been reviewed against the archived SIMBAD and VizieR records, and the CSV records 2 reviewed / 2 supported. `day11_claim_evidence_audit.md` identifies this as an assistant evidence audit, not an independent human review.

The corrected Day 18 audit has run and its output was reviewed. Both TESS target-pixel products downloaded and were processed with the correct bit-2 optimal aperture. The saved plot places the TIC coordinate inside the optimal aperture for sectors 8 and 9. Gaia neighbor information remains unresolved because ESA Gaia was under maintenance and the VizieR response could not be parsed; do not treat the empty neighbor table as a non-detection. See `evidence/day18-gaia-retry/DAY18_REVIEW.md`. No additional Kaggle rerun is required while the upstream Gaia services are returning errors. The existing Day 11 saved live SIMBAD/VizieR dossier remains the evidence for those résumé tools. A human should still inspect the cutout plot and review the limits before presenting the pixel audit.

## Kaggle artifacts to preserve

For the Day 12 run in the Kaggle notebook **Cosmic Swan Finale 5**, save the successful version and download the output folder `day12-conformal-fdr-benchmark`, especially:

- `day12_fdr_summary.csv` and `day12_fdr_summary.json`
- `day12_fdr_catalog_metrics.csv`
- `day12_fdr_test_predictions.csv`
- `day12_fdr_report.md`

The attached Kaggle `results.zip` was checked and its five files are now included locally under `evidence/day12-conformal-fdr-benchmark/`. Keep that folder with the 20K checkpoint, the Day 10 ML evidence, the simulator/NUTS outputs, and the Day 11 dossier outputs. In the saved Kaggle version, the original files are under `/kaggle/working/day12-conformal-fdr-benchmark`.

The full downloaded output from **Cosmic Swan Day13 Flow Recovery** is under `evidence/day13-flow-recovery/kaggle-output/`. It includes the comparison CSV, summary JSON, report, NLL plot, per-family `flow_run.json` metadata and both `conditional_realnvp.pt` checkpoints. The exact Kaggle `flows.py` is under `evidence/day13-flow-recovery/kaggle-source/`; its SHA256 matches the packaged source. The pasted run log and earlier log-derived summaries remain alongside these direct Kaggle artifacts.

The successful Day 15 notebook and downloaded output are under `notebooks/Cosmic_Swan_Day15_White_Dwarf_Flow.ipynb` and `evidence/day15-white-dwarf-flow/`. It reused the saved Day 7 white-dwarf simulation; it did not rerun the 100,000 simulations.

The successful Day 16 notebook and downloaded output are under `scripts/Cosmic_Swan_Day16_Binary_Zeeman_Flow_Calibration.ipynb` and `evidence/day16-flow-calibration/`. It reused the saved Day 7 binary and Zeeman simulations. The saved checkpoints and calibration CSV are included.

## Final packaging step

The next and final Kaggle notebook is `notebooks/Cosmic_Swan_Final_Evidence_and_Resume_Map.ipynb`. It consolidates the saved results for all three résumé points into a Markdown report, CSV, and JSON. It requires no inputs, Internet, API key, or accelerator; running it should take under a minute after the Kaggle session starts. Save the version and download the `cosmic-swan-final-closeout` output folder. No additional model-training or Gaia-retry run is needed to support the three implementation bullets. Independent scientific/human validation remains outside this rapid closeout and must be stated as a limitation.

## Closeout decision

The FDR implementation and synthetic benchmark are complete. The evidence supports describing this as a prototype that combines Isolation Forest scoring, conformal p-values and BY correction. Day 17 shows higher power for smaller, randomly constituted, prespecified test families while keeping observed mean FDR below q in this controlled benchmark. The original 500-hypothesis operating point still has only 0.4% power at q=0.10; do not present the sensitivity analysis as a high-recall full-catalog system or real-sky FDR control. Day 15 added a white-dwarf flow with near-reference coverage under its generating simulator. Day 16's split-conformal adjustment brought binary and Zeeman marginal synthetic test coverage close to 90%, with wider intervals; conditional coverage and real-star calibration remain untested. Row 87483 remains unresolved, and candidate review is still limited to one dossier pending human verification. Keep these limits explicit in project materials.




