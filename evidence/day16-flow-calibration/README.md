# Day 16 binary and Zeeman flow calibration

Source: `../../scripts/Cosmic_Swan_Day16_Binary_Zeeman_Flow_Calibration.ipynb`, successfully run on Kaggle GPU (`cuda:0`) with two T4 devices available on 2026-11-16. The input was the saved Day 7 Physics output; neither simulation generation nor NUTS was rerun.

Each family reused 100,000 unique prior draws. Parameter IDs were split into 70,000 training, 10,000 validation, 10,000 conformal calibration and 10,000 untouched test groups. The conditional RealNVP selected epoch 4 for binary and epoch 9 for Zeeman. The binary training history shows validation NLL worsening after epoch 4; early stopping retained the best checkpoint. The Zeeman checkpoint was selected at epoch 9.

## Nominal 90% interval coverage

| Family | Mean raw coverage across parameters | Mean conformal test coverage | Per-parameter conformal coverage range | Mean median-width ratio (adjusted/raw) |
|---|---:|---:|---:|---:|
| Binary (8 parameters) | 85.29% | 89.95% | 89.60–90.61% | 1.060 |
| Zeeman (5 parameters) | 83.87% | 89.84% | 89.33–90.49% | 1.160 |

The flow's raw intervals were under-covered. Separate conformal calibration moved all 13 per-parameter test estimates close to nominal 90%, at the cost of wider intervals. The mean-width ratios are unweighted means of each parameter's reported median interval-width ratio; widths are in each parameter's native units.

This supports marginal 90% coverage on held-out, exchangeable synthetic simulations under the tested priors and split. It does not establish conditional coverage at every signal strength, real-star calibration, or correctness of the physical models. Review `kaggle-output/day16_flow_calibration_by_parameter.csv` for per-parameter values, `day16_flow_calibration_summary.json` for split and run details, both training histories and checkpoints, and `day16_kaggle_run_log.txt` for the run log.
