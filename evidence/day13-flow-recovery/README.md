# Day 13 downloaded Kaggle artifacts

Source: `results (1).zip`, downloaded from the successful **Cosmic Swan Day13 Flow Recovery** Kaggle run on 2026-11-16.

`kaggle-output/` preserves the exact run outputs, including both trained model checkpoints. `kaggle-source/flows.py` is the source snapshot embedded in that output. Its SHA256 matches `src/cosmic_black_swan/flows.py` in this project.

Run metadata confirms 10,000 untouched test draws for each family. The 13 nominal 90% coverage estimates range from 0.841 to 0.895; none reaches nominal coverage. See `kaggle-output/day13_flow_report.md` for the full per-parameter comparison and interpretation limits. These are synthetic results, not real-star validation.
