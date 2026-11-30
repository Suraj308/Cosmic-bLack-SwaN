# Day 15 white-dwarf conditional flow

Source: `Cosmic_Swan_Day15_White_Dwarf_Flow.ipynb`, successfully run in Kaggle on 2026-11-16 using the saved Day 7 white-dwarf simulation output.

The run trained a one-dimensional conditional affine normalizing flow on **100,000** prior-predictive simulations. Inputs were observed radius and its reported uncertainty; the target was white-dwarf mass. Parameter IDs were split into 80,000 training, 10,000 validation and 10,000 untouched test groups. The CPU run selected epoch 114 from 120 requested epochs.

## Held-out results

- 50% flow interval coverage: **50.57%** (group-bootstrap 95% interval: 49.55–51.50%).
- 90% flow interval coverage: **91.36%** (group-bootstrap 95% interval: 90.79–91.88%). This is slightly conservative; the interval excludes nominal 90% at this bootstrap precision.
- 90% numerical-grid reference coverage: **90.22%** (group-bootstrap 95% interval: 89.63–90.80%).
- Median absolute difference between flow and grid-reference posterior medians: **0.00512 solar masses**.
- Median flow 90% interval width was **98.14%** of the numerical-grid reference width.

The model comparison supports a close approximation to this simulator's one-parameter posterior. Both evaluation and reference use the same zero-temperature Nauenberg relation, uniform prior and Gaussian radius-error model. This is synthetic validation, not independent physical validation; temperature/composition effects and real-star performance remain untested. The Day 13 binary and Zeeman flow undercoverage findings remain unchanged.

## Preserved files

`kaggle-output/` contains the downloaded checkpoint, coverage CSV, posterior-by-case comparison, training history, summary JSON and diagnostic plot. The runnable source is in `../../notebooks/Cosmic_Swan_Day15_White_Dwarf_Flow.ipynb`.
