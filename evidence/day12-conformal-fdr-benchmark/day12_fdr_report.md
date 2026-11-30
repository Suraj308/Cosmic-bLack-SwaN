# Day 12 conformal FDR benchmark

- Source-disjoint groups: 9,870 training, 3,290 calibration, 3,290 held-out background TICs.
- Controlled catalogs: 100 replicates × 500 hypotheses; injected fraction 10%.
- Calibration and null tests use non-injected TESS-derived backgrounds; positives are synthetic injections.
- BY is used to account for arbitrary dependence among p-values, assuming the null p-values are super-uniform.
- This benchmark does not measure false discovery rate for astrophysical discoveries in the full real TESS catalog.

| q target | mean FDP | Monte Carlo 95% interval | injected-signal power | mean discoveries | empirical screen |
|---:|---:|:---:|---:|---:|:---:|
| 0.05 | 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00 | PASS |
| 0.10 | 0.0018 | [0.0000, 0.0055] | 0.0040 | 0.22 | PASS |

Interpretation: compare the average FDP across repeated catalogs with each nominal q. A single catalog can exceed q; FDR is an expectation over repeated catalogs. Review the Monte Carlo interval and injected-signal power before claiming success.
