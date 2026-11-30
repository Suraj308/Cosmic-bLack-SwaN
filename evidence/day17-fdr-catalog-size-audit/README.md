# Day 17 conformal FDR catalog-size audit

Run: **Cosmic Swan Finale 11 — FDR Catalog-Size Audit**, completed on Kaggle in 31.3 seconds on CPU. It reused the Day 12 saved predictions; it did not retrain the Isolation Forest or generate new injections. There were 100 parent catalogs, 3,290 conformal calibration sources, and a minimum split-conformal p-value of approximately 0.000303859.

For each smaller family size, random subcatalogs retained exactly 10% injected hypotheses. They were sampled by known benchmark truth labels solely to reproduce the controlled test mixture; they were not selected by anomaly score. Cluster bootstrap intervals resampled the 100 original parent catalogs.

## Results

| Family size | q | Mean FDR | Cluster bootstrap 95% interval | Mean injection power | Mean discoveries per catalog |
|---:|---:|---:|:---:|---:|---:|
| 50 | 0.05 | 0.0060 | 0.0031–0.0096 | 0.0434 | 0.231 |
| 50 | 0.10 | 0.0232 | 0.0155–0.0316 | 0.1182 | 0.631 |
| 100 | 0.05 | 0.0014 | 0.0005–0.0027 | 0.0108 | 0.114 |
| 100 | 0.10 | 0.0201 | 0.0123–0.0293 | 0.0795 | 0.847 |
| 200 | 0.05 | 0.0000 | 0.0000–0.0000 | 0.0006 | 0.012 |
| 200 | 0.10 | 0.0071 | 0.0038–0.0110 | 0.0458 | 0.947 |
| 500 | 0.05 | 0.0000 | 0.0000–0.0000 | 0.0000 | 0.000 |
| 500 | 0.10 | 0.0018 | 0.0000–0.0055 | 0.0040 | 0.220 |

At q=0.10, mean injection power was higher in smaller prespecified random families: 11.82% for 50 hypotheses versus 0.40% for the original 500-hypothesis family. Empirical FDR remained below q in these repeated controlled catalogs. This is a family-size sensitivity result, not a license to rank a large set, retain its top 50 p-values, and then apply BY as if 50 had been the original family. Set the testing family size before inspecting its p-values. The results concern added synthetic templates on sampled TESS backgrounds, not FDR for real astrophysical discoveries or the full TESS catalog.

`day17_kaggle_run_log.txt` preserves the pasted Kaggle log. `day17_metrics_from_run_log.csv` and `day17_fdr_size_sensitivity_summary_from_log.json` are parsed from its printed table. The executable notebook is `../../notebooks/Cosmic_Swan_Day17_FDR_Catalog_Size_Audit.ipynb`. The downloaded Kaggle output ZIP was not included with the run log, so the raw notebook-generated PNG and subcatalog-level CSV are not in this evidence folder.
