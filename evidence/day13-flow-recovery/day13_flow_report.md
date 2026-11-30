# Day 13 flow recovery — run-log evidence

The Kaggle run completed in 90.8 seconds on GPU T4 x2. It reused the saved 100,000-draw binary and Zeeman simulation families. Training used an 80/10/10 parameter-ID split, early-stopped on validation negative log likelihood, and evaluated the interval coverage on separate test groups. Best epochs were 3 for binary (validation NLL 12.5697) and 10 for Zeeman (0.4974).

The nominal 90% interval coverage improved for all 13 parameters, from the Day 7 range of 59.3–81.0% to 84.1–89.5%. All 13 Day 13 point estimates remain below 90%; 8 Wilson 95% intervals are entirely below 90%, while 5 overlap 90%. This is a substantial improvement, but the flow intervals are not yet uniformly calibrated to nominal 90% coverage. The results are synthetic and do not validate real-star posteriors.

`day13_flow_coverage_comparison.csv` and `day13_flow_summary_from_log.json` were derived from the pasted Kaggle run log. The full log is preserved as `day13_kaggle_run_log.txt`. The saved Kaggle output folder also contains model checkpoints and plots and should be downloaded separately for complete run artifacts.
