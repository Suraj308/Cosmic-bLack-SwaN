# Day 14 detector sensitivity results

- 58,720 injections across 3,670 held-out sources.
- 3,670 held-out sources were all used; the frozen threshold was the calibration-source 99th percentile (0.15360633).
- 660 sector/camera/CCD locations had held-out sources; 10,560 family/amplitude bins were reported.
- 9,296 of 10,560 fine bins (88.0%) have fewer than 10 injections. Interpret sector-specific rates cautiously.
- Pooling by camera/CCD across sectors yields 16 hardware cells with 168–301 held-out sources per cell; see `day14_camera_ccd_sensitivity.csv`.

## Overall recovery by family and amplitude

injection_family  amplitude_sigma  injections   recall  recall_wilson95_low  recall_wilson95_high
         eclipse              1.0        3670 0.010899             0.008014              0.014807
         eclipse              2.0        3670 0.012807             0.009645              0.016987
         eclipse              4.0        3670 0.027520             0.022701              0.033327
         eclipse              8.0        3670 0.532425             0.516257              0.548525
           flare              1.0        3670 0.011172             0.008246              0.015120
           flare              2.0        3670 0.013351             0.010114              0.017606
           flare              4.0        3670 0.047411             0.040996              0.054773
           flare              8.0        3670 0.858583             0.846934              0.869482
        periodic              1.0        3670 0.014986             0.011532              0.019455
        periodic              2.0        3670 0.121798             0.111611              0.132777
        periodic              4.0        3670 1.000000             0.998954              1.000000
        periodic              8.0        3670 1.000000             0.998954              1.000000
   step_artifact              1.0        3670 0.014441             0.011058              0.018840
   step_artifact              2.0        3670 0.056403             0.049393              0.064341
   step_artifact              4.0        3670 0.968937             0.962816              0.974078
   step_artifact              8.0        3670 1.000000             0.998954              1.000000

## Interpretation

Recovery is close to the nominal 1% frozen anomaly threshold for 1-sigma injections. Strong 4-sigma periodic and step-artifact injections are recovered almost universally, while 4-sigma eclipses and flares remain difficult (2.8% and 4.7%). At 8 sigma, recovery is 53.2% for eclipses and 85.9% for flares. This indicates strong signal-family dependence in this detector. It is not real-sky false-discovery control or full pixel-level instrument validation.
