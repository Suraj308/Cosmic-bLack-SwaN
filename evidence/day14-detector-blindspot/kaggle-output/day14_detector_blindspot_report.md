# Day 14 detector blind-spot sensitivity map

- TESS feature rows: 20,000; unique sources: 18,350.
- Held-out sources tested: 3,670 of 3,670 available.
- Injection tests: 58,720; detector/family/amplitude bins: 10,560.
- Detector locations represented: 689.
- Frozen anomaly threshold: calibration-source 99th percentile (score 0.153606).

## Overall recovery by signal family and amplitude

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

## Limits

Injections were applied to saved standardized feature sequences, then morphology features and the frozen Isolation Forest score were evaluated. The map covers only sector/camera/CCD combinations represented by the attached data and the four tested signal families at the four selected amplitudes. It is not full pixel-level detector simulation, does not establish sensitivity to untested signals, and is not real-sky FDR or astrophysical discovery validation.
