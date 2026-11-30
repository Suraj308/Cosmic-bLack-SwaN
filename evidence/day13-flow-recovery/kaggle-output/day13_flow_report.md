# Day 13 conditional flow recovery

Training used saved 100K-draw simulations; no simulations were regenerated.
Parameter IDs were separated into 80% training, 10% validation and 10% untouched test groups.
Early stopping selected the checkpoint using validation negative log likelihood.
Coverage was then measured on the untouched test groups.

family             parameter  previous_day7_90pct_coverage  new_untouched_test_90pct_coverage  new_90pct_coverage_wilson95_low  new_90pct_coverage_wilson95_high  change  new_50pct_coverage  median_90_width_fraction_of_prior
binary           period_days                         0.616                              0.882                         0.860527                          0.900549   0.266               0.483                           0.237763
binary                 phase                         0.593                              0.862                         0.839234                          0.881996   0.269               0.436                           0.739929
binary         depth_primary                         0.702                              0.888                         0.866950                          0.906081   0.186               0.525                           0.247256
binary           depth_ratio                         0.678                              0.863                         0.840294                          0.882927   0.185               0.500                           0.827722
binary     duration_fraction                         0.714                              0.886                         0.864807                          0.904239   0.172               0.519                           0.406700
binary ellipsoidal_amplitude                         0.597                              0.867                         0.844542                          0.886649   0.270               0.506                           0.868357
binary  reflection_amplitude                         0.715                              0.895                         0.874464                          0.912513   0.180               0.532                           0.896139
binary           noise_sigma                         0.679                              0.868                         0.845605                          0.887579   0.189               0.480                           0.716793
zeeman           field_gauss                         0.750                              0.841                         0.817036                          0.862354   0.091               0.481                           0.867010
zeeman  radial_velocity_km_s                         0.796                              0.891                         0.870167                          0.908840   0.095               0.504                           0.012253
zeeman            line_depth                         0.779                              0.866                         0.843479                          0.885719   0.087               0.477                           0.099947
zeeman   line_sigma_angstrom                         0.772                              0.860                         0.837113                          0.880132   0.088               0.521                           0.110079
zeeman           noise_sigma                         0.810                              0.862                         0.839234                          0.881996   0.052               0.525                           0.052287

Interpretation: compare new 90% test coverage with 0.90 and the earlier Day 7 value. If it remains materially below 0.90, record the flow as undercovered and do not claim calibrated posterior intervals.
This synthetic test does not establish real-star posterior validity.
