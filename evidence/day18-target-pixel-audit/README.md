# Day 18 target-pixel audit — preliminary run and correction

## Initial Kaggle run

The user-provided `results (1).zip` is preserved under `kaggle-output/`. MAST successfully returned two target-pixel files for TIC 11521787: Sector 8 (Camera 2, CCD 3; 17,755 cadences) and Sector 9 (Camera 2, CCD 4; 18,187 cadences). Both files were downloaded and decoded.

This first run is **preliminary and its original aperture metrics must not be used**. The notebook used `(APERTURE & 1) > 0`, which marks pixels that were collected, not the optimal photometric aperture. The TESS product definition says bit value 2 marks the optimal aperture ([TESS data product description](https://archive.stsci.edu/files/live/sites/mast/files/home/missions-and-data/active-missions/tess/_documents/EXP-TESS-ARC-ICD-TM-0014-Rev-F_v2.pdf)). The stored mask consequently marked all 225 Sector 8 pixels and all 121 Sector 9 pixels as selected, so the reported 100% aperture-flux fractions were invalid.

The Gaia DR3 request returned HTTP 200 twice, but the code rejected the response as unrecognized. Its response body was not saved in the initial JSON, so the exact server response cannot be diagnosed from this run. The empty Gaia-neighbor CSV is **not** a zero-neighbor result.

## Bit-2 reanalysis of the saved TPFs

The corrected TESS bit was applied to the raw downloaded aperture images and the saved median flux images. This local reanalysis found 28 optimal pixels out of 225 in Sector 8 and 23 out of 121 in Sector 9. About 97.29% and 97.15% of the positive median cutout flux, respectively, falls inside those bit-2 pixels. These ratios describe only this median image and mask; they are not contamination probabilities or candidate validation. Gaia neighbors remain unresolved.

Artifacts: `day18_aperture_bit2_reanalysis.csv` and `day18_target_pixel_cutouts_aperture_bit2_reanalysis.png`. The original failed-query output and both raw TPF files are retained under `kaggle-output/`.

## Next run

`notebooks/Cosmic_Swan_Day18_Target_Pixel_Audit_Corrected.ipynb` now uses bit value 2 and queries Gaia DR3 through ESA Gaia TAP, with a VizieR TSV fallback that logs response details. Attach **Cosmic 20000 swan v2** as the input, enable Internet, use CPU, and run all. No Gemini key or project-source input is required. This corrected notebook has not yet been run on Kaggle.
