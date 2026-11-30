# Day 18 target-pixel audit review

## Run

Kaggle run: 2026-11-18, 75.6 seconds, CPU, output downloaded as `results (2).zip`.
Target: TIC 11521787 (RA 146.433394988377°, Dec -25.797529683879°). The saved 20K feature table identifies sectors 8 and 9. MAST returned and the notebook audited two target-pixel files.

## Pixel audit outputs

| Sector | Camera | CCD | Cadences | Optimal-aperture pixels | Positive median-flux fraction inside aperture |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 2 | 3 | 17,755 | 28 | 0.972852 |
| 9 | 2 | 4 | 18,187 | 23 | 0.971456 |

The mask uses TESS APERTURE bit value 2. The target-coordinate marker is inside the plotted optimal aperture for both sectors. The flux fractions are descriptive fractions of positive pixels in the median cutout image; they are not calibrated contamination probabilities.

## Gaia status and limitation

The Gaia TAP request returned the archive's maintenance page. The VizieR CFA response began with a `DocumentRef`/MIME wrapper that the retry notebook did not parse; the other attempted mirror returned 404 or was unreachable. Accordingly, `gaia_status` is `query_failed`, `gaia_rows_returned` is `null`, and `day18_gaia_neighbors.csv` is empty. The summary CSV's `gaia_neighbors_in_aperture=0` is only a count over that empty result and must not be reported as a confirmed no-neighbor result. No conclusion about Gaia neighbors or contamination is supported by this run.

The cutout plot shows the target within the optimal aperture in both sectors; no Gaia markers appear because no Gaia rows were retrieved. This is a one-target pixel screening check, not a complete detector blind-spot survey. Prior Day 11 evidence independently records successful live SIMBAD and VizieR results for the dossier; this Day 18 Gaia outage does not invalidate those saved queries.

## Included files

- `day18_target_pixel_summary.json`
- `day18_target_pixel_audit.json`
- `day18_target_pixel_summary.csv`
- `day18_gaia_neighbors.csv` (empty because query failed)
- `day18_target_pixel_cutouts.png`

The source ZIP also contains the two downloaded TPF FITS files.
