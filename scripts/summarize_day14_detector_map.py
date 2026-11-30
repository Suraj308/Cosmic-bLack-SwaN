from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence' / 'day14-detector-blindspot' / 'kaggle-output'
RAW = EVIDENCE / 'injection_recovery_rows.csv'
RUN = EVIDENCE / 'injection_recovery_run.json'
if not RAW.is_file() or not RUN.is_file():
    raise FileNotFoundError('Missing extracted Day 14 raw injection rows or run metadata.')
rows = pd.read_csv(RAW)
run = json.loads(RUN.read_text(encoding='utf-8'))

z = 1.959963984540054
def wilson(frame: pd.DataFrame) -> pd.DataFrame:
    n = frame['injections'].to_numpy(dtype=float)
    p = frame['recall'].to_numpy(dtype=float)
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n))) / den
    frame['recall_wilson95_low'] = np.clip(center - half, 0.0, 1.0)
    frame['recall_wilson95_high'] = np.clip(center + half, 0.0, 1.0)
    return frame

camera_ccd = rows.groupby(['camera', 'ccd', 'injection_family', 'amplitude_sigma']).agg(
    injections=('recovered_at_frozen_1pct_threshold', 'size'),
    recovered=('recovered_at_frozen_1pct_threshold', 'sum'),
    recall=('recovered_at_frozen_1pct_threshold', 'mean'),
    sectors_covered=('sector', 'nunique'),
).reset_index()
camera_ccd = wilson(camera_ccd)
camera_ccd['frozen_threshold_score'] = float(run['threshold_score'])
camera_ccd['aggregation'] = 'pooled across sectors within TESS camera/CCD'
camera_ccd_path = EVIDENCE / 'day14_camera_ccd_sensitivity.csv'
camera_ccd.to_csv(camera_ccd_path, index=False)

fine_map = pd.read_csv(EVIDENCE / 'day14_detector_blindspot_map.csv')
locations = rows.groupby(['sector', 'camera', 'ccd'])['source_id'].nunique().rename('heldout_sources').reset_index()
ccd_coverage = rows.groupby(['camera', 'ccd']).agg(
    heldout_sources=('source_id', 'nunique'),
    sectors_covered=('sector', 'nunique'),
).reset_index()
ccd_coverage_path = EVIDENCE / 'day14_camera_ccd_coverage.csv'
ccd_coverage.to_csv(ccd_coverage_path, index=False)

summary = {
    'run': run,
    'fine_map': {
        'sector_camera_ccd_locations_with_test_sources': int(len(locations)),
        'full_feature_dataset_sector_camera_ccd_locations': 689,
        'sector_camera_ccd_family_amplitude_bins': int(len(fine_map)),
        'bins_with_fewer_than_10_injections': int((fine_map['injections'] < 10).sum()),
        'fraction_bins_with_fewer_than_10_injections': float((fine_map['injections'] < 10).mean()),
        'per_location_heldout_count_min': int(locations['heldout_sources'].min()),
        'per_location_heldout_count_median': float(locations['heldout_sources'].median()),
        'per_location_heldout_count_max': int(locations['heldout_sources'].max()),
    },
    'camera_ccd_pooled': {
        'camera_ccd_cells': int(len(ccd_coverage)),
        'heldout_sources_per_cell_min': int(ccd_coverage['heldout_sources'].min()),
        'heldout_sources_per_cell_median': float(ccd_coverage['heldout_sources'].median()),
        'heldout_sources_per_cell_max': int(ccd_coverage['heldout_sources'].max()),
        'sensitivity_table': str(camera_ccd_path.name),
        'coverage_table': str(ccd_coverage_path.name),
    },
    'overall_recovery': json.loads(pd.read_csv(EVIDENCE / 'day14_detector_blindspot_overall.csv').to_json(orient='records')),
    'interpretation': 'The source-disjoint detector sensitivity run completed. Fine sector-camera-CCD bins are sparse; pooled camera/CCD estimates improve precision but still describe feature-sequence synthetic injections, not full pixel-level detector physics or real-catalog FDR.'
}
(EVIDENCE / 'day14_evidence_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

report = [
    '# Day 14 detector sensitivity results',
    '',
    f"- {run['injections']:,} injections across {run['background_sources_sampled']:,} held-out sources.",
    f"- {run['test_unique_sources']:,} held-out sources were all used; the frozen threshold was the calibration-source 99th percentile ({run['threshold_score']:.8f}).",
    f"- {len(locations):,} sector/camera/CCD locations had held-out sources; {int(len(fine_map)):,} family/amplitude bins were reported.",
    f"- {int((fine_map['injections'] < 10).sum()):,} of {len(fine_map):,} fine bins ({(fine_map['injections'] < 10).mean():.1%}) have fewer than 10 injections. Interpret sector-specific rates cautiously.",
    f"- Pooling by camera/CCD across sectors yields {len(ccd_coverage)} hardware cells with {int(ccd_coverage['heldout_sources'].min())}–{int(ccd_coverage['heldout_sources'].max())} held-out sources per cell; see `{camera_ccd_path.name}`.",
    '',
    '## Overall recovery by family and amplitude',
    '',
    pd.read_csv(EVIDENCE / 'day14_detector_blindspot_overall.csv').to_string(index=False),
    '',
    '## Interpretation',
    '',
    'Recovery is close to the nominal 1% frozen anomaly threshold for 1-sigma injections. Strong 4-sigma periodic and step-artifact injections are recovered almost universally, while 4-sigma eclipses and flares remain difficult (2.8% and 4.7%). At 8 sigma, recovery is 53.2% for eclipses and 85.9% for flares. This indicates strong signal-family dependence in this detector. It is not real-sky false-discovery control or full pixel-level instrument validation.',
]
(EVIDENCE / 'day14_evidence_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
print('Saved camera/CCD aggregate:', camera_ccd_path)
print('Saved evidence summary and report.')
print(summary['fine_map'])
print(summary['camera_ccd_pooled'])
print('\nPooled recovery:')
print(camera_ccd.groupby(['injection_family','amplitude_sigma']).apply(lambda g: pd.Series({'injections':g['injections'].sum(),'recovered':g['recovered'].sum(),'recall':g['recovered'].sum()/g['injections'].sum()}), include_groups=False).to_string())

