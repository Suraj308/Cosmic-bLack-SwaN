import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
notebook_path = root / 'notebooks' / 'Cosmic_Swan_Day14_Output_Repair.ipynb'

markdown = '''# Day 14 output repair — no injection rerun

The **Cosmic Swan Finale 7** run completed the 58,720 injections and saved its detector map before failing only while drawing error bars. This repair notebook reads the saved Day 14 CSV/JSON artifacts from that failed notebook output (or an uploaded output ZIP), regenerates the plots/report/summary, and does **not** rerun injection recovery.

## Input

In Kaggle, create a new notebook, import this file, and attach **Cosmic Swan Finale 7, Version 1 output** using **Add Input → Notebooks**. If Kaggle does not offer the failed output as a notebook input, download its output ZIP and add/upload that ZIP as an input instead. The failed run showed **Output: 62.08 MB**, so its working files should be preserved. No 20K dataset, source package, GPU, internet, or secret is needed for this repair.

After attaching the output, click **Run All**. The notebook searches for `day14_detector_blindspot_map.csv`, `day14_detector_blindspot_overall.csv`, and `injection_recovery_run.json`; it can also rebuild the CSV summaries from the saved raw `injection_recovery_rows.csv` if needed. It clamps tiny negative floating-point error-bar lengths to zero.
'''

cell1 = '''from pathlib import Path
from datetime import datetime, timezone
import json, shutil, zipfile
import numpy as np
import pandas as pd

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working/day14-output-repair')
OUT = WORK / 'day14-detector-blindspot-repaired'
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# If Kaggle exposes the prior run only as a downloadable ZIP, extract just its small Day 14 result files.
KEEP = {
    'day14_detector_blindspot_map.csv',
    'day14_detector_blindspot_overall.csv',
    'injection_recovery_rows.csv',
    'injection_recovery_run.json',
}
zip_extract_root = WORK / 'attached-zip-files'
for zip_path in INPUT.rglob('*.zip'):
    try:
        with zipfile.ZipFile(zip_path) as zf:
            wanted = [info for info in zf.infolist() if Path(info.filename).name in KEEP and not info.is_dir()]
            if not wanted:
                continue
            zip_extract_root.mkdir(parents=True, exist_ok=True)
            for info in wanted:
                target = (zip_extract_root / info.filename).resolve()
                if not target.is_relative_to(zip_extract_root.resolve()):
                    raise ValueError(f'Unsafe ZIP member path: {info.filename}')
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
            print('[PASS] Recovered result files from ZIP:', zip_path)
    except zipfile.BadZipFile:
        print('[INFO] Ignoring non-ZIP input file:', zip_path)

def find_named(name):
    hits = list(INPUT.rglob(name)) + list(WORK.rglob(name))
    unique = {str(path.resolve()): path for path in hits if path.is_file()}
    return sorted(unique.values(), key=lambda path: (path.stat().st_mtime, str(path)), reverse=True)

map_hits = find_named('day14_detector_blindspot_map.csv')
overall_hits = find_named('day14_detector_blindspot_overall.csv')
raw_hits = find_named('injection_recovery_rows.csv')
run_hits = find_named('injection_recovery_run.json')

raw = pd.read_csv(raw_hits[0]) if raw_hits else None
if map_hits:
    mapped = pd.read_csv(map_hits[0])
elif raw is not None:
    groups = ['sector', 'camera', 'ccd', 'injection_family', 'amplitude_sigma']
    mapped = raw.groupby(groups, dropna=False).agg(
        injections=('recovered_at_frozen_1pct_threshold', 'size'),
        recovered=('recovered_at_frozen_1pct_threshold', 'sum'),
        recall=('recovered_at_frozen_1pct_threshold', 'mean'),
    ).reset_index()
else:
    raise FileNotFoundError('Attach the failed Finale 7 output or its ZIP. Expected the Day 14 map CSV or raw injection_recovery_rows.csv.')

if overall_hits:
    overall = pd.read_csv(overall_hits[0])
elif raw is not None:
    overall = raw.groupby(['injection_family', 'amplitude_sigma']).agg(
        injections=('recovered_at_frozen_1pct_threshold', 'size'),
        recall=('recovered_at_frozen_1pct_threshold', 'mean'),
    ).reset_index()
else:
    raise FileNotFoundError('Overall recovery CSV is missing and raw injection rows are unavailable.')

run_data = json.loads(run_hits[0].read_text(encoding='utf-8')) if run_hits else {}
if 'recall' not in mapped or 'injections' not in mapped:
    raise ValueError('The detector map is missing required recall/count columns.')

# Recalculate Wilson intervals consistently and clamp floating-point error-bar lengths below zero.
z = 1.959963984540054
def add_wilson(frame, count_col='injections', rate_col='recall'):
    n = frame[count_col].to_numpy(dtype=float)
    p = frame[rate_col].to_numpy(dtype=float)
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n))) / den
    frame['recall_wilson95_low'] = np.clip(center - half, 0.0, 1.0)
    frame['recall_wilson95_high'] = np.clip(center + half, 0.0, 1.0)
    return frame

mapped = add_wilson(mapped)
overall = add_wilson(overall)
if 'frozen_threshold_score' not in mapped and run_data.get('threshold_score') is not None:
    mapped['frozen_threshold_score'] = float(run_data['threshold_score'])
if 'interpretation' not in mapped:
    mapped['interpretation'] = 'Synthetic feature-sequence injections on held-out TESS backgrounds; not full pixel-level instrument simulation.'

map_out = OUT / 'day14_detector_blindspot_map.csv'
overall_out = OUT / 'day14_detector_blindspot_overall.csv'
mapped.to_csv(map_out, index=False)
overall.to_csv(overall_out, index=False)
for hits, name in [(raw_hits, 'day14_injection_recovery_rows.csv'), (run_hits, 'injection_recovery_run.json')]:
    if hits:
        shutil.copy2(hits[0], OUT / name)
print('[PASS] Loaded detector bins:', len(mapped))
print('[PASS] Injection trials:', int(mapped['injections'].sum()))
print('[PASS] Held-out sources from run metadata:', run_data.get('background_sources_sampled', 'see run log'))
print('[PASS] Frozen threshold:', run_data.get('threshold_score', mapped.get('frozen_threshold_score', pd.Series([np.nan])).iloc[0]))
'''

cell2 = '''import matplotlib.pyplot as plt

# Overall recovery curves with Wilson intervals.
fig, ax = plt.subplots(figsize=(9, 5.5))
for family, part in overall.groupby('injection_family'):
    part = part.sort_values('amplitude_sigma')
    x = part['amplitude_sigma'].to_numpy(dtype=float)
    y = part['recall'].to_numpy(dtype=float)
    low = part['recall_wilson95_low'].to_numpy(dtype=float)
    high = part['recall_wilson95_high'].to_numpy(dtype=float)
    ax.plot(x, y, marker='o', label=family)
    ax.fill_between(x, low, high, alpha=0.15)
ax.set(xlabel='Injected amplitude (sigma)', ylabel='Recovery at frozen 1% threshold', ylim=(0, 1), title='Day 14 synthetic injection sensitivity')
ax.grid(alpha=0.25)
ax.legend(title='Injection family')
fig.tight_layout()
overall_plot = OUT / 'day14_detector_blindspot_overall.png'
fig.savefig(overall_plot, dpi=160)
plt.show()

# Worst populated detector cells; clip CI minus point estimate to prevent matplotlib xerr errors.
worst = mapped[mapped['injections'] >= 10].sort_values('recall').head(25).copy()
worst_plot = None
if len(worst):
    labels = [f"S{int(r.sector)} C{int(r.camera)} CCD{int(r.ccd)} | {r.injection_family} | {r.amplitude_sigma:g} sigma (n={int(r.injections)})" for r in worst.itertuples()]
    y = np.arange(len(worst))
    point = worst['recall'].to_numpy(dtype=float)
    low = worst['recall_wilson95_low'].to_numpy(dtype=float)
    high = worst['recall_wilson95_high'].to_numpy(dtype=float)
    left = np.maximum(0.0, point - low)
    right = np.maximum(0.0, high - point)
    fig, ax = plt.subplots(figsize=(12, max(6, 0.34 * len(worst))))
    ax.barh(y, point, color='#5078a0')
    ax.errorbar(point, y, xerr=np.vstack([left, right]), fmt='none', ecolor='black', capsize=2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel='Recovery at frozen 1% threshold (Wilson 95% CI)', title='Lowest-recovery detector/signal cells (n >= 10)')
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    worst_plot = OUT / 'day14_detector_blindspot_low_recovery_bins.png'
    fig.savefig(worst_plot, dpi=160)
    plt.show()
else:
    print('No detector cells reached the minimum count of 10; do not rank sparse bins.')

threshold = run_data.get('threshold_score')
if threshold is None and 'frozen_threshold_score' in mapped:
    threshold = float(mapped['frozen_threshold_score'].dropna().iloc[0])
summary = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'recovered_from': str(map_hits[0]) if map_hits else str(raw_hits[0]),
    'injection_rows': int(mapped['injections'].sum()),
    'heldout_sources_tested': int(run_data.get('background_sources_sampled', 0)),
    'train_unique_sources': int(run_data.get('train_unique_sources', 0)),
    'calibration_unique_sources': int(run_data.get('calibration_unique_sources', 0)),
    'heldout_unique_sources': int(run_data.get('test_unique_sources', 0)),
    'detector_family_amplitude_bins': int(len(mapped)),
    'detector_locations': int(mapped[['sector', 'camera', 'ccd']].drop_duplicates().shape[0]),
    'injection_families': sorted(mapped['injection_family'].dropna().astype(str).unique().tolist()),
    'amplitudes_sigma': sorted(float(v) for v in mapped['amplitude_sigma'].dropna().unique()),
    'frozen_threshold_score': float(threshold) if threshold is not None else None,
    'overall_recovery': json.loads(overall.to_json(orient='records')),
    'scope': 'Synthetic feature-sequence injections on held-out TESS backgrounds; only represented detector locations and tested signal templates are covered, not full pixel-level instrument simulation or real-sky discovery validation.',
}
summary_path = OUT / 'day14_detector_blindspot_summary.json'
summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

report = [
    '# Day 14 detector blind-spot sensitivity map',
    '',
    f"- Injection trials recovered: {summary['injection_rows']:,}.",
    f"- Held-out sources tested: {summary['heldout_sources_tested']:,}.",
    f"- Detector/family/amplitude bins: {summary['detector_family_amplitude_bins']:,}.",
    f"- Detector locations represented: {summary['detector_locations']:,}.",
    f"- Frozen anomaly threshold: calibration-source 99th percentile (score {threshold}).",
    '',
    '## Overall recovery by family and amplitude',
    '',
    overall.to_string(index=False),
    '',
    '## Interpretation limits',
    '',
    summary['scope'],
    '',
    'The original injection analysis completed; the prior failure occurred only while drawing Wilson error bars. This repair rebuilds reporting artifacts from saved CSV/JSON files and does not rerun or alter the injection scores.',
]
report_path = OUT / 'day14_detector_blindspot_report.md'
report_path.write_text('\\n'.join(report) + '\\n', encoding='utf-8')
print('[PASS] Repaired outputs saved under:', OUT)
for path in sorted(OUT.iterdir()):
    print(f'{path.name}: {path.stat().st_size / (1024**2):.2f} MiB')
'''

cells = [
    {'cell_type': 'markdown', 'metadata': {}, 'source': markdown.splitlines(keepends=True)},
    {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell1.splitlines(keepends=True)},
    {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell2.splitlines(keepends=True)},
    {'cell_type': 'markdown', 'metadata': {}, 'source': ['After it completes, use **Save Version → Run All**, download the repair notebook output ZIP, and share it. This run should take minutes and only regenerates plots and reporting.']},
]
notebook = {
    'cells': cells,
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python', 'version': '3.11.0'}, 'kaggle': {'accelerator': 'None', 'isInternetEnabled': False}},
    'nbformat': 4,
    'nbformat_minor': 5,
}
notebook_path.parent.mkdir(parents=True, exist_ok=True)
notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print(notebook_path)
