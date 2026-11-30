import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source_path = root / 'notebooks' / 'Cosmic_Swan_Day14_Detector_Blindspot_Map.ipynb'
output_path = root / 'notebooks' / 'Cosmic_Swan_Day14_Detector_Blindspot_Batched.ipynb'
notebook = json.loads(source_path.read_text(encoding='utf-8'))

notebook['cells'][0]['source'] = '''# Cosmic Swan Day 14 — Detector Blind-Spot Map (Batched)

This is the corrected, faster rerun notebook. Finale 7's output folders were empty, so its per-detector CSVs were not retained. This notebook repeats the same full held-out injection design but batches Isolation Forest scoring instead of making 58,720 single-row model calls. It also clamps floating-point error-bar lengths to zero, avoiding the plot failure at the end of Finale 7.

## Kaggle inputs

1. **Cosmic 20000 Swan v2** successful output with `cbs-data/features.csv`, `cbs-data/series.npy`, `cbs-data/scores/run.json`, and `cbs-project-src/src/cosmic_black_swan/injections.py`. The Finale 7 log selected both data and source from this attached notebook output.

Create a new Kaggle notebook from this file, attach **Cosmic 20000 Swan v2** through **Add Input → Notebooks**, and choose **Accelerator: None**. No separate Cosmic Swan 4 input, internet, GPU, or Gemini secret is needed for the inputs shown in Finale 7's log.

The run repeats all available held-out sources (3,670 in Finale 7), with eclipse, flare, periodic, and step-artifact injections at 1, 2, 4, and 8 sigma: 58,720 trials. It writes outputs to `/kaggle/working/day14-detector-blindspot/results`. The map covers feature-sequence injections and detector locations present in this 20K checkpoint; it is not full pixel-level instrument simulation.
'''.splitlines(keepends=True)

notebook['cells'][1]['source'] = [line.replace('from cosmic_black_swan.injections import injection_recovery', 'from cosmic_black_swan.injections import _inject, _update_features') for line in notebook['cells'][1]['source']]

fast_cell = '''# Reproduce injection_recovery's source split and random sequence, then score injected rows in batches.
import time
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

AMPLITUDES = (1.0, 2.0, 4.0, 8.0)
FAMILIES = ('eclipse', 'flare', 'periodic', 'step_artifact')
SEED = 20261116
BATCH_SIZE = 2048
frame = staged
run_meta = json.loads((DATA / 'scores' / 'run.json').read_text(encoding='utf-8'))
feature_columns = run_meta['numeric_feature_columns']
sequences = np.load(DATA / 'series.npy', mmap_mode='r')
source_ids = frame['source_id'].astype(str).to_numpy()
rng = np.random.default_rng(SEED)
unique_sources = rng.permutation(np.unique(source_ids))
n_train = max(1, int(0.6 * len(unique_sources)))
n_calibration = max(1, int(0.2 * len(unique_sources)))
if n_train + n_calibration >= len(unique_sources):
    n_calibration = max(1, len(unique_sources) - n_train - 1)
train_sources = set(unique_sources[:n_train])
calibration_sources = set(unique_sources[n_train:n_train + n_calibration])
test_sources = set(unique_sources[n_train + n_calibration:])
train_indices = np.flatnonzero(np.isin(source_ids, list(train_sources)))

def one_observation_per_source(source_group):
    chosen = []
    for source_id in sorted(source_group):
        choices = np.flatnonzero(source_ids == source_id)
        chosen.append(int(rng.choice(choices)))
    return np.asarray(chosen, dtype=int)

calibration_indices = one_observation_per_source(calibration_sources)
test_indices = one_observation_per_source(test_sources)
sample_size = min(10_000, len(test_indices))
selected = np.sort(rng.choice(test_indices, size=sample_size, replace=False))
feature_matrix = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
model = make_pipeline(
    SimpleImputer(strategy='median'),
    RobustScaler(quantile_range=(10.0, 90.0)),
    IsolationForest(n_estimators=300, max_samples='auto', contamination='auto', random_state=SEED, n_jobs=-1),
)
t0 = time.time()
model.fit(feature_matrix.iloc[train_indices])
calibration_features = model[:-1].transform(feature_matrix.iloc[calibration_indices])
calibration_scores = -model[-1].decision_function(calibration_features)
threshold = float(np.quantile(calibration_scores, 0.99))
print(f'[PASS] Frozen 1% threshold: {threshold:.8f}; train={len(train_sources)}, calibration={len(calibration_sources)}, held-out={len(test_indices)}')

output_rows = []
batch_features = []
batch_metadata = []
def score_batch():
    if not batch_features:
        return
    batch_frame = pd.DataFrame(batch_features, columns=feature_columns)
    transformed = model[:-1].transform(batch_frame)
    scores = -model[-1].decision_function(transformed)
    for metadata, score in zip(batch_metadata, scores):
        metadata['anomaly_score'] = float(score)
        metadata['recovered_at_frozen_1pct_threshold'] = bool(score >= threshold)
        output_rows.append(metadata)
    batch_features.clear()
    batch_metadata.clear()

for source_pos, row_index in enumerate(selected):
    base_row = frame.iloc[row_index]
    base_sequence = np.asarray(sequences[row_index], dtype=np.float32)
    for family in FAMILIES:
        for amplitude in AMPLITUDES:
            injected = _inject(base_sequence, family, float(amplitude), rng)
            feature_values = base_row.to_dict()
            feature_values.update(_update_features(base_row, injected))
            batch_features.append({column: feature_values.get(column, np.nan) for column in feature_columns})
            batch_metadata.append({
                'source_id': base_row['source_id'],
                'observation_id': base_row['observation_id'],
                'sector': int(base_row['sector']),
                'camera': int(base_row['camera']),
                'ccd': int(base_row['ccd']),
                'injection_family': family,
                'amplitude_sigma': float(amplitude),
            })
            if len(batch_features) >= BATCH_SIZE:
                score_batch()
    if (source_pos + 1) % 500 == 0:
        print(f'Processed held-out sources: {source_pos + 1}/{len(selected)}; elapsed={time.time() - t0:.1f}s', flush=True)
score_batch()
raw = pd.DataFrame(output_rows)
raw_path = DATA / 'scores' / 'injection_recovery_rows.csv'
raw.to_csv(raw_path, index=False)

group_cols = ['sector', 'camera', 'ccd', 'injection_family', 'amplitude_sigma']
mapped = raw.groupby(group_cols, dropna=False).agg(
    injections=('recovered_at_frozen_1pct_threshold', 'size'),
    recovered=('recovered_at_frozen_1pct_threshold', 'sum'),
    recall=('recovered_at_frozen_1pct_threshold', 'mean'),
).reset_index()
z = 1.959963984540054
n = mapped['injections'].to_numpy(dtype=float)
p = mapped['recall'].to_numpy(dtype=float)
den = 1.0 + z * z / n
center = (p + z * z / (2.0 * n)) / den
half = z * np.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n))) / den
mapped['recall_wilson95_low'] = np.clip(center - half, 0.0, 1.0)
mapped['recall_wilson95_high'] = np.clip(center + half, 0.0, 1.0)
mapped['frozen_threshold_score'] = threshold
mapped['interpretation'] = 'synthetic feature-sequence injections on held-out TESS backgrounds; not full pixel-level instrument simulation'
map_path = OUT / 'day14_detector_blindspot_map.csv'
mapped.to_csv(map_path, index=False)

overall = raw.groupby(['injection_family', 'amplitude_sigma']).agg(
    injections=('recovered_at_frozen_1pct_threshold', 'size'),
    recall=('recovered_at_frozen_1pct_threshold', 'mean'),
).reset_index()
n_all = overall['injections'].to_numpy(dtype=float)
p_all = overall['recall'].to_numpy(dtype=float)
den_all = 1.0 + z * z / n_all
center_all = (p_all + z * z / (2.0 * n_all)) / den_all
half_all = z * np.sqrt((p_all * (1.0 - p_all) / n_all) + (z * z / (4.0 * n_all * n_all))) / den_all
overall['recall_wilson95_low'] = np.clip(center_all - half_all, 0.0, 1.0)
overall['recall_wilson95_high'] = np.clip(center_all + half_all, 0.0, 1.0)
overall_path = OUT / 'day14_detector_blindspot_overall.csv'
overall.to_csv(overall_path, index=False)

result = {
    'injections': int(len(raw)),
    'background_sources_sampled': int(frame.iloc[selected]['source_id'].nunique()),
    'train_unique_sources': int(len(train_sources)),
    'calibration_unique_sources': int(len(calibration_sources)),
    'test_unique_sources': int(len(test_sources)),
    'evaluation_protocol': 'same source-disjoint 60/20/20 split and frozen calibration-source 99th percentile as the Day 14 injection implementation; scoring batched for speed',
    'frozen_threshold_baseline_quantile': 0.99,
    'threshold_score': threshold,
    'injection_families': list(FAMILIES),
    'amplitudes_sigma': list(AMPLITUDES),
    'grouping': group_cols,
    'map_file': str(map_path),
    'scoring_batch_size': BATCH_SIZE,
    'scoring_seconds': float(time.time() - t0),
    'caveat': 'Sensitivity maps cover these injected templates and sampled held-out sector/camera/CCD backgrounds; they are not a full instrument blind-spot or pixel-level validation.',
}
(DATA / 'scores' / 'injection_recovery_run.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print('[PASS] Injection run finished')
print('Background sources sampled:', result['background_sources_sampled'])
print('Unique held-out test sources:', result['test_unique_sources'])
print('Injection rows:', len(raw))
print('Detector/family/amplitude bins:', len(mapped))
print('Frozen 1% calibration threshold:', threshold)
display(overall.sort_values(['injection_family', 'amplitude_sigma']))
display(mapped.sort_values('recall').head(15))
'''
notebook['cells'][2]['source'] = fast_cell.splitlines(keepends=True)
notebook['metadata']['kaggle'] = {'accelerator': 'None', 'isInternetEnabled': False}
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print(output_path)

