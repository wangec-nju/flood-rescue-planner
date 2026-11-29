"""Exploratory sensitivity to suspected unmarked Attachment 1 padding.

Reproduce with: .venv/bin/python -B tools/analyze_attachment1_padding.py
The existing padding-sensitivity.json is never overwritten. This analysis uses
frozen predictions and thresholds; it does not retrain or select a model.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import run_attachment1 as runner
import verify_attachment1 as verifier


def totals(rows):
    keys = [k for k, v in rows[0].items()
            if isinstance(v, (int, float)) and k != 'id']
    result = {k: sum(r[k] for r in rows) for k in keys}
    result['tile_count'] = len(rows)
    result['affected_tile_count'] = sum(r['suspected_padding_pixels'] > 0 for r in rows)
    result['pixel_fraction'] = result['suspected_padding_pixels'] / result['common_valid_pixels']
    result['area_fraction'] = result['suspected_padding_area_m2'] / result['common_valid_area_m2']
    return result


def main():
    root = ROOT
    out = root / 'results/attachment1-spatial'
    target = out / 'padding-sensitivity.json'
    if target.exists():
        raise RuntimeError('refuse overwriting existing sensitivity artifact')
    split = json.loads((root / 'problem/data/attachment1/split.json').read_text())
    run = json.loads((out / 'run.json').read_text())
    assert run['status'] == 'complete'
    models = runner.MODELS
    anomalies = verifier.ANOMALIES
    counts = {m: {'baseline': [], 'excluded': []} for m in models}
    details, training = [], []
    for row in sorted(split['tiles'], key=lambda r: r['id']):
        part = row['split']
        tile_id = int(row['id'])
        if part not in ('train', 'test') or (part == 'test' and tile_id in anomalies):
            continue
        image, mask, y, valid, area, profile, metadata = runner.read_tile(root, row)
        candidate = np.all(image[:4] == 0, axis=0) & (image[4] >= 254.5)
        padding = valid & candidate
        detail = {
            'id': tile_id, 'split': part, 'block': row['block'],
            'common_valid_pixels': int(valid.sum()),
            'common_valid_area_m2': float(area[valid].sum()),
            'suspected_padding_pixels': int(padding.sum()),
            'suspected_padding_area_m2': float(area[padding].sum()),
            'suspected_padding_positive_pixels': int((padding & (y == 1)).sum()),
            'suspected_padding_positive_area_m2': float(area[padding & (y == 1)].sum()),
            'remaining_valid_pixels': int((valid & ~padding).sum()),
        }
        if part == 'test':
            details.append(detail)
            for model in models:
                path = out / 'predictions' / f'{model}_f1' / f'{tile_id}.tif'
                with rasterio.open(path) as src:
                    pred = verifier.read_prediction(src, profile, valid)
                for key, support in [('baseline', valid), ('excluded', valid & ~padding)]:
                    if support.any():
                        count, _ = verifier.confusion(y, pred, support, area)
                    else:
                        count = np.zeros(4)
                    counts[model][key].append(count)
        else:
            candidates = np.flatnonzero(valid)
            seed = int(hashlib.sha256(f'{runner.SEED}:{tile_id}'.encode()).hexdigest()[:16], 16)
            chosen = np.random.default_rng(seed).choice(candidates, 512, replace=False)
            sample_padding = padding.ravel()[chosen]
            detail.update(
                sample_pixels=512,
                sample_suspected_padding_pixels=int(sample_padding.sum()),
                sample_suspected_padding_positive_pixels=int(
                    (sample_padding & (y.ravel()[chosen] == 1)).sum()),
            )
            training.append(detail)
    metrics = []
    for model in models:
        before = verifier.summarize(counts[model]['baseline'])
        after = verifier.summarize(counts[model]['excluded'])
        metrics.append({
            'model': model, 'op': 'f1',
            'threshold': run['selection'][model]['selected']['f1']['threshold'],
            'baseline_primary_168': before,
            'padding_excluded_primary_168': after,
            'delta_after_minus_before': {
                k: after[k] - before[k] if after[k] is not None and before[k] is not None else None
                for k in before
            },
        })
    record = {
        'status': 'complete',
        'analysis_type': 'exploratory input-domain sensitivity; not used for training, threshold selection, model selection, or alteration of frozen experiment',
        'rule': 'all four bilinearly warped optical channels equal 0 AND warped SAR DN >= 254.5, intersect original common-valid label domain',
        'interpretation': 'suspected unmarked padding only; no independent proof these pixels are missing data; removing them changes evaluation population',
        'test_population': 'fixed primary 168; excludes the nine label x-resolution anomalies',
        'operating_point': 'f1 validation-selected thresholds unchanged',
        'training_analysis': 'replay frozen per-tile SHA256(seed:id) 512 uniform samples without replacement; no retraining',
        'provenance': {
            'run_sha256': verifier.digest(out / 'run.json'),
            'split_sha256': verifier.digest(root / 'problem/data/attachment1/split.json'),
            'runner_sha256': verifier.digest(root / 'tools/run_attachment1.py'),
            'verifier_sha256': verifier.digest(root / 'tools/verify_attachment1.py'),
            'existing_verification_sha256': verifier.digest(out / 'verification.json'),
        },
        'test_totals': totals(details), 'train_totals': totals(training),
        'metrics': metrics, 'test_tiles': details, 'train_tiles': training,
    }
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({
        'test_totals': record['test_totals'], 'train_totals': record['train_totals'],
        'metrics': [
            {'model': r['model'], 'threshold': r['threshold'], **{
                key: {k: r[key][k] for k in ['f1', 'iou', 'tile_mae_km2']}
                for key in ['baseline_primary_168', 'padding_excluded_primary_168']
            }} for r in metrics
        ],
        'affected_test': [r for r in details if r['suspected_padding_pixels']],
        'output': str(target),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
