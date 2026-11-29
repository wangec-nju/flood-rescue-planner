"""Posthoc attribution diagnostics of frozen Attachment1 models (no fitting).
Run: MPLCONFIGDIR=.cache/matplotlib .venv/bin/python tools/analyze_attachment1_attribution.py
All threshold exploration is diagnostic, including explicit test-label oracle use;
no output is an official replacement score or evidence of causality/land-cover error.
"""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
import csv
import hashlib
import json
import math
import time
from collections import defaultdict
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import run_attachment1 as official

ROOT = official.ROOT
OUT = ROOT / 'results/attachment1-attribution'
SOURCE = ROOT / 'results/attachment1-spatial'
NAMES = ('lgb_sar', 'lgb_fusion', 'lgb_sar_context', 'lgb_fusion_context')
SEED = 20261128
SAMPLE = 2048
GRID = official.THRESHOLDS


def div(a, b):
    return float(a / b) if b else None


def dump_csv(name, rows):
    official.write_csv(OUT / name, rows)


def confusion_fields(c, suffix='pixels'):
    tp, fp, fn, tn = c
    return {**{f'{k}_{suffix}': float(v) if suffix != 'pixels' else int(round(v))
               for k, v in zip(('tp', 'fp', 'fn', 'tn'), c)},
            'precision': div(tp, tp+fp), 'recall': div(tp, tp+fn),
            'fpr': div(fp, fp+tn), 'fnr': div(fn, tp+fn),
            'f1': div(2*tp, 2*tp+fp+fn)}


def main():
    started = time.perf_counter()
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Refuse nonempty output: {OUT}')
    OUT.mkdir(parents=True, exist_ok=True)
    run = json.loads((SOURCE / 'run.json').read_text())
    protocol = json.loads((ROOT / 'attachment1_protocol.json').read_text())
    split = json.loads((ROOT / official.BASE / 'split.json').read_text())
    official.check_protocol(protocol)
    excluded = set(protocol['primary_test_exclude_ids'])
    rows = sorted((r for r in split['tiles'] if r['split'] in ('train', 'val', 'test')
                   and not (r['split'] == 'test' and int(r['id']) in excluded)), key=lambda r: int(r['id']))
    tracked = [ROOT / 'tools/analyze_attachment1_attribution.py', ROOT / 'tools/run_attachment1.py',
               ROOT / 'tools/benchmark_core.py', ROOT / 'attachment1_protocol.json',
               ROOT / official.BASE / 'split.json', SOURCE / 'run.json', SOURCE / 'summary.csv']
    tracked += [SOURCE / 'models' / f'{n}.txt' for n in NAMES]
    hashes = {str(p.relative_to(ROOT)): official.sha(p) for p in tracked}
    for path, expected in run['start_hashes'].items():
        if official.sha(ROOT / path) != expected:
            raise RuntimeError(f'Frozen source differs from official run: {path}')
    models = {n: lgb.Booster(model_file=str(SOURCE / 'models' / f'{n}.txt')) for n in NAMES}
    data_hashes = {}
    domains = defaultdict(lambda: {'tiles': 0, 'pixels': 0, 'positive': 0, 'area': 0., 'positive_area': 0.,
                                   'optical_sum': np.zeros((2, 4)), 'class_count': np.zeros(2, dtype=np.int64),
                                   'samples': [], 'sample_labels': []})
    scores = defaultdict(list)
    sample_y = defaultdict(list)
    # Each tile stores all 19 thresholds, both exact pixel and geodesic area counts.
    counts = defaultdict(list)
    pixel_counts = defaultdict(list)
    score_sums = defaultdict(lambda: np.zeros(3))
    calibration = defaultdict(lambda: np.zeros((10, 3)))
    tile_rows = []
    for number, row in enumerate(rows, 1):
        for path in official.paths(int(row['id'])).values():
            value = official.sha(ROOT / path)
            if value != run['data_sha256'][str(path)]:
                raise RuntimeError(f'Data differs from frozen run: {path}')
            data_hashes[str(path)] = value
        image, mask, y, valid, area, _, _ = official.read_tile(ROOT, row)
        key = (row['region'], row['split'])
        yy = y[valid]
        aa = area[valid]
        candidates = np.flatnonzero(valid)
        seed = int(hashlib.sha256(f'{SEED}:attribution:{row["id"]}'.encode()).hexdigest()[:16], 16)
        picked = np.random.default_rng(seed).choice(len(candidates), min(SAMPLE, len(candidates)), replace=False)
        chosen = candidates[picked]
        d = domains[key]
        d['tiles'] += 1
        d['pixels'] += len(yy)
        d['positive'] += int(yy.sum())
        d['area'] += float(aa.sum())
        d['positive_area'] += float(aa[yy == 1].sum())
        for c in (0, 1):
            d['class_count'][c] += int((yy == c).sum())
            d['optical_sum'][c] += image[:4, valid][:, yy == c].sum(axis=1, dtype=np.float64)
        d['samples'].append(image[4].ravel()[chosen])
        d['sample_labels'].append(y.ravel()[chosen])
        features = official.feature_stack(image, mask)
        xx = features[mask]
        for name, model in models.items():
            full_score = np.full(mask.shape, np.nan)
            full_score[mask] = model.predict(xx[:, official.FEATURE_COLUMNS[name]], num_threads=4)
            ss = full_score[valid]
            skey = (*key, name)
            scores[skey].append(ss[picked])
            sample_y[skey].append(yy[picked])
            cc = official.threshold_counts(full_score, y, valid, area, GRID)
            pc = official.threshold_counts(full_score, y, valid, np.ones(y.shape), GRID)
            counts[skey].append(cc)
            pixel_counts[skey].append(pc)
            score_sums[skey] += [len(ss), ss.sum(), np.square(ss-yy).sum()]
            bins = np.minimum((ss*10).astype(int), 9)
            calibration[skey][:, 0] += np.bincount(bins, minlength=10)
            calibration[skey][:, 1] += np.bincount(bins, weights=ss, minlength=10)
            calibration[skey][:, 2] += np.bincount(bins, weights=yy, minlength=10)
            if name == 'lgb_fusion' and row['split'] == 'test':
                i = run['selection'][name]['selected']['f1']['index']
                tp, fp, fn, tn = cc[i]
                tile_rows.append(dict(id=int(row['id']), region=row['region'], block=row['block'],
                                      fp_km2=float(fp/1e6), fn_km2=float(fn/1e6),
                                      error_km2=float((fp+fn)/1e6), evaluated_km2=float(cc[i].sum()/1e6),
                                      positive_pixels=int(yy.sum()), evaluated_pixels=len(yy),
                                      positive_km2=float((tp+fn)/1e6), threshold=float(GRID[i])))
        if number % 20 == 0 or number == len(rows):
            print(f'{number}/{len(rows)} tiles; elapsed {time.perf_counter()-started:.1f}s', flush=True)
    region_distribution = []
    for (region, part), d in sorted(domains.items()):
        ss, yy = np.concatenate(d['samples']), np.concatenate(d['sample_labels'])
        item = dict(region=region, split=part, tile_count=d['tiles'], evaluated_pixels=d['pixels'],
                    positive_pixels=d['positive'], positive_fraction=d['positive']/d['pixels'],
                    positive_area_fraction=d['positive_area']/d['area'], evaluated_km2=d['area']/1e6,
                    sample_count=len(yy), sample_positive=int(yy.sum()), sample_positive_fraction=float(yy.mean()))
        for c in (0, 1):
            selected = ss[yy == c]
            item[f'class_{c}_sar_dn_quantiles_05_25_50_75_95'] = np.quantile(selected, [.05,.25,.5,.75,.95]).tolist() if len(selected) else None
            item[f'class_{c}_optical_means'] = (d['optical_sum'][c]/d['class_count'][c]).tolist() if d['class_count'][c] else None
        region_distribution.append(item)
    metric_rows, threshold_rows, calibration_rows, continuous_rows = [], [], [], []
    np.savez_compressed(OUT / 'uniform_samples.npz', **{
        '_'.join(key) + '_scores': np.concatenate(values) for key, values in scores.items()}, **{
        '_'.join(key) + '_labels': np.concatenate(values) for key, values in sample_y.items()})
    for skey in sorted(counts):
        region, part, name = skey
        cc, pc = np.array(counts[skey]), np.array(pixel_counts[skey])
        ss, yy = np.concatenate(scores[skey]), np.concatenate(sample_y[skey])
        n, score_sum, squared_sum = score_sums[skey]
        auc = float(roc_auc_score(yy, ss)) if len(np.unique(yy)) == 2 else None
        ap = float(average_precision_score(yy, ss)) if yy.sum() else None
        for op in official.OPS:
            i = run['selection'][name]['selected'][op]['index']
            met = dict(region=region, split=part, model=name, operating_point=op, threshold=float(GRID[i]),
                       tile_count=len(cc), evaluated_pixels=int(n), **confusion_fields(pc[:, i].sum(axis=0)),
                       roc_auc_sample=auc, average_precision_sample=ap, sample_count=len(yy), sample_positive=int(yy.sum()),
                       sample_prevalence=float(yy.mean()), mean_score_full=float(score_sum/n), brier_full=float(squared_sum/n))
            met.update({f'area_{k}':v for k,v in confusion_fields(cc[:, i].sum(axis=0), 'm2').items()})
            met['tile_area_mae_km2'] = float(np.abs(cc[:, i, 1]-cc[:, i, 2]).mean()/1e6)
            metric_rows.append(met)
        for b, (bn, bs, by) in enumerate(calibration[skey]):
            calibration_rows.append(dict(region=region, split=part, model=name, bin_lower=b/10, bin_upper=(b+1)/10,
                                         count=int(bn), mean_score=div(bs,bn), observed_positive_fraction=div(by,bn)))
        if part != 'test':
            continue
        # Continuous test-label oracle on the *same* uniform non-balanced sample.
        # Compare frozen, 19-grid and unique-score choices on that sample only.
        pp, rr, tt = precision_recall_curve(yy, ss, drop_intermediate=False)
        ff = np.divide(2*pp[:-1]*rr[:-1], pp[:-1]+rr[:-1], out=np.zeros(len(tt)), where=(pp[:-1]+rr[:-1]) > 0)
        best = int(np.argmax(ff))
        frozen_t = run['selection'][name]['selected']['f1']['threshold']
        sample_grid = []
        for t in GRID:
            pred = ss >= t
            tp = int(np.sum(pred & (yy == 1)))
            fp = int(np.sum(pred & (yy == 0)))
            fn = int(np.sum(~pred & (yy == 1)))
            sample_grid.append(div(2*tp, 2*tp+fp+fn) or 0.)
        grid_i = int(np.argmax(sample_grid))
        for source, threshold in [('frozen_global_validation', frozen_t),
                                  ('TEST_SAMPLE_GRID_ORACLE_NON_DEPLOYABLE', float(GRID[grid_i])),
                                  ('TEST_SAMPLE_CONTINUOUS_ORACLE_NON_DEPLOYABLE', float(tt[best]))]:
            pred = ss >= threshold
            c = [np.sum(pred & (yy==1)), np.sum(pred & (yy==0)), np.sum(~pred & (yy==1)), np.sum(~pred & (yy==0))]
            continuous_rows.append(dict(region=region, model=name, threshold_source=source,
                                        threshold=float(threshold), sample_count=len(yy), sample_positive=int(yy.sum()),
                                        sample_prevalence=float(yy.mean()), **confusion_fields(c, 'sample_pixels'),
                                        test_label_selection=source.startswith('TEST'),
                                        weighting='uniform per-tile sample; unweighted pixel F1; not full geodesic-area F1'))
        val = np.array(counts[(region, 'val', name)])
        val_chosen, _ = official.select_thresholds(val)
        oracle_chosen, _ = official.select_thresholds(cc)
        for op in official.OPS:
            alternatives = [('frozen_global_validation', run['selection'][name]['selected'][op]['index']),
                            ('posthoc_region_validation', val_chosen[op]),
                            ('TEST_ORACLE_NON_DEPLOYABLE', oracle_chosen[op])]
            for source, i in alternatives:
                met = official.summarize(cc[:, i])
                threshold_rows.append(dict(region=region, model=name, objective=op, threshold_source=source,
                                           threshold=float(GRID[i]), test_label_selection=source.startswith('TEST'),
                                           test_tiles=len(cc), f1=met['f1'], precision=met['precision'], recall=met['recall'],
                                           tile_mae_km2=met['tile_mae_km2'], fp_km2=met['fp_m2']/1e6,
                                           fn_km2=met['fn_m2']/1e6, relative_area_bias=met['relative_area_bias']))
    concentrations = []
    for region in ('all', 'east', 'west'):
        subset = [r for r in tile_rows if region == 'all' or r['region'] == region]
        k = math.ceil(len(subset)*.1)
        out = dict(region=region, tiles=len(subset), top_decile_tile_count=k,
                   total_fp_km2=sum(r['fp_km2'] for r in subset), total_error_km2=sum(r['error_km2'] for r in subset))
        for field in ('fp_km2', 'error_km2'):
            ordered = sorted(subset, key=lambda r:r[field], reverse=True)
            total = sum(r[field] for r in ordered)
            out[f'top10pct_{field}_share'] = div(sum(r[field] for r in ordered[:k]), total)
            out[f'top20_{field}_share'] = div(sum(r[field] for r in ordered[:20]), total)
        concentrations.append(out)
    dump_csv('region_metrics.csv', metric_rows)
    dump_csv('threshold_diagnostic.csv', threshold_rows)
    dump_csv('continuous_sample_oracle.csv', continuous_rows)
    dump_csv('calibration.csv', calibration_rows)
    dump_csv('fusion_test_tiles.csv', sorted(tile_rows, key=lambda r:r['fp_km2'], reverse=True))
    dump_csv('fusion_top20_fp.csv', sorted(tile_rows, key=lambda r:r['fp_km2'], reverse=True)[:20])
    plot(region_distribution, calibration_rows)
    for path, value in hashes.items():
        if official.sha(ROOT / path) != value:
            raise RuntimeError(f'Source changed during diagnostic: {path}')
    # Recheck every consumed raster after analysis, as in the frozen benchmark.
    for path, value in data_hashes.items():
        if official.sha(ROOT / path) != value:
            raise RuntimeError(f'Data changed during diagnostic: {path}')
    report = dict(status='complete', analysis_type='posthoc exploratory frozen-model diagnostic',
                  limitations=['Associations do not establish causality, true land cover, label error, or event generalization.',
                               'Test oracle uses test labels, cannot select models/thresholds or be a deployable result.',
                               'Region-validation thresholds are retrospective exploratory diagnostics, not new official scores.',
                               'Training metrics are resubstitution diagnostics, not held-out performance.',
                               'ROC AUC alone can obscure sparse-positive errors; AP and prevalence are reported together.',
                               'Uniform per-tile samples estimate an equal-tile mixture; differing valid tile sizes can differ from full-pixel weighting.'],
                  sampling=dict(seed=SEED, samples_per_tile=SAMPLE, method='SHA256(seed:attribution:tile_id) numpy default_rng; uniform without replacement; no balancing',
                                sampled='SAR DN quantiles and ROC AUC/AP only', full_population='class prevalence, optical means, confusion, threshold objectives, Brier, mean scores, calibration bins',
                                ap_definition='sklearn.average_precision_score: sum over distinct score thresholds of recall increments times precision; stepwise AP, not trapezoidal PR AUC'),
                  threshold_grid=GRID.tolist(), tie_break='lowest threshold', excluded_test_ids=sorted(excluded),
                  region_distribution=region_distribution, region_metrics=metric_rows, threshold_diagnostic=threshold_rows,
                  continuous_sample_oracle=continuous_rows,
                  fusion_error_concentration=concentrations,
                  source_sha256=hashes, consumed_data_sha256=data_hashes,
                  consumed_data_manifest_sha256=hashlib.sha256(json.dumps(data_hashes,sort_keys=True).encode()).hexdigest(),
                  source_hashes_unchanged_after_execution=True, elapsed_seconds=time.perf_counter()-started,
                  output_sha256={p.name:official.sha(p) for p in OUT.iterdir() if p.is_file()})
    official.save_json(OUT / 'attribution.json', report)
    print(json.dumps({'status':'complete','elapsed_seconds':report['elapsed_seconds'], 'concentration': concentrations}), flush=True)


def plot(distributions, calibration_rows):
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(14,10), constrained_layout=True)
    colors = {'east':'#1976b9', 'west':'#d35400'}
    ax = axes[0,0]
    for j, region in enumerate(('east','west')):
        vals = [next(r for r in distributions if r['region']==region and r['split']==s) for s in ('train','val','test')]
        bars = ax.bar(np.arange(3)+(j-.5)*.34, [r['positive_fraction']*100 for r in vals], width=.34,color=colors[region],label=region)
        ax.bar_label(bars,fmt='%.2f%%',fontsize=9,padding=3)
    ax.set(xticks=range(3),xticklabels=['Train','Validation','Test (exclude 9)'],ylabel='Positive reference pixels (%)',title='A. Full-pixel reference prevalence')
    ax.legend()
    ax = axes[0,1]
    labels = []
    for k,r in enumerate(sorted(distributions,key=lambda r:(r['region'], ['train','val','test'].index(r['split'])))):
        labels.append(f"{r['region']} {r['split']}")
        for c, marker, delta in ((0,'o',-.13),(1,'s',.13)):
            q = r[f'class_{c}_sar_dn_quantiles_05_25_50_75_95']
            x = k+delta
            ax.plot([x,x],[q[0],q[4]],color=colors[r['region']],alpha=.45)
            ax.plot([x,x],[q[1],q[3]],color=colors[r['region']],lw=4)
            ax.plot(x,q[2],marker,color=colors[r['region']],mfc='white' if c==0 else colors[r['region']],ms=7,label=f'Class {c}' if k==0 else None)
    ax.set(xticks=range(6),xticklabels=labels,ylabel='SAR DN after official alignment',title='B. Class-conditional DN: median / IQR / 5–95%')
    ax.tick_params(axis='x',labelrotation=25)
    ax.legend()
    for ax, part, letter in ((axes[1,0],'val','C'),(axes[1,1],'test','D')):
        ax.plot([0,1],[0,1],'--',color='.5',label='Perfect reliability')
        for region in ('east','west'):
            rs=[r for r in calibration_rows if r['model']=='lgb_fusion' and r['split']==part and r['region']==region and r['count']]
            ax.plot([r['mean_score'] for r in rs],[r['observed_positive_fraction'] for r in rs],'-o',color=colors[region],label=region)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean frozen raw-fusion score (10 bins)',ylabel='Observed positive fraction',title=f'{letter}. Full-pixel reliability: {part}')
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle('Attachment 1 | Posthoc frozen-model diagnostic\nAssociations only; test excludes 9 protocol anomalies; no retraining',fontsize=15)
    fig.savefig(OUT/'diagnostic.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
