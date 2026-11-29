"""Problem 2: report the grading rule as a set, not as a headline number from a different rule.

The paper introduced I = R*ln(1 + A/A0) as the reported size-aware rule, then quoted an instability
figure that had been computed for the proportion-only rule R. The two are not interchangeable: the
logarithm amplifies area error at small A, so the same perturbation gives a different answer.

This script recomputes the cross-grade probability for every admissible scheme under one shared
perturbation, selects a primary by a stated rule, and writes the cuts, balanced recall, accuracy and
instability together so they cannot drift apart again.

Selection rule, stated because the previous one was implicit: among schemes whose balanced recall is
within 0.01 of the best, take the highest accuracy. Ranking on balanced recall alone is decided by
noise -- R beat I(A0=5) by 0.8681 against 0.8661 -- and that coin flip silently chose the scheme
whose instability was then quoted for the other.
"""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'results' / 'q2_grading' / 'grading.json'
PREV = ROOT / 'results' / 'q2_grading2d' / 'grading2d.json'
OUT = ROOT / 'results' / 'q2_grading2d'
SIGMA = 0.071
N_MC = 4000
TOL_RECALL = 0.01


def grade(v, cuts):
    return np.searchsorted(cuts, np.asarray(v, float), side='right')


def main():
    g = json.loads(SRC.read_text(encoding='utf-8'))
    tiles = g['tiles']
    A_hard = np.array([t['hard_km2'] for t in tiles])
    A_true = np.array([t['true_km2'] for t in tiles])
    S = np.array([t['tile_km2'] for t in tiles])
    prev = json.loads(PREV.read_text(encoding='utf-8'))

    schemes = {}
    for r in prev['schemes']:
        name = r['scheme']
        if '原式' in name:
            continue                      # degenerate: top level unreachable, recall 0 by design
        if name.startswith('R (仅比例)'):
            f = lambda A: A / S
            f_t = lambda A: A / S
        else:
            A0 = 5.0 if 'A0=5' in name else 1.0
            f = lambda A, a0=A0: (A / S) * np.log1p(A / a0)
            f_t = lambda A, a0=A0: (A / S) * np.log1p(A / a0)
        schemes[name] = {'apply': f, 'apply_true': f_t, 'cuts': np.array(r['cuts']),
                         'accuracy': r['accuracy'], 'balanced_recall': r['balanced_recall']}

    # one shared perturbation for every scheme, so the numbers are comparable
    rng = np.random.default_rng(0)
    z = rng.standard_normal((N_MC, len(A_hard)))
    A_mc = A_hard[None, :] * np.exp(z * SIGMA)

    print(f'扰动 sigma={SIGMA}, MC={N_MC}，瓦片 {len(A_hard)}\n')
    print(f'{"口径":22s} {"切点":38s} {"平衡召回":>8s} {"准确率":>8s} {"≥5%跨级":>9s} {"≥30%":>7s}')
    for name, s in schemes.items():
        cuts = s['cuts']
        lv = grade(s['apply'](A_hard), cuts)
        lv_mc = grade(s['apply'](A_mc), cuts)
        p = (lv_mc != lv[None, :]).mean(0)
        n5 = int((p > 0.05).sum())
        n30 = int((p > 0.3).sum())
        s.update({'n_ge5pct': n5, 'pct_ge5pct': 100 * n5 / len(p), 'n_ge30pct': n30})
        print(f'{name:22s} {str([round(float(c),4) for c in cuts]):38s} '
              f'{s["balanced_recall"]:8.4f} {s["accuracy"]:8.4f} '
              f'{n5:4d}/{len(p):<4d} {n30:7d}')

    best_br = max(s['balanced_recall'] for s in schemes.values())
    pool = [k for k, s in schemes.items() if s['balanced_recall'] >= best_br - TOL_RECALL]
    primary = max(pool, key=lambda k: schemes[k]['accuracy'])
    print(f'\n平衡召回最高 {best_br:.4f}，±{TOL_RECALL} 内候选 {pool}')
    print(f'按"召回相当取准确率更高"选定主口径: {primary}')

    out = {'levels': prev['levels'], 'sigma': SIGMA, 'n_mc': N_MC,
           'perturbation': 'area multiplied by exp(sigma*N(0,1)); tile area held fixed',
           'selection_rule': (f'balanced recall within {TOL_RECALL} of the best, then highest '
                              f'accuracy; ranking on balanced recall alone is decided by noise'),
           'primary': primary,
           'schemes': {k: {'cuts': [round(float(c), 4) for c in v['cuts']],
                           'balanced_recall': round(v['balanced_recall'], 4),
                           'accuracy': round(v['accuracy'], 4),
                           'n_ge5pct': v['n_ge5pct'], 'pct_ge5pct': round(v['pct_ge5pct'], 2),
                           'n_ge30pct': v['n_ge30pct'], 'n_tiles': int(len(A_hard))}
                       for k, v in schemes.items()},
           'notes_formula_warning_confirmed': prev['notes_formula_warning_confirmed'],
           'old_headline_defect': {
               'quoted_pct': 7.48, 'quoted_for': 'R (仅比例)',
               'primary_pct': round(schemes[primary]['pct_ge5pct'], 2),
               'why': 'the text introduced the composite but quoted the proportion-only instability'}}
    (OUT / 'grading_set.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                          encoding='utf-8')
    p = schemes[primary]
    print(f'\n主口径 {primary}: 切点 {out["schemes"][primary]["cuts"]}  '
          f'平衡召回 {p["balanced_recall"]:.4f}  ≥5% 跨级 {p["pct_ge5pct"]:.2f}% '
          f'({p["n_ge5pct"]}/{len(A_hard)})')
    print(f'写入 {OUT / "grading_set.json"}')


if __name__ == '__main__':
    main()
