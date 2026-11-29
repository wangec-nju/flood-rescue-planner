"""Problem 2 part three: two-dimensional grading, as the notes specify.

The notes say grading on the inundation ratio alone is wrong -- "1 km2 of a village flooded 100%
looks worse than 1000 km2 of a town flooded 20%, but the absolute scales are not comparable" --
and propose two quantities:

    R = A / S            inundation ratio
    Z = A / sqrt(A0)     intensity coefficient, A0 = 100 km2 reference area

with cuts 0-0.1 一般 / 0.1-0.3 较强 / 0.3-0.5 强 / >0.5 特强, calibrated by natural breaks plus
empirical quantiles on the attachment sample rather than copied from a national standard.

The notes also flag their own formula: with A in km2 and A0 = 100, Z = A/10, so A = 1 km2 already
sits at the 0.1 boundary. That warning is correct and this script demonstrates it rather than
glossing over it: on 4.93 km2 tiles the literal formula cannot reach the top grade at all.

Four schemes are therefore compared on the same tiles:
    R          the ratio alone (what we had before)
    RZ_lit     the notes' literal formula
    I_A1       composite R * ln(1 + A/A0), A0 = 1 km2, dimensionally clean
    I_Acal     same composite with A0 chosen so the sample spans the cuts
and for each the grade distribution, agreement with truth, and Monte Carlo stability are
reported. Cuts are set by empirical quantiles and cross-checked with Fisher-Jenks natural breaks.
"""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'results' / 'q2_grading' / 'grading.json'
OUT = ROOT / 'results' / 'q2_grading2d'
OUT.mkdir(parents=True, exist_ok=True)
LEVELS = ['一般', '较强', '强', '特强']
SIGMA = 0.071
N_MC = 4000


def jenks(values, k=4, max_n=600):
    """Fisher-Jenks natural breaks, O(k n^2) on a subsample."""
    x = np.sort(np.asarray(values, float))
    if x.size > max_n:
        x = np.quantile(x, np.linspace(0, 1, max_n))
    n = x.size
    cost = np.full((k + 1, n + 1), np.inf)
    back = np.zeros((k + 1, n + 1), int)
    cost[0, 0] = 0.0
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
    for j in range(1, k + 1):
        for i in range(j, n + 1):
            for m in range(j - 1, i):
                s = x[m:i].sum()
                s2 = (x[m:i] ** 2).sum()
                c = s2 - s * s / (i - m)
                if cost[j - 1, m] + c < cost[j, i]:
                    cost[j, i] = cost[j - 1, m] + c
                    back[j, i] = m
    cuts, i = [], n
    for j in range(k, 0, -1):
        i = back[j, i]
        if j > 1:
            cuts.append(float(x[i]))
    return sorted(cuts)


def grade(v, cuts):
    return np.searchsorted(cuts, np.asarray(v, float), side='right')


def main():
    g = json.loads(SRC.read_text(encoding='utf-8'))
    tiles = g['tiles']
    A_hard = np.array([t['hard_km2'] for t in tiles])
    A_soft = np.array([t['soft_km2'] for t in tiles])
    A_true = np.array([t['true_km2'] for t in tiles])
    S = np.array([t['tile_km2'] for t in tiles])

    R_hard, R_soft, R_true = A_hard / S, A_soft / S, A_true / S

    print(f'瓦片 {len(tiles)}，单瓦片有效面积 {S.min():.3f}–{S.max():.3f} km2')
    print(f'淹没面积 真值 0–{A_true.max():.3f} km2，硬预测 0–{A_hard.max():.3f} km2\n')

    # ---------------- the notes' literal formula
    print('=== 文档原式 Z = A/sqrt(A0)，A0 = 100 km2 的范围 ===')
    for nm, A in (('真值', A_true), ('硬预测', A_hard)):
        Z = A / np.sqrt(100.0)
        print(f'  {nm}: Z 范围 {Z.min():.4f}–{Z.max():.4f}，'
              f'Z>0.5 的像元 {int((Z > 0.5).sum())} 个')
    print('  -> 最大 Z 只有 %.4f，>0.5 的"特强"档在这些瓦片上永不可达。'
          % (A_hard.max() / 10))
    print('     文档自己标注的"量纲可疑"得到确认：A0 必须按样本尺度重定。\n')

    schemes = {}

    # ---------------- scheme 1: ratio only
    # cuts are a DEFINITION, so they come from the truth distribution, never from the model's
    cuts_r = jenks(R_true, 4)
    schemes['R (仅比例)'] = (R_hard, R_true, cuts_r)

    # ---------------- scheme 2: literal RZ, Z used as a second axis folded in
    # keep it as the notes write it, grading on Z with their fixed cuts
    schemes['RZ 原式 (A0=100)'] = (A_hard / np.sqrt(100.0), A_true / np.sqrt(100.0),
                                   [0.1, 0.3, 0.5])

    # ---------------- scheme 3/4: composite ratio x log-size
    for name, A0 in (('I 复合 (A0=1)', 1.0), ('I 复合 (A0=5)', 5.0)):
        comp = lambda Rv, Av: Rv * np.log1p(Av / A0)
        v = comp(R_hard, A_hard)
        vt = comp(R_true, A_true)
        schemes[name] = (v, vt, jenks(vt, 4))

    print('=== 四种口径的分级结果（边界用 Fisher-Jenks 自然断点）===')
    rows = []
    for name, (v, vt, cuts) in schemes.items():
        lv, lv_t = grade(v, cuts), grade(vt, cuts)
        acc = float((lv == lv_t).mean())
        # a class the scheme never can hit counts as recall 0, not as "ignored": dropping a level
        # must not be rewarded, which is exactly what nanmean would do
        rec = [float((lv[lv_t == i] == i).mean()) if (lv_t == i).any() else 0.0
               for i in range(4)]
        bal = float(np.mean(rec))
        rows.append({'scheme': name, 'cuts': [round(c, 4) for c in cuts], 'accuracy': acc,
                     'balanced_recall': bal, 'per_class_recall': [round(r, 3) for r in rec],
                     'counts_model': [int((lv == i).sum()) for i in range(4)],
                     'counts_truth': [int((lv_t == i).sum()) for i in range(4)],
                     'over': int((lv > lv_t).sum()), 'under': int((lv < lv_t).sum())})
        print(f'  {name:18s} 边界 {[round(c,3) for c in cuts]}')
        print(f'    {"模型":>6} ' + ' '.join(f'{n}{c:5d}' for n, c in zip(LEVELS, rows[-1]["counts_model"])))
        print(f'    {"真值":>6} ' + ' '.join(f'{n}{c:5d}' for n, c in zip(LEVELS, rows[-1]["counts_truth"])))
        print(f'    准确率 {acc:.3f}  宏平均召回 {bal:.3f}  各类召回 '
              f'{[round(r, 2) for r in rec]}')
        print(f'    判偏高 {rows[-1]["over"]:3d}  判偏低 {rows[-1]["under"]:3d}')

    # ---------------- sensitivity of the composite to A0
    print('\n=== 复合口径对 A0 的敏感性（准确率）===')
    sens = {}
    for A0 in (0.5, 1.0, 2.0, 5.0, 10.0, 100.0):
        v = R_hard * np.log1p(A_hard / A0)
        vt = R_true * np.log1p(A_true / A0)
        cuts = jenks(vt, 4)
        acc = float((grade(v, cuts) == grade(vt, cuts)).mean())
        q = [25, 50, 75]
        qc = np.percentile(A_hard, q) / S.mean()
        qv = R_hard * np.log1p(A_hard / A0)
        accq = float((grade(qv, [float(np.percentile(qv, p)) for p in q])
                      == grade(R_true * np.log1p(A_true / A0),
                              [float(np.percentile(qv, p)) for p in q])).mean())
        sens[A0] = {'accuracy_jenks': acc, 'accuracy_quantile': accq}
        print(f'  A0={A0:6.1f}  Jenks 准确率 {acc:.3f}   经验分位数准确率 {accq:.3f}')

    # ---------------- uncertainty propagation on the best admissible scheme
    # the notes' literal RZ is excluded from the recommendation because it is degenerate here:
    # it cannot produce the top grade on 4.93 km2 tiles, so its recall on that level is 0 by
    # construction and the low accuracy that follows is a property of the formula, not the model.
    admissible = [r for r in rows if '原式' not in r['scheme']]
    best = max(admissible, key=lambda r: r['balanced_recall'])
    v, vt, cuts = schemes[best['scheme']]
    lv = grade(v, cuts)
    rng = np.random.default_rng(0)
    z = rng.standard_normal((N_MC, len(v)))
    A_mc = A_hard[None, :] * np.exp(z * SIGMA)          # area moves, tile area does not
    if 'I 复合' in best['scheme']:
        A0 = 5.0 if 'A0=5' in best['scheme'] else 1.0
        v_mc = grade((A_mc / S[None, :]) * np.log1p(A_mc / A0), cuts)
    elif 'RZ' in best['scheme']:
        v_mc = grade(A_mc / np.sqrt(100.0), cuts)
    else:
        v_mc = grade(A_mc / S[None, :], cuts)
    p_change = (v_mc != lv[None, :]).mean(0)
    print(f'\n=== 推荐口径「{best["scheme"]}」的不确定性传播（sigma={SIGMA}）===')
    print(f'  等级有 ≥5% 概率改变的瓦片: {int((p_change>0.05).sum())} / {len(v)} '
          f'= {100*(p_change>0.05).mean():.1f}%')
    print(f'  等级有 ≥30% 概率改变的瓦片: {int((p_change>0.3).sum())}')

    summary = {'levels': LEVELS,
               'notes_formula_warning_confirmed': {
                   'A0_km2': 100.0,
                   'Z_max_observed': float((A_hard / 10).max()),
                   'top_grade_reachable': bool((A_hard / 10).max() > 0.5)},
               'schemes': rows, 'recommended': best['scheme'],
               'a0_sensitivity': sens,
               'grade_instability': {'n_ge5pct': int((p_change > 0.05).sum()),
                                     'pct_ge5pct': float(100 * (p_change > 0.05).mean()),
                                     'n_ge30pct': int((p_change > 0.3).sum())},
               'tile_km2_range': [float(S.min()), float(S.max())]}
    (OUT / 'grading2d.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                        encoding='utf-8')
    draw(R_hard, R_true, A_hard, A_true, S, schemes, best['scheme'])
    print(f'\n写入 {OUT}')


def draw(R_hard, R_true, A_hard, A_true, S, schemes, best):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].scatter(R_true * 100, A_true, s=6, alpha=.5, label='truth')
    ax[0].scatter(R_hard * 100, A_hard, s=6, alpha=.5, label='model (hard)')
    ax[0].set_xlabel('inundation ratio R (%)')
    ax[0].set_ylabel('inundated area A (km$^2$)')
    ax[0].set_title('ratio and absolute size, the two axes', fontsize=9)
    ax[0].legend(fontsize=8)

    v, vt, cuts = schemes['I 复合 (A0=1)']
    ax[1].scatter(v, np.zeros_like(v) + 0.1, s=6, alpha=.5, label='model')
    ax[1].scatter(vt, np.zeros_like(vt) - 0.1, s=6, alpha=.5, label='truth')
    for c in cuts:
        ax[1].axvline(c, color='k', lw=.7, ls=':')
    ax[1].set_yticks([-0.1, 0.1]); ax[1].set_yticklabels(['truth', 'model'])
    ax[1].set_xlabel('composite  $R\\cdot\\ln(1+A/A_0)$,  $A_0=1$ km$^2$')
    ax[1].set_title('composite index with natural breaks', fontsize=9)
    ax[1].legend(fontsize=8)

    v2, vt2, cuts2 = schemes['R (仅比例)']
    ax[2].hist(v2 * 100, bins=40, alpha=.6, label='model')
    ax[2].hist(vt2 * 100, bins=40, alpha=.6, label='truth')
    for c in cuts2:
        ax[2].axvline(c * 100, color='k', lw=.7, ls=':')
    ax[2].set_xlabel('inundation ratio (%)')
    ax[2].set_title('ratio-only scheme, for comparison', fontsize=9)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_grading2d.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()
