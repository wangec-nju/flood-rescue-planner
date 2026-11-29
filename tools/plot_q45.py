"""Figures for the Q4/Q5 framework run; reads only the committed result tables."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRADE_COLORS = {1: '#dfe6ea', 2: '#9fc3d8', 3: '#4a89b8', 4: '#1d4e77'}


def read(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default='results/q45-framework-v1')
    ap.add_argument('--output', default='results/q45-framework-v1/figures')
    args = ap.parse_args()
    run, out = ROOT / args.run, ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run / 'summary.json').read_text())
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    # Figure 1: Q4 score surface and grade composition
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={'width_ratios': [1.35, 1]})
    ax = axes[0]
    reg = {r['region_id']: r for r in read(ROOT / 'results/hengzhou-q234-v2/q23/regions.csv')}
    cells = read(run / 'q4_scores_O13.csv')
    scored = [c for c in cells if c['score'] != '']
    na = [c for c in cells if c['score'] == '']
    x0 = min(float(r['x_min']) for r in reg.values()) / 1000
    y0 = min(float(r['y_min']) for r in reg.values()) / 1000
    ax.scatter([float(reg[c['region_id']]['x_min']) / 1000 - x0 + .5 for c in na],
               [float(reg[c['region_id']]['y_min']) / 1000 - y0 + .5 for c in na],
               c='#e8e8e8', s=6, label='not scored (population unknown)')
    import matplotlib.patches as mpatches
    for g in (1, 2, 3, 4):
        sel = [c for c in scored if str(c['grade']) == str(g)]
        if not sel:
            continue
        ax.scatter([float(reg[c['region_id']]['x_min']) / 1000 - x0 + .5 for c in sel],
                   [float(reg[c['region_id']]['y_min']) / 1000 - y0 + .5 for c in sel],
                   c=GRADE_COLORS[g], s=8, label=f'grade {g}')
    ax.set(xlabel='easting offset from grid origin (km)', ylabel='northing offset (km)',
           title='A. O13 grade map, fixed 1-km grid', aspect='equal')
    handles = [mpatches.Patch(color='#e8e8e8', label='not scored'),
               *[mpatches.Patch(color=GRADE_COLORS[g], label=f'grade {g}') for g in (1, 2, 3, 4)]]
    ax.legend(handles=handles, loc='lower left', fontsize=8)
    ax = axes[1]
    names = list(summary['q4'])
    width = .8 / len(names)
    for k, name in enumerate(names):
        counts = summary['q4'][name]['grade_counts']
        vals = [counts[str(g)] for g in (1, 2, 3, 4)]
        ax.bar(np.arange(4) + k * width - .4 + width / 2, vals, width=width, label=name,
               color=plt.cm.viridis(k / max(1, len(names) - 1)))
    ax.set(xticks=np.arange(4), xticklabels=['1 low', '2', '3', '4 extreme'],
           ylabel='cells', title='B. Grade composition within scored cohort')
    ax.legend(fontsize=8, title='scenario')
    deg = [n for n in names if summary['q4'][n]['grading']['degenerate']]
    if deg:
        ax.text(.02, .95, ', '.join(deg) + ': score degenerate, not graded', transform=ax.transAxes,
                fontsize=8, color='#c65332', va='top')
    fig.suptitle('Q4 reduced-indicator assessment (candidate extents, not observed impact)', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / 'q4_assessment.png', dpi=170)
    fig.savefig(out / 'q4_assessment.svg')
    plt.close(fig)

    # Figure 2: allocation outcome and the coverage/equity frontier
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={'width_ratios': [1.2, 1]})
    allo = read(run / 'q5_allocation.csv')
    regions = {r['region_id']: r for r in read(ROOT / 'results/hengzhou-q234-v2/q23/regions.csv')}
    ax = axes[0]
    x0 = min(float(r['x_min']) for r in regions.values()) / 1000
    y0 = min(float(r['y_min']) for r in regions.values()) / 1000
    reach = [a for a in allo if np.isfinite(float(a['travel_minutes']))]
    unreach = [a for a in allo if not np.isfinite(float(a['travel_minutes']))]
    for group, color, label in ((reach, None, 'reachable'), (unreach, '#c65332', 'cut off from depot')):
        xs = [float(regions[a['region_id']]['x_min']) / 1000 - x0 + .5 for a in group]
        ys = [float(regions[a['region_id']]['y_min']) / 1000 - y0 + .5 for a in group]
        if color is None:
            sc = ax.scatter(xs, ys, c=[float(a['coverage_ratio']) for a in group],
                            cmap='viridis', s=9, vmin=0, vmax=1, label=label)
        else:
            ax.scatter(xs, ys, c=color, s=9, marker='x', label=label)
    depot = int(summary['q5']['depot_node'])
    nodes = np.load(ROOT / 'results/hengzhou-q234-v2/roadgraph/roadgraph_numeric.npz')['nodes_xy']
    ax.plot(nodes[depot, 0] / 1000 - x0, nodes[depot, 1] / 1000 - y0, marker='*', ms=13,
            color='#f2c14e', markeredgecolor='black', ls='none', label='declared depot')
    ax.set(xlabel='easting offset (km)', ylabel='northing offset (km)', aspect='equal',
           title='A. Supply plan on the 1-km grid (O13, 50% of demand)')
    plt.colorbar(sc, ax=ax, shrink=.8, label='share of demand served')
    ax.legend(loc='lower left', fontsize=8)
    ax = axes[1]
    rows = read(run / 'q5_frontier.csv')
    styles = {'max_volume': ('o', 'fill what you can'),
              'min_time': ('s', 'nearest first'),
              'min_shortfall': ('^', 'equalise the worst cell')}
    norm = plt.Normalize(0.2, 0.8)
    for policy, (marker, label) in styles.items():
        sub = [r for r in rows if r['policy'] == policy]
        sc2 = ax.scatter([float(r['mean_time_served']) for r in sub],
                         [float(r['gini']) for r in sub], marker=marker, s=55,
                         c=[float(r['supply_fraction']) for r in sub], cmap='viridis',
                         norm=norm, edgecolor='white', linewidth=.6, label=label)
    plt.colorbar(sc2, ax=ax, shrink=.85, label='share of demand funded')
    ax.set(xlabel='demand-weighted travel time of served cells (min)',
           ylabel='Gini of per-cell coverage',
           title='B. Same volume, three allocation policies')
    ax.legend(fontsize=8, loc='center right')
    fig.suptitle('Q5 relief-supply allocation: volume is not the only constraint', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / 'q5_allocation.png', dpi=170)
    fig.savefig(out / 'q5_allocation.svg')
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
