"""Figures for the ensemble Q4/Q5 run: plan comparison and grade stability."""
import argparse, csv, json, os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default='results/q45-robust-v1')
    ap.add_argument('--output', default=None)
    args = ap.parse_args()
    run = ROOT / args.run
    out = Path(args.output) if args.output else run / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads((run / 'summary.json').read_text())
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    q = d['q5']
    plans = {'ensemble (this work)': q['robust']}
    plans |= {k: v for k, v in q['baselines'].items()}
    names = list(plans)
    mean = [plans[n]['mean_coverage'] for n in names]
    worst = [plans[n]['worst_coverage'] for n in names]
    y = np.arange(len(names))
    ax = axes[0]
    ax.barh(y - .2, mean, height=.4, color='#1d4e77', label='mean over seven scenarios')
    ax.barh(y + .2, worst, height=.4, color='#c65332', label='worst scenario')
    ax.set(yticks=y, yticklabels=names, xlabel='share of servable demand served',
           title='A. One supply, eight plans')
    ax.invert_yaxis(); ax.legend(fontsize=8, loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False)
    for i, (m, w) in enumerate(zip(mean, worst)):
        ax.text(m + .008, i - .2, f'{m:.2f}', va='center', fontsize=7)
        ax.text(w + .008, i + .2, f'{w:.2f}', va='center', fontsize=7)
    ax.set_xlim(0, .60)

    ax = axes[1]
    rows = list(csv.DictReader((run / 'q4_robust.csv').open()))
    keep = np.array([float(r['grade_keep_share']) for r in rows])
    ax.hist(keep, bins=np.arange(0, 1.05, .1), color='#48785c', edgecolor='white')
    ax.axvline(float(np.median(keep)), color='#c65332', lw=1.4,
               label=f'median {np.median(keep):.2f}')
    ax.set(xlabel='share of scenarios agreeing with the ensemble grade',
           ylabel='cells', title='B. How stable is a grade?')
    ax.legend(fontsize=8)
    fig.suptitle('Q4/Q5 under seven disagreeing candidate scenarios '
                 f'({d["claim_status"]})', fontsize=12)
    fig.text(.5, .01, 'Candidate extents, not observed inundation; each plan is evaluated on '
                      'all scenarios, including those it ignores.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .03, 1, .94))
    fig.savefig(out / 'q45_ensemble.png', dpi=170)
    fig.savefig(out / 'q45_ensemble.svg')
    print(out)


if __name__ == '__main__':
    main()
