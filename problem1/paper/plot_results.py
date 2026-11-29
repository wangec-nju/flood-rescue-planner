"""Render the paper's figures from the bundled GF-3B assessment and siting outputs."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
RESULTS = ROOT / "problem4" / "results"
FIGURES = PAPER / "figures"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def coordinates(cohort):
    return cohort["cx"] / 1000, cohort["cy"] / 1000


def plot_rank_stability(ranking):
    top = ranking.nsmallest(12, "rank_topsis").iloc[::-1]
    fig, (ax, compare) = plt.subplots(1, 2, figsize=(7.2, 3.9), layout="constrained")
    y = np.arange(len(top))
    ax.hlines(y, top["rank_p05"], top["rank_p95"], color="#79a9a1", linewidth=2)
    ax.scatter(top["rank_topsis"], y, color="#153b5b", s=16, zorder=3)
    ax.axvline(20, color="#a54328", linestyle=":", linewidth=1)
    ax.set(yticks=y, yticklabels=top["unit_id"], xlabel="TOPSIS rank",
           title="(a) Rank intervals for the leading cells")

    count = len(ranking)
    compare.plot((1, count), (1, count), color="#718289", linewidth=1)
    compare.scatter(ranking["rank_topsis"], ranking["rank_vikor"], c="#236b72",
                    s=7, alpha=0.55)
    compare.set(xlabel="TOPSIS rank", ylabel="VIKOR rank",
                title="(b) Ranking method agreement", aspect="equal")
    fig.savefig(FIGURES / "fig_q4_ranking.pdf")
    plt.close(fig)


def plot_siting(units, siting):
    opened = units.set_index("unit_id").loc[siting["opened"]]
    affected = units.loc[units["flood_km2"] > 0]
    demand = affected.loc[affected["pop_in_flood_proxy"] > 0]
    fig, ax = plt.subplots(figsize=(6.7, 5.2), layout="constrained")
    ax.scatter(*coordinates(units), s=6, marker="s", color="#e7eced", label="Reference grid")
    ax.scatter(*coordinates(affected), s=8, marker="s", color="#88bac6",
               label="Intersects candidate inundation")
    ax.scatter(*coordinates(demand),
               s=np.clip(np.sqrt(demand["pop_in_flood_proxy"]) * 4, 9, 115),
               facecolors="none", edgecolors="#186679", linewidths=0.7, label="Demand proxy")
    ax.scatter(*coordinates(opened), s=115, marker="*", color="#b04520",
               edgecolors="white", linewidths=0.6, zorder=4, label="Selected depot cell")
    offsets = {"u50049": (4, 0), "u50069": (7, 4), "u34046": (4, 7),
               "u44061": (3, -11), "u27042": (-28, 6), "u51064": (-27, -14)}
    for unit_id, cell in opened.iterrows():
        ax.annotate(unit_id, (cell["cx"] / 1000, cell["cy"] / 1000),
                    xytext=offsets.get(unit_id, (4, 4)), textcoords="offset points",
                    fontsize=8, zorder=5)
    ax.set(xlabel="Easting (km)", ylabel="Northing (km)", aspect="equal")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.savefig(FIGURES / "fig_q5_siting.pdf")
    plt.close(fig)


def plot_coverage(sweep, metrics):
    fig, (budget, radius) = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained",
                                         sharey=True)
    tested = [point for point in sweep["curve"] if point["success"]]
    budget.plot([point["budget"] for point in tested],
                [point["expected_coverage_pct"] for point in tested], "o-", color="#236b72")
    budget.axvline(metrics["budget_at_saturation"], color="#a54328", linestyle=":")
    budget.set(xlabel="Maximum depot count", ylabel="Coverage (%)", ylim=(25, 100),
               title="(a) Budget sweep at 15 km")
    radius.plot([15, 20, 25, 30], [metrics["coverage_ceiling_r15_pct"],
                metrics["coverage_r20_pct"], metrics["coverage_r25_pct"],
                metrics["coverage_r30_pct"]], "o-", color="#236b72")
    radius.set(xlabel="Network service radius (km)", title="(b) Reachability ceiling")
    for ax in (budget, radius):
        ax.grid(axis="y", color="#dce5e7")
        ax.set_axisbelow(True)
    fig.savefig(FIGURES / "fig_q5_coverage.pdf")
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    ranking = pd.read_csv(RESULTS / "p4_mcdm2_gf3" / "ranking.csv")
    units = pd.read_csv(RESULTS / "p4_units_gf3" / "units.csv")
    siting = read_json(RESULTS / "p5_full_gf3" / "siting_full.json")
    sweep = read_json(RESULTS / "p5_sweep_gf3" / "sweep.json")
    bundle = read_json(ROOT / "contracts" / "result_bundle.json")
    plot_rank_stability(ranking)
    plot_siting(units, siting)
    plot_coverage(sweep, bundle["q5"]["metrics"])


if __name__ == "__main__":
    main()
