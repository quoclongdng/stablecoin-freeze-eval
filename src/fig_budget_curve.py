"""Figure 2: share of frozen USD (capped at 1 million) caught at a given review budget, pooled set, four folds combined.
Redrawn from saved scores (no retraining):
    python src/fig_budget_curve.py → figures/Fig2_budget_curve.{pdf,png}, <DATA>/g2/fig2_points.json
Check: values at 1% and 5% must match results.json / extra.json (printed at the end).
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import params as P
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAP = 1e6
OUT = f"{P.DATA}/g2"
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")


def pooled(T, col, b):
    num = den = 0.0
    for _, g in T.groupby("fold"):
        order = np.lexsort((g.tie.values, -g[col].values))
        top = order[:math.ceil(b * len(g))]
        u, y = g.usd.values, g.y.values
        num += (u[top] * y[top]).sum(); den += (u * y).sum()
    return num / den


def main():
    T = pd.read_parquet(f"{OUT}/test_scores_rerun.parquet")
    T["s_pxbal"] = T.s_gbdt * np.minimum(T.usd_raw, CAP)
    budgets = np.round(np.arange(0.0025, 0.1001, 0.0025), 4)
    series = {"s_ceil": "Oracle ceiling", "s_floor2": "Floor 2: balance at T", "s_gbdt": "GBDT (probability)",
              "s_pxbal": "GBDT prob. × capped balance (exploratory)", "s_floor1": "Floor 1: construction features"}
    pts = {k: [pooled(T, k, b) for b in budgets] for k in series}
    json.dump({"budgets": budgets.tolist(), **pts}, open(f"{OUT}/fig2_points.json", "w"), indent=1)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    sty = {"s_ceil": ("#555555", ":"), "s_floor2": ("#D55E00", "-"), "s_gbdt": ("#0072B2", "-"),
           "s_pxbal": ("#009E73", "--"), "s_floor1": ("#999999", "-.")}
    for k, lab in series.items():
        c, ls = sty[k]
        ax.plot(budgets * 100, pts[k], color=c, ls=ls, lw=1.2, label=lab)
    for b in (1, 5):
        ax.axvline(b, color="#cccccc", lw=0.5, zorder=0)
    ax.set_xlabel("Review budget (% of candidates)")
    ax.set_ylabel("Share of capped frozen USD captured")
    ax.set_xlim(0, 10); ax.set_ylim(0, 1)
    ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(f"{FIG}/Fig2_budget_curve.pdf"); fig.savefig(f"{FIG}/Fig2_budget_curve.png", dpi=600)
    for b in (0.01, 0.05):
        print(b, {k: round(pooled(T, k, b), 3) for k in series})


if __name__ == "__main__":
    main()
