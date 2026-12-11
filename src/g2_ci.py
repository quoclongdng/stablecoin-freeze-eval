"""Additional confidence intervals from saved scores (pre-specified plan, written before running). No retraining.
    python src/g2_ci.py → <DATA>/g2/ci_extra.json
1. Difference in AUC-PR GBDT − floor 2 (pooled set), bootstrap by day within fold, 2,000 replicates, seed 13.
2. Table 6: ratios GBDT/floor 2 and p̂×min(balance, cap)/floor 2 at 1%, 5%, four caps, same bootstrap.
3. Label shuffling: USD@1% with 200 different tie-breaking keys.
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import params as P
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

OUT = f"{P.DATA}/g2"; B = 2000
CAPS = {"1e5": 1e5, "1e6": 1e6, "1e7": 1e7, "none": np.inf}


def cap_pool(fold_idx, score, y, usd, tie, b):
    num = den = 0.0
    for idx in fold_idx:
        s, yy, u, t = score[idx], y[idx], usd[idx], tie[idx]
        order = np.lexsort((t, -s)); top = order[:math.ceil(b * len(idx))]
        num += (u[top] * yy[top]).sum(); den += (u * yy).sum()
    return num / den


def q(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    rng = np.random.default_rng(P.SEED)
    T = pd.read_parquet(f"{OUT}/test_scores_rerun.parquet").reset_index(drop=True)
    y, raw, tie = T.y.values, T.usd_raw.values, T.tie.values
    sg, sf = T.s_gbdt.values, T.s_floor2.values
    folds = [np.where(T.fold.values == f)[0] for f in range(1, 5)]
    days = [[np.where((T.fold.values == f) & (T.D.values == d))[0] for d in np.unique(T.D.values[T.fold.values == f])] for f in range(1, 5)]
    usd = {k: np.minimum(raw, c) for k, c in CAPS.items()}
    sp = {k: sg * np.minimum(raw, c) for k, c in CAPS.items()}

    def apdiff(idx):
        if y[idx].sum() == 0 or y[idx].sum() == len(idx): return np.nan
        return average_precision_score(y[idx], sg[idx]) - average_precision_score(y[idx], sf[idx])

    o = {"plan": "pre-specified plan (written before running)", "B": B, "seed": P.SEED}
    pt = [apdiff(ix) for ix in folds]
    o["aucpr_diff"] = {"point_per_fold": pt, "point_mean": float(np.mean(pt))}
    caps_pt = {k: {b: {"gbdt": cap_pool(folds, sg, y, usd[k], tie, b) / cap_pool(folds, sf, y, usd[k], tie, b),
                       "pxbal": cap_pool(folds, sp[k], y, usd[k], tie, b) / cap_pool(folds, sf, y, usd[k], tie, b)}
                   for b in (0.01, 0.05)} for k in CAPS}
    bd = [[] for _ in range(4)]; bm = []
    bc = {k: {b: {"gbdt": [], "pxbal": []} for b in (0.01, 0.05)} for k in CAPS}
    for _ in range(B):
        ib = []
        for f in range(4):
            pick = rng.integers(0, len(days[f]), len(days[f]))
            ib.append(np.concatenate([days[f][i] for i in pick]))
        dd = [apdiff(ix) for ix in ib]
        for f in range(4): bd[f].append(dd[f])
        bm.append(np.nanmean(dd))
        for k in CAPS:
            for b in (0.01, 0.05):
                fl = cap_pool(ib, sf, y, usd[k], tie, b)
                bc[k][b]["gbdt"].append(cap_pool(ib, sg, y, usd[k], tie, b) / fl if fl else np.nan)
                bc[k][b]["pxbal"].append(cap_pool(ib, sp[k], y, usd[k], tie, b) / fl if fl else np.nan)
    o["aucpr_diff"]["ci_per_fold"] = [q(x) for x in bd]; o["aucpr_diff"]["ci_mean"] = q(bm)
    o["caps"] = {k: {f"budget_{b}": {m: {"point": caps_pt[k][b][m], "ci": q(bc[k][b][m])} for m in ("gbdt", "pxbal")}
                     for b in (0.01, 0.05)} for k in CAPS}
    # 3. label shuffling with 200 different tie-breaking keys
    ss, u1 = T.s_shuffle.values, usd["1e6"]
    alt = [cap_pool(folds, ss, y, u1, rng.random(len(T)), 0.01) for _ in range(200)]
    o["shuffle_tie_sensitivity"] = {"original": cap_pool(folds, ss, y, u1, tie, 0.01), "min": float(min(alt)), "max": float(max(alt)),
                                    "p2.5_97.5": q(alt), "mean": float(np.mean(alt))}
    json.dump(o, open(f"{OUT}/ci_extra.json", "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps(o, indent=1, default=float))


if __name__ == "__main__":
    main()
