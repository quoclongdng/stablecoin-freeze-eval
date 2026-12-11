"""G2 — additional EXPLORATORY analyses (run after the primary results were seen; the gate is not reopened).
Pre-specified in the design document before running. Only saved scores are used; no retraining.
    python src/g2_extra.py     → <DATA>/g2/extra.json
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import params as P

OUT = f"{P.DATA}/g2"; CAP = 1e6; BUD = (0.01, 0.05); B = 2000; NPERM = 1000


def capture(score, y, usd, b, tie):
    order = np.lexsort((tie, -score)); top = order[:math.ceil(b * len(score))]
    return (usd[top] * y[top]).sum(), (usd * y).sum()


def q(x):
    x = np.asarray(x, float); return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def wauc(y, s, st):
    """Pooled AUC weighted by the number of positive-negative pairs in each stratum; also returns the per-stratum AUCs."""
    num = den = 0.0; per = []
    for k in np.unique(st):
        m = st == k; yk = y[m]; npos = yk.sum(); nneg = len(yk) - npos
        if npos == 0 or nneg == 0:
            per.append((int(k), None, int(npos), int(nneg))); continue
        a = roc_auc_score(yk, s[m]); w = npos * nneg
        num += a * w; den += w; per.append((int(k), float(a), int(npos), int(nneg)))
    return num / den, per


def main():
    rng = np.random.default_rng(P.SEED)
    T = pd.read_parquet(f"{OUT}/test_scores.parquet").reset_index(drop=True)
    T["D"] = pd.to_datetime(T["D"])
    y, usd, raw = T.y.values, T.usd.values, T.usd_raw.values
    tie = rng.random(len(T))
    S = {"pxbal_cap": T.s_gbdt.values * np.minimum(raw, CAP), "pxbal_raw": T.s_gbdt.values * raw,
         "gbdt": T.s_gbdt.values, "floor2": T.s_floor2.values}
    fold = T.fold.values
    days = {f: [g.index.values for _, g in T[T.fold == f].groupby("D")] for f in range(1, 5)}
    o = {"note": "exploratory, run after the G2 results were seen; criteria unchanged; FAIL stands"}

    # Comparison 1
    def pt(idx_by_fold, b):
        acc = {k: [0.0, 0.0] for k in S}; per = {k: [] for k in S}
        for f in range(1, 5):
            idx = idx_by_fold[f]
            for k in S:
                a = capture(S[k][idx], y[idx], usd[idx], b, tie[idx]); per[k].append(a[0] / a[1])
                acc[k][0] += a[0]; acc[k][1] += a[1]
        return {k: acc[k][0] / acc[k][1] for k in S}, per
    base_idx = {f: np.flatnonzero(fold == f) for f in range(1, 5)}
    c1 = {}
    for b in BUD:
        pl, per = pt(base_idx, b)
        Rp, Rf = {k: [] for k in ("pxbal_cap", "pxbal_raw")}, {k: [[] for _ in range(4)] for k in ("pxbal_cap", "pxbal_raw")}
        for _ in range(B):
            ib = {f: np.concatenate([days[f][i] for i in rng.integers(0, len(days[f]), len(days[f]))]) for f in range(1, 5)}
            bpl, bper = pt(ib, b)
            for k in Rp:
                Rp[k].append(bpl[k] / bpl["floor2"])
                for f in range(4):
                    Rf[k][f].append(bper[k][f] / bper["floor2"][f] if bper["floor2"][f] else np.nan)
        c1[f"budget_{b}"] = {"usd": pl, "usd_per_fold": per,
                             **{f"R_{k}_vs_floor2": {"pooled": pl[k] / pl["floor2"], "pooled_ci": q(Rp[k]),
                                                     "per_fold": [per[k][f] / per["floor2"][f] for f in range(4)],
                                                     "per_fold_ci": [q(Rf[k][f]) for f in range(4)]} for k in Rp}}
    o["compare1"] = c1

    # Comparison 2: AUC of p̂ within deciles of log balance at T (all candidates pooled)
    lb = np.log10(np.maximum(raw, 1.0))
    st = pd.qcut(lb, 10, labels=False, duplicates="drop")
    s = T.s_gbdt.values
    a0, per = wauc(y, s, st)
    allday = [ix for f in range(1, 5) for ix in days[f]]
    bs = []
    for _ in range(B):
        idx = np.concatenate([days[f][i] for f in range(1, 5) for i in rng.integers(0, len(days[f]), len(days[f]))])
        bs.append(wauc(y[idx], s[idx], st[idx])[0])
    null = []
    strata = [np.flatnonzero(st == k) for k in np.unique(st)]
    for _ in range(NPERM):
        yp = y.copy()
        for ix in strata:
            yp[ix] = rng.permutation(y[ix])
        null.append(wauc(yp, s, st)[0])
    null = np.array(null); ci = q(bs)
    verdict = ("discriminates beyond balance" if ci[0] > 0.55 else
               "does not discriminate beyond balance" if (ci[0] >= 0.45 and ci[1] <= 0.55) else "inconclusive")
    o["compare2"] = {"weighted_auc": a0, "ci": ci, "per_decile": [dict(zip(["decile", "auc", "n_pos", "n_neg"], r)) for r in per],
                     "decile_edges_log10_usd": [float(x) for x in np.quantile(lb, np.linspace(0, 1, 11))],
                     "perm_null_mean": float(null.mean()), "perm_null_95": q(null),
                     "perm_p_one_sided": float((1 + (null >= a0).sum()) / (1 + NPERM)), "verdict_preset_bounds": verdict,
                     "n_days": len(allday)}
    json.dump(o, open(f"{OUT}/extra.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(o, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
