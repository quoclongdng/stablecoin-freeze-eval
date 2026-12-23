"""Cap sensitivity for the rules of g2_rules.py (reads saved scores; no retraining).
    python src/g2_rules_caps.py → <DATA>/g2/rules_caps.json
Ratios to floor 2 (raw-balance ranking, as in the paper); day bootstrap within folds, 2,000 replicates, seed 13."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import g2_rules_common as R
H = R.G2_DIR
T = pd.read_parquet(f"{H}/rules_test_scores.parquet"); BA = pd.read_parquet(f"{H}/rules_base_scores.parquet")
CAPS = {"1e5": 1e5, "1e6": 1e6, "1e7": 1e7, "none": None}
def sc(d, cap):
    c = d.usd_raw.values if cap is None else d.usd_raw.values.clip(max=cap)
    return c, {"floor2": d.bal_usdt.values, "gbdt51_p": d.p51.values, "gbdt51_ev": d.p51.values * c, "gbdt_iso_ev": d.p_iso.values * c + d.p_fit.values * 1e-12,
               "gbdt_sw_ev": d.p_sw.values * c, "logreg_p": d.p_lr.values, "logreg_ev": d.p_lr.values * c}
res = {}
# matched
y, t = T.y.values, T.tie.values
units = {f: [g.index.values for _, g in T[T.fold == f].groupby("D")] for f in range(1, 5)}
rng = np.random.default_rng(R.SEED)
tb = [{f: np.concatenate([units[f][i] for i in rng.integers(0, len(units[f]), len(units[f]))]) for f in range(1, 5)} for _ in range(R.B_BOOT)]
fi = {f: np.flatnonzero(T.fold.values == f) for f in range(1, 5)}
for cn, cap in CAPS.items():
    uc, S = sc(T, cap)
    for b in (0.01, 0.05):
        def rate(s, ixs):
            n = d = 0.0
            for f in range(1, 5):
                ix = ixs[f]; sel = R.top_idx_pct(s[ix], t[ix], b); n += (uc[ix][sel] * y[ix][sel]).sum(); d += (uc[ix] * y[ix]).sum()
            return n / d
        pt = {k: rate(v, fi) for k, v in S.items()}
        br = np.array([[rate(v, ib) for v in S.values()] for ib in tb]); f2 = list(S).index("floor2")
        res[f"matched_{cn}_{b}"] = {k: dict(usd=pt[k], R=pt[k] / pt["floor2"], R_ci95=R.ci95(br[:, i] / br[:, f2])) for i, k in enumerate(S)}
# base-rate per day
meta = BA.groupby(["fold", "D"]).size().reset_index()[["fold", "D"]]
byf = {f: np.flatnonzero(meta.fold.values == f) for f in range(1, 5)}
rng = np.random.default_rng(R.SEED)
boots = [np.concatenate([byf[f][rng.integers(0, len(byf[f]), len(byf[f]))] for f in range(1, 5)]) for _ in range(R.B_BOOT)]
groups = list(BA.groupby(["fold", "D"]))
for cn, cap in CAPS.items():
    uc, S = sc(BA, cap); K = list(S)
    for name, kind, arg in (("top_500", "k", 500), ("pct_0.01", "p", 0.01), ("pct_0.05", "p", 0.05)):
        mat = np.zeros((len(groups), len(K) + 1))
        for di, (_, G) in enumerate(groups):
            ix = G.index.values; w = BA.w.values[ix]; yy = BA.y.values[ix]; uu = uc[ix]; tt = BA.tie.values[ix]
            mat[di, -1] = (uu * yy).sum()
            for i, k in enumerate(K):
                sel = R.top_idx_topk(S[k][ix], tt, arg, w) if kind == "k" else R.top_idx_pct(S[k][ix], tt, arg, w)
                mat[di, i] = (uu[sel] * yy[sel]).sum()
        bs = np.array([mat[i].sum(0) for i in boots]); brr = bs[:, :-1] / bs[:, -1:]; tot = mat[:, -1].sum(); f2 = K.index("floor2")
        res[f"base_{cn}_{name}"] = {k: dict(usd=mat[:, i].sum() / tot, R=mat[:, i].sum() / mat[:, f2].sum(), R_ci95=R.ci95(brr[:, i] / brr[:, f2]),
                                            per_fold=[float(mat[byf[f], i].sum() / mat[byf[f], -1].sum()) for f in range(1, 5)]) for i, k in enumerate(K)}
json.dump(res, open(f"{H}/rules_caps.json", "w"), indent=1, default=float)
for k, v in res.items():
    print(k, " ".join(f"{m}={x['R']:.2f}[{x['R_ci95'][0]:.2f},{x['R_ci95'][1]:.2f}]" for m, x in v.items() if m != "floor2"))
