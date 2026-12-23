"""Value-aligned decision rules (Section 6 of the paper): 51 features, original hyperparameters, no selection pooled across folds.
In each fold: fit on the first 85% of the purged training window; calibrate or choose C on the last 15%.
Rules: primary GBDT ranked by probability; calibrated GBDT x value; value-weighted GBDT; L2 logistic regression (probability, and x value).
Evaluation as in g2_run.py (matched 1:10 set; base-rate set per day), day bootstrap within folds, 2,000 replicates, seed 13.
    python src/g2_rules.py → <DATA>/g2/rules.json, rules_test_scores.parquet, rules_base_scores.parquet
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
import g2_rules_common as R

OUT = f"{R.G2_DIR}/rules.json"


def main():
    rng_tie = np.random.default_rng(R.SEED)
    df = R.prep(pd.read_parquet(os.path.join(R.G2_DIR, "pairs.parquet")))
    df["y"] = (df.role == "pos").astype(int)
    df["usd_raw"] = np.where(df.token == "USDT", df.bal_usdt, df.bal_usdc).clip(min=0)
    df["usd"] = df["usd_raw"].clip(upper=R.CAP)
    df["tie"] = rng_tie.random(len(df))
    grp = dict(pd.read_parquet(os.path.join(R.G2_DIR, "groups.parquet")).values)
    nbr = pd.read_parquet(os.path.join(R.G2_DIR, "nbr.parquet"))
    u = df[df.token == "USDT"].copy()
    bounds = [pd.Timestamp(s) for s in R.STARTS] + [pd.Timestamp(R.END)]
    F = R.FULL; T_, B_ = [], []; info = {"folds": []}
    for j in range(4):
        s0, s1 = bounds[j], bounds[j + 1]
        te = u[u.role.isin(["pos", "neg"]) & (u.D >= s0) & (u.D < s1)].copy()
        tr = u[u.role.isin(["pos", "neg"]) & (u.D < s0 - pd.Timedelta(days=R.EMB))].copy()
        ba = u[((u.role == "base") | (u.role == "pos")) & (u.D >= s0) & (u.D < s1)].copy()
        tpos = set(te.address[te.y == 1]); gset = {grp[a] for a in tpos}
        drop = tr.address.map(lambda a: grp.get(a) in gset if a in grp else False)
        drop |= (tr.y == 0) & tr.address.isin(set(nbr.nbr[nbr.f_address.isin(tpos)]))
        drop |= tr.address.isin(set(te.address[te.y == 0]))
        tr = tr[~drop].copy()
        fit, val, cut = R.split_temporal_val(tr, 0.15)
        # calibrated GBDT: 51 features, original hyperparameters; isotonic regression on the validation slice
        m, it, _ = R.fit_gbdt_early_stop(fit, val, F, R.BASE_HP)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(m.predict_proba(val[F].values)[:, 1], val.y.values)
        m51 = R.fit_gbdt_g2_exact(tr, F)[0]  # primary model of the paper (ranked by probability)
        # value-weighted GBDT: positives weighted by min(balance, cap) normalised to mean 1; negatives weight 1
        def sw(d):
            w = np.ones(len(d)); p = d.y.values == 1
            w[p] = d.usd.values[p] / max(d.usd.values[p].mean(), 1e-9); return w
        msw, itw, _ = R.fit_gbdt_early_stop(fit, val, F, R.BASE_HP, sw_fit=sw(fit), sw_val=sw(val))
        # L2 logistic regression, C chosen by log-loss on the validation slice
        best = None
        for C in (0.01, 0.1, 1.0):
            lr = R.SignedLogLogistic(C=C).fit(fit[F].values, fit.y.values)
            ll = log_loss(val.y.values, lr.predict_proba(val[F].values)[:, 1], labels=[0, 1])
            if best is None or ll < best[0]: best = (ll, C, lr)
        lr = best[2]
        info["folds"].append(dict(fold=j + 1, val_cutoff=cut, n_fit=len(fit), n_val=len(val), gbdt_iter=it, sw_iter=itw, logreg_C=best[1]))
        for d, store in ((te, T_), (ba, B_)):
            o = d[["D", "y", "usd", "usd_raw", "tie", "bal_usdt"] + (["w"] if "w" in d and d is ba else [])].copy()
            o["fold"] = j + 1
            X = d[F].values
            o["p51"] = m51.predict_proba(X)[:, 1]
            o["p_fit"] = m.predict_proba(X)[:, 1]; o["p_iso"] = iso.predict(o["p_fit"].values)
            o["p_sw"] = msw.predict_proba(X)[:, 1]; o["p_lr"] = lr.predict_proba(X)[:, 1]
            store.append(o)
    T = pd.concat(T_).reset_index(drop=True); BA = pd.concat(B_).reset_index(drop=True)
    BA["w"] = BA["w"].fillna(1.0)
    T.to_parquet(f"{R.G2_DIR}/rules_test_scores.parquet"); BA.to_parquet(f"{R.G2_DIR}/rules_base_scores.parquet")
    capv = lambda d: d["usd_raw"].values.clip(max=R.CAP)
    def scores(d):
        c = capv(d)
        return {"floor2": d.bal_usdt.values, "gbdt51_p": d.p51.values,
                "gbdt_iso_ev": d.p_iso.values * c + d.p_fit.values * 1e-12,  # ties of the isotonic output broken by the raw probability
                "gbdt_sw_p": d.p_sw.values, "gbdt_sw_ev": d.p_sw.values * c,
                "logreg_p": d.p_lr.values, "logreg_ev": d.p_lr.values * c,
                "oracle": R.ceil_score(d.y.values, c)}
    K = list(scores(T.head(2)).keys()); res = {"info": info}
    # base-rate set, budget per day
    meta = BA.groupby(["fold", "D"]).size().reset_index()[["fold", "D"]]
    byf = {f: np.flatnonzero(meta.fold.values == f) for f in range(1, 5)}
    rng = np.random.default_rng(R.SEED)
    boots = [np.concatenate([byf[f][rng.integers(0, len(byf[f]), len(byf[f]))] for f in range(1, 5)]) for _ in range(R.B_BOOT)]
    sc = scores(BA); uc = capv(BA); groups = list(BA.groupby(["fold", "D"]))
    def summar(mat, fidx):
        tot = mat[:, -1].sum(); bs = np.array([mat[i].sum(0) for i in boots]); br = bs[:, :-1] / bs[:, -1:]
        f2 = K.index("floor2"); out = {}
        for i, k in enumerate(K):
            pt = mat[:, i].sum() / tot; rb = br[:, i] / br[:, f2]
            out[k] = dict(usd=pt, usd_ci95=R.ci95(br[:, i]), R=pt / (mat[:, f2].sum() / tot),
                          R_ci95=R.ci95(rb), R_ci975=[float(np.nanpercentile(rb, 1.25)), float(np.nanpercentile(rb, 98.75))],
                          per_fold=[float(mat[fidx[f], i].sum() / mat[fidx[f], -1].sum()) for f in range(1, 5)])
        return out
    for name, kind, arg in (("top_500", "k", 500), ("pct_0.01", "p", 0.01), ("pct_0.05", "p", 0.05)):
        mat = np.zeros((len(groups), len(K) + 1))
        for di, (_, G) in enumerate(groups):
            ix = G.index.values; w = BA.w.values[ix]; y = BA.y.values[ix]; uu = uc[ix]; t = BA.tie.values[ix]
            mat[di, -1] = (uu * y).sum()
            for i, k in enumerate(K):
                s = sc[k][ix]
                sel = R.top_idx_topk(s, t, arg, w) if kind == "k" else R.top_idx_pct(s, t, arg, w)
                mat[di, i] = (uu[sel] * y[sel]).sum()
        res[f"base_{name}"] = summar(mat, byf)
    # matched 1:10 set, day bootstrap within folds
    sc = scores(T); uc = capv(T); y = T.y.values; t = T.tie.values
    units = {f: [g.index.values for _, g in T[T.fold == f].groupby("D")] for f in range(1, 5)}
    rng = np.random.default_rng(R.SEED)
    tb = [{f: np.concatenate([units[f][i] for i in rng.integers(0, len(units[f]), len(units[f]))]) for f in range(1, 5)} for _ in range(R.B_BOOT)]
    fi = {f: np.flatnonzero(T.fold.values == f) for f in range(1, 5)}
    for b in (0.01, 0.05):
        def cap_rate(s, ixs):
            num = den = 0.0
            for f in range(1, 5):
                ix = ixs[f]; sel = R.top_idx_pct(s[ix], t[ix], b)
                num += (uc[ix][sel] * y[ix][sel]).sum(); den += (uc[ix] * y[ix]).sum()
            return num / den
        pt = {k: cap_rate(sc[k], fi) for k in K}
        br = np.array([[cap_rate(sc[k], ib) for k in K] for ib in tb]); f2 = K.index("floor2"); out = {}
        for i, k in enumerate(K):
            rb = br[:, i] / br[:, f2]
            out[k] = dict(usd=pt[k], usd_ci95=R.ci95(br[:, i]), R=pt[k] / pt["floor2"], R_ci95=R.ci95(rb),
                          R_ci975=[float(np.nanpercentile(rb, 1.25)), float(np.nanpercentile(rb, 98.75))])
        res[f"matched_pct_{b}"] = out
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, default=float)
    for k, v in res.items():
        if k == "info": print(v); continue
        print(k); [print(f"  {m:12s} usd={x['usd']:.4f} R={x['R']:.3f} CI95={[round(z,3) for z in x['R_ci95']]} CI97.5={[round(z,3) for z in x['R_ci975']]}") for m, x in v.items()]


if __name__ == "__main__":
    main()
