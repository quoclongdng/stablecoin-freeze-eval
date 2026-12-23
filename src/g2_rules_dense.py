"""Score the rules of g2_rules.py on the dense base-rate set (g2_dense.py: full 5% hash sample, weight 65536/3277 ≈ 20 per address).
    python src/g2_rules_dense.py           → <DATA>/g2/rules_dense_scores.parquet, g2/rules_dense.json
    python src/g2_rules_dense.py --eval    → re-evaluate from saved scores (uses g2/contracts.parquet from g2_contracts.py if present)
Models, fit/validation split and purging are those of g2_rules.py. Also reports a prior-shift variant, odds(p) x value:
the limit of a Bayes prior correction when the population base rate is small relative to the 1:10 matched training set."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
import g2_rules_common as R
H = R.G2_DIR; SC = f"{H}/rules_dense_scores.parquet"; W_S = 65536 / 3277


def score():
    df = R.prep(pd.read_parquet(os.path.join(R.G2_DIR, "pairs.parquet"))); df["y"] = (df.role == "pos").astype(int)
    df["usd"] = df.bal_usdt.clip(lower=0).clip(upper=R.CAP)
    grp = dict(pd.read_parquet(os.path.join(R.G2_DIR, "groups.parquet")).values); nbr = pd.read_parquet(os.path.join(R.G2_DIR, "nbr.parquet"))
    u = df[df.token == "USDT"].copy()
    dn = pd.read_parquet(os.path.join(R.G2_DIR, "base_dense.parquet")); dn["role"] = "base"; dn["token"] = "USDT"
    dn = R.prep(dn); dn["y"] = 0; dn["w"] = W_S
    b = [pd.Timestamp(s) for s in R.STARTS] + [pd.Timestamp(R.END)]; F = R.FULL; out = []; info = []
    for j in range(4):
        s0, s1 = b[j], b[j + 1]
        te = u[u.role.isin(["pos", "neg"]) & (u.D >= s0) & (u.D < s1)]
        tr = u[u.role.isin(["pos", "neg"]) & (u.D < s0 - pd.Timedelta(days=R.EMB))].copy()
        tpos = set(te.address[te.y == 1]); gset = {grp[a] for a in tpos}
        drop = tr.address.map(lambda a: grp.get(a) in gset if a in grp else False)
        drop |= (tr.y == 0) & tr.address.isin(set(nbr.nbr[nbr.f_address.isin(tpos)]))
        drop |= tr.address.isin(set(te.address[te.y == 0]))
        tr = tr[~drop].copy(); fit, val, _ = R.split_temporal_val(tr, 0.15)
        m, it, _ = R.fit_gbdt_early_stop(fit, val, F, R.BASE_HP)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(m.predict_proba(val[F].values)[:, 1], val.y.values)
        m51 = R.fit_gbdt_g2_exact(tr, F)[0]
        def sw(d):
            w = np.ones(len(d)); p = d.y.values == 1; w[p] = d.usd.values[p] / max(d.usd.values[p].mean(), 1e-9); return w
        msw, _, _ = R.fit_gbdt_early_stop(fit, val, F, R.BASE_HP, sw_fit=sw(fit), sw_val=sw(val))
        best = None
        for C in (0.01, 0.1, 1.0):
            lr = R.SignedLogLogistic(C=C).fit(fit[F].values, fit.y.values)
            ll = log_loss(val.y.values, lr.predict_proba(val[F].values)[:, 1], labels=[0, 1])
            if best is None or ll < best[0]: best = (ll, C, lr)
        lr = best[2]; info.append(dict(fold=j + 1, logreg_C=best[1], gbdt_iter=it))
        pos = u[(u.role == "pos") & (u.D >= s0) & (u.D < s1)].copy(); pos["w"] = 1.0
        d = pd.concat([dn[(dn.D >= s0) & (dn.D < s1)], pos], ignore_index=True)
        X = d[F].values; o = d[["address", "D", "y", "w", "bal_usdt"]].copy(); o["fold"] = j + 1
        o["p51"] = m51.predict_proba(X)[:, 1]; o["p_fit"] = m.predict_proba(X)[:, 1]; o["p_iso"] = iso.predict(o.p_fit.values)
        o["p_sw"] = msw.predict_proba(X)[:, 1]; o["p_lr"] = lr.predict_proba(X)[:, 1]
        out.append(o); print("fold", j + 1, len(o), int(o.y.sum()), flush=True)
    BA = pd.concat(out, ignore_index=True); BA["usd_raw"] = BA.bal_usdt.clip(lower=0)
    BA["tie"] = np.random.default_rng(R.SEED).random(len(BA))
    BA.to_parquet(SC); json.dump(info, open(f"{H}/rules_dense_info.json", "w"))


def evaluate(BA, tag, res):
    c = BA.usd_raw.values.clip(max=R.CAP); od = lambda p: np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))
    S = {"floor2": BA.bal_usdt.values, "gbdt51_p": BA.p51.values, "gbdt51_ev": BA.p51.values * c,
         "gbdt_iso_ev": BA.p_iso.values * c + BA.p_fit.values * 1e-12, "gbdt_sw_ev": BA.p_sw.values * c,
         "logreg_p": BA.p_lr.values, "logreg_ev": BA.p_lr.values * c,
         "gbdt51_odds_ev": od(BA.p51.values) * c, "gbdt_iso_odds_ev": od(BA.p_iso.values) * c + BA.p_fit.values * 1e-12,
         "gbdt_sw_odds_ev": od(BA.p_sw.values) * c, "logreg_odds_ev": od(BA.p_lr.values) * c, "oracle": R.ceil_score(BA.y.values, c)}
    K = list(S); BA = BA.reset_index(drop=True)
    g = BA.groupby(["fold", "D"], sort=True).indices; keys = list(g); folds = np.array([k[0] for k in keys])
    byf = {f: np.flatnonzero(folds == f) for f in range(1, 5)}
    rng = np.random.default_rng(R.SEED)
    boots = [np.concatenate([byf[f][rng.integers(0, len(byf[f]), len(byf[f]))] for f in range(1, 5)]) for _ in range(R.B_BOOT)]
    y = BA.y.values; w = BA.w.values; t = BA.tie.values
    for name, kind, arg in (("top_500", "k", 500), ("top_100", "k", 100), ("pct_0.01", "p", 0.01), ("pct_0.05", "p", 0.05)):
        mat = np.zeros((len(keys), len(K) + 1)); npos = np.zeros((len(keys), len(K))); nneg = np.zeros((len(keys), len(K)))
        for di, k in enumerate(keys):
            ix = g[k]; mat[di, -1] = (c[ix] * y[ix]).sum()
            for i, kk in enumerate(K):
                sel = R.top_idx_topk(S[kk][ix], t[ix], arg, w[ix]) if kind == "k" else R.top_idx_pct(S[kk][ix], t[ix], arg, w[ix])
                mat[di, i] = (c[ix][sel] * y[ix][sel]).sum(); npos[di, i] = y[ix][sel].sum(); nneg[di, i] = (y[ix][sel] == 0).sum()
        bs = np.array([mat[i].sum(0) for i in boots]); br = bs[:, :-1] / bs[:, -1:]; tot = mat[:, -1].sum(); f2 = K.index("floor2")
        o = {}
        for i, kk in enumerate(K):
            rb = br[:, i] / br[:, f2]
            o[kk] = dict(usd=mat[:, i].sum() / tot, R=mat[:, i].sum() / mat[:, f2].sum(), R_ci95=R.ci95(rb),
                         R_ci998=[float(np.nanpercentile(rb, 0.1)), float(np.nanpercentile(rb, 99.9))],
                         per_fold=[float(mat[byf[f], i].sum() / mat[byf[f], -1].sum()) for f in range(1, 5)],
                         pos_selected=int(npos[:, i].sum()), usd_selected_capped=float(mat[:, i].sum()), neg_per_day_median=float(np.median(nneg[:, i])))
        res[f"{tag}_{name}"] = o
        print(tag, name, " ".join(f"{kk}={v['R']:.2f}[{v['R_ci95'][0]:.2f},{v['R_ci95'][1]:.2f}]n{v['pos_selected']}" for kk, v in o.items() if kk != "floor2"), "| floor", round(o["floor2"]["usd"], 4), o["floor2"]["pos_selected"], flush=True)
    res[f"{tag}_meta"] = dict(n_days=len(keys), n_pos=int(y.sum()), n_rows=len(BA), pos_usd_capped=float((c * y).sum()))


if __name__ == "__main__":
    if "--eval" not in sys.argv: score()
    BA = pd.read_parquet(SC); res = {}
    evaluate(BA, "all", res)
    cp = f"{H}/contracts.parquet"
    if os.path.exists(cp):
        code = pd.read_parquet(cp); con = set(code.address[code.is_contract]); known = set(code.address)
        unk = BA[(BA.y == 0) & ~BA.address.isin(known)]
        res["eoa_info"] = dict(n_checked=len(code), n_contract=len(con), pos_contract=int(BA[(BA.y == 1)].address.isin(con).sum()))
        evaluate(BA[~BA.address.isin(con)].copy(), "eoa", res)
    json.dump(res, open(f"{H}/rules_dense.json", "w"), indent=1, default=float)
