"""G2 — additional checks, pre-specified plan written before running.
Only saved scores are used (test_scores_rerun.parquet, base_scores.parquet from `g2_run.py --dump`, identical to the 25/11 run).
    python src/g2_robust.py     → <DATA>/g2/robust.json
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, duckdb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import params as P

OUT = f"{P.DATA}/g2"; G1 = f"{P.DATA}/g1"; B = 2000; BUD = (0.01, 0.05)
W_S = 65536 / 3277; SAMPLE = "substr(md5({a}), 1, 4) < '0ccd'"


def q(x):
    x = np.asarray(x, float); return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def top_idx(score, tie, b, w=None):
    order = np.lexsort((tie, -score))
    if w is None:
        return order[:math.ceil(b * len(score))]
    cw = np.cumsum(w[order]); return order[(cw - w[order]) < b * w.sum()]


def cap_fold(score, y, usd, tie, b, w=None):
    t = top_idx(score, tie, b, w); return (usd[t] * y[t]).sum(), (usd * y).sum()


def pooled(T, col, b, usd="usd", idx_by_fold=None, w=None):
    num = den = 0.0
    for f in range(1, 5):
        ix = idx_by_fold[f] if idx_by_fold else np.flatnonzero(T.fold.values == f)
        a = cap_fold(T[col].values[ix], T.y.values[ix], T[usd].values[ix], T.tie.values[ix], b, None if w is None else T[w].values[ix])
        num += a[0]; den += a[1]
    return num / den


def units(T, kind):
    """row indices by bootstrap unit within each fold."""
    out = {}
    for f in range(1, 5):
        G = T[T.fold == f]
        if kind == "day":
            key = G.D
        elif kind == "week":
            key = ((G.D - G.D.min()).dt.days // 7)
        else:
            key = G.grp_id
        out[f] = [g.index.values for _, g in G.groupby(key)]
    return out


def boot_pair(T, a, bcol, b, unit, rng, usd="usd", w=None):
    U = units(T, unit); d, r = [], []
    for _ in range(B):
        ib = {f: np.concatenate([U[f][i] for i in rng.integers(0, len(U[f]), len(U[f]))]) for f in range(1, 5)}
        x, z = pooled(T, a, b, usd, ib, w), pooled(T, bcol, b, usd, ib, w)
        d.append(x - z); r.append(x / z if z else np.nan)
    return {"diff_ci": q(d), "ratio_ci": q(r), "n_units": [len(U[f]) for f in range(1, 5)]}


def main():
    rng = np.random.default_rng(P.SEED)
    T = pd.read_parquet(f"{OUT}/test_scores_rerun.parquet").reset_index(drop=True); T["D"] = pd.to_datetime(T["D"])
    BA = pd.read_parquet(f"{OUT}/base_scores.parquet").reset_index(drop=True); BA["D"] = pd.to_datetime(BA["D"])
    o = {"plan_commit": "pre-specified plan (written before running)", "note": "robustness/exploratory checks after G2 was seen; G2 still FAILS"}

    # ---------- 1. candidate set, budget denominator, base rate ----------
    c = duckdb.connect()
    ev = c.sql(f"""SELECT address, CAST(to_timestamp(MIN(t)) AT TIME ZONE 'UTC' AS DATE) ev_day FROM (
                     SELECT address, first_ban_ts t FROM '{G1}/frozen_set.parquet' UNION ALL
                     SELECT target, t_submit FROM '{G1}/proposals.parquet' WHERE action='ban')
                   WHERE {SAMPLE.format(a='address')} GROUP BY 1""").df()
    ev["ev_day"] = pd.to_datetime(ev["ev_day"])
    days = BA[BA.role == "base"].groupby(["fold", "D"]).agg(m=("w", "size"), w=("w", "first")).reset_index()
    days["pool_S"] = days.w * days.m / W_S          # number of eligible S addresses that day (after excluding events)
    days["excl_upper"] = [int(((ev.ev_day > d) & (ev.ev_day <= d + pd.Timedelta(days=31))).sum()) for d in days.D]
    o["q1_candidates"] = {
        "matched_test_size_per_fold": T.groupby("fold").size().tolist(),
        "matched_budget_k_1pct": [math.ceil(0.01 * n) for n in T.groupby("fold").size()],
        "matched_budget_k_5pct": [math.ceil(0.05 * n) for n in T.groupby("fold").size()],
        "base_days_per_fold": days.groupby("fold").size().tolist(),
        "base_pool_S_per_day_median": float(days.pool_S.median()),
        "base_population_per_day_median": float((days.pool_S * W_S).median()),
        "base_weight_sum_per_fold": BA.groupby("fold").w.sum().tolist(),
        "excluded_S_event_within_31d_upper_bound": {"median_per_day": float(days.excl_upper.median()),
                                                     "max_per_day": int(days.excl_upper.max()),
                                                     "share_of_S_pool_median": float((days.excl_upper / days.pool_S).median())},
    }
    # 1c: base rate, budget pooled by weight (as in results.json) + paired bootstrap by day
    o["q1c_base_pooled"] = {}
    for b in BUD:
        g, f2 = pooled(BA, "s_gbdt", b, w="w"), pooled(BA, "s_floor2", b, w="w")
        o["q1c_base_pooled"][f"budget_{b}"] = {"gbdt": g, "floor2": f2, "diff": g - f2, "ratio": g / f2,
                                               **boot_pair(BA, "s_gbdt", "s_floor2", b, "day", rng, w="w")}
    # 1d: per-day budget on the base-rate set
    o["q1d_base_per_day"] = {}
    gd = list(BA.groupby(["fold", "D"]))
    for b in BUD:
        rows = []
        for (f, d), G in gd:
            w, y, u, t = G.w.values, G.y.values, G.usd.values, G.tie.values
            r = {"fold": f}
            for nm in ("gbdt", "floor2", "floor1", "ceil"):
                ix = top_idx(G[f"s_{nm}"].values, t, b, w); r[nm] = (u[ix] * y[ix]).sum()
            r["tot"] = (u * y).sum(); rows.append(r)
        R = pd.DataFrame(rows)
        res = {nm: float(R[nm].sum() / R.tot.sum()) for nm in ("gbdt", "floor2", "floor1", "ceil")}
        res["per_fold"] = {nm: (R.groupby("fold")[nm].sum() / R.groupby("fold").tot.sum()).tolist() for nm in ("gbdt", "floor2")}
        d_, r_ = [], []
        byf = {f: R[R.fold == f].reset_index(drop=True) for f in range(1, 5)}
        for _ in range(B):
            S = pd.concat([byf[f].iloc[rng.integers(0, len(byf[f]), len(byf[f]))] for f in range(1, 5)])
            g, f2 = S.gbdt.sum() / S.tot.sum(), S.floor2.sum() / S.tot.sum(); d_.append(g - f2); r_.append(g / f2)
        res.update(diff=res["gbdt"] - res["floor2"], ratio=res["gbdt"] / res["floor2"], diff_ci=q(d_), ratio_ci=q(r_))
        o["q1d_base_per_day"][f"budget_{b}"] = res

    # ---------- 2. label shuffling ----------
    y, usd = T.y.values, T.usd.values
    U = {f: (usd * y)[T.fold.values == f].sum() for f in range(1, 5)}
    n = T.groupby("fold").size().to_dict()
    analytic = sum(math.ceil(0.01 * n[f]) / n[f] * U[f] for f in U) / sum(U.values())
    sim = []
    for _ in range(10000):
        r = rng.random(len(T)); sim.append(pooled(T.assign(s_r=r), "s_r", 0.01))
    lb = np.log10(np.maximum(T.usd_raw.values, 1.0)); st = pd.qcut(lb, 10, labels=False, duplicates="drop")
    s = T.s_shuffle.values
    top = np.concatenate([np.flatnonzero(T.fold.values == f)[top_idx(s[T.fold.values == f], T.tie.values[T.fold.values == f], 0.01)] for f in range(1, 5)])
    num = den = 0.0
    for k in np.unique(st):
        m = st == k
        if 0 < y[m].sum() < m.sum():
            w_ = y[m].sum() * (m.sum() - y[m].sum()); num += roc_auc_score(y[m], s[m]) * w_; den += w_
    perm = []
    strata = [np.flatnonzero(st == k) for k in np.unique(st)]
    for _ in range(1000):
        sp = s.copy()
        for ix in strata:
            sp[ix] = rng.permutation(s[ix])
        perm.append(pooled(T.assign(s_p=sp), "s_p", 0.01))
    # rank by balance-decile stratum only (random within stratum): USD share due to the balance stratum alone
    dec_only = []
    for _ in range(1000):
        dec_only.append(pooled(T.assign(s_d=st + rng.random(len(T)) * 0.999), "s_d", 0.01))
    o["q2_shuffle"] = {
        "observed_usd1": pooled(T, "s_shuffle", 0.01),
        "random_expect_analytic": analytic, "random_sim_mean": float(np.mean(sim)), "random_sim_95": q(sim),
        "random_sim_p_ge_observed": float((np.array(sim) >= pooled(T, "s_shuffle", 0.01)).mean()),
        "spearman_shuffle_vs_balance_per_fold": [float(spearmanr(s[T.fold.values == f], T.usd_raw.values[T.fold.values == f])[0]) for f in range(1, 5)],
        "spearman_gbdt_vs_balance_per_fold": [float(spearmanr(T.s_gbdt.values[T.fold.values == f], T.usd_raw.values[T.fold.values == f])[0]) for f in range(1, 5)],
        "median_balance_top1pct_shuffle": float(np.median(T.usd_raw.values[top])), "median_balance_all": float(np.median(T.usd_raw.values)),
        "share_top1pct_in_top_balance_decile": float((st[top] == st.max()).mean()),
        "distinct_scores_per_fold": [int(T.s_shuffle[T.fold == f].nunique()) for f in range(1, 5)],
        "auc_shuffle_per_fold": [float(roc_auc_score(y[T.fold.values == f], s[T.fold.values == f])) for f in range(1, 5)],
        "within_decile_auc_shuffle": num / den,
        "within_decile_perm_usd1_mean": float(np.mean(perm)), "within_decile_perm_usd1_95": q(perm),
        "decile_only_ranking_usd1_mean": float(np.mean(dec_only)), "decile_only_ranking_usd1_95": q(dec_only),
    }

    # ---------- 3. robustness by wave, cap levels ----------
    o["q3"] = {}
    for b in BUD:
        g, f2 = pooled(T, "s_gbdt", b), pooled(T, "s_floor2", b)
        o["q3"][f"budget_{b}"] = {"gbdt": g, "floor2": f2, "diff": g - f2, "ratio": g / f2,
                                  "boot": {u: boot_pair(T, "s_gbdt", "s_floor2", b, u, rng) for u in ("day", "week", "group")}}
    # 3b: drop each dominant wave (1% budget, 1 million cap)
    loo = {"day": [], "group": []}
    pos = T[T.y == 1]
    for f in range(1, 5):
        pf = pos[pos.fold == f]
        for d in pf.groupby("D").usd.sum().nlargest(10).index:
            Tk = T.drop(T.index[(T.fold == f) & (T.D == d)]).reset_index(drop=True)
            loo["day"].append({"fold": f, "share_pos_usd": float(pf[pf.D == d].usd.sum() / pf.usd.sum()),
                               "ratio": pooled(Tk, "s_gbdt", 0.01) / pooled(Tk, "s_floor2", 0.01)})
    for gid in pos.groupby("grp_id").usd.sum().nlargest(10).index:
        Tk = T[T.grp_id != gid].reset_index(drop=True)
        loo["group"].append({"share_pos_usd": float(pos[pos.grp_id == gid].usd.sum() / pos.usd.sum()),
                             "n_rows": int((T.grp_id == gid).sum()), "ratio": pooled(Tk, "s_gbdt", 0.01) / pooled(Tk, "s_floor2", 0.01)})
    o["q3b_leave_one_out_1pct"] = {k: {"min_ratio": min(x["ratio"] for x in v), "max_ratio": max(x["ratio"] for x in v),
                                        "n_flip_gt1": sum(x["ratio"] > 1 for x in v), "items": v} for k, v in loo.items()}
    # 3c: cap level
    caps = {"1e5": 1e5, "1e6": 1e6, "1e7": 1e7, "none": None}
    o["q3c_caps"] = {}
    for cn, cv in caps.items():
        Tc = T.copy(); Tc["u"] = Tc.usd_raw if cv is None else Tc.usd_raw.clip(upper=cv)
        Tc["s_px"] = Tc.s_gbdt * Tc.u
        o["q3c_caps"][cn] = {f"budget_{b}": {"gbdt": pooled(Tc, "s_gbdt", b, "u"), "floor2": pooled(Tc, "s_floor2", b, "u"),
                                              "pxbal": pooled(Tc, "s_px", b, "u")} for b in BUD}
        for b in BUD:
            r = o["q3c_caps"][cn][f"budget_{b}"]; r["ratio_gbdt"] = r["gbdt"] / r["floor2"]; r["ratio_pxbal"] = r["pxbal"] / r["floor2"]
    json.dump(o, open(f"{OUT}/robust.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in o.items() if k != "q3b_leave_one_out_1pct"}, ensure_ascii=False, indent=1, default=float)[:12000])
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in o["q3b_leave_one_out_1pct"].items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
