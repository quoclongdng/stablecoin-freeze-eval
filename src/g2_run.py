"""G2 step 2 — train, score, bootstrap according to the pre-specified evaluation design. Run after g2_build.py.
    python src/g2_run.py      → <DATA>/g2/results.json
    python src/g2_run.py --dump → rerun identically, write results_rerun.json, test_scores_rerun.parquet (plus integer group code, tie),
                                  base_scores.parquet (base-rate set scores); earlier files are not overwritten
Primary analysis USDT, matched 10:1 version; primary metric USD@1% (USD at T, cap 1 million per address);
stronger floor = max(floor 1, floor 2) in each fold / each bootstrap replicate.
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, duckdb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss
import params as P

G1 = f"{P.DATA}/g1"; OUT = f"{P.DATA}/g2"
STARTS = ["2024-12-05", "2025-07-04", "2025-12-01", "2026-05-04"]; END = "2026-11-23"
EMB = 30; CAP = 1e6; BUD = (0.01, 0.05); B = 2000

FLOOR1 = ["deg_all", "deg30", "age", "ntx_all", "ntx30", "compl", "recency", "ntok_max"]
GA = ["bal_usdt", "bal_usdc", "bal_pyusd", "dnet7", "dnet30", "dnet30_usdt", "share_in7", "share_in30"]
GB = ["in1", "out1", "in7", "out7", "in30", "out30", "in90", "out90", "maxin30", "nin7", "nout7", "nin30", "nout30",
      "nin90", "nout90", "inu30", "outu30", "inu90", "outu90"]
GC = ["scp7", "scp30", "scp90", "act7", "act30", "act90", "rec_in", "burst"]
GD = ["x_ncp", "x_ntx", "x_ntx30", "x_in", "x_in30", "x_out", "x_out30", "x_rec"]
FULL = FLOOR1 + GA + GB + GC + GD
NO_D = [f for f in FULL if f not in GD]
NO_A = [f for f in FULL if f not in GA]
HP = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=P.SEED, early_stopping=False)


def prep(df):
    rec = ["rec_in", "x_rec"]
    for col in df.columns:
        if col in FULL and col not in rec and col not in ("compl", "burst", "share_in7", "share_in30"):
            df[col] = df[col].fillna(0.0)
    df["compl"] = df["active_days"].fillna(0) / (df["age"] + 1)
    df["burst"] = df["max_daily_n"] / (df["ntx_all"] / df["active_days"]).replace(0, np.nan)
    bt = df[["bal_usdt", "bal_usdc", "bal_pyusd"]].clip(lower=0).sum(axis=1)
    df["share_in7"] = df["in7"] / np.maximum(bt, 1.0); df["share_in30"] = df["in30"] / np.maximum(bt, 1.0)
    df["D"] = pd.to_datetime(df["D"])
    return df


def fit(tr, feats, shuffle=False, rng=None):
    tr = tr.sort_values(["D", "address"]).reset_index(drop=True)
    y = tr["y"].values.copy()
    if shuffle:
        y = rng.permutation(y)
    n_fit = int(len(tr) * 0.85)
    m = HistGradientBoostingClassifier(max_iter=500, **HP).fit(tr[feats].values[:n_fit], y[:n_fit])
    Xv, yv = tr[feats].values[n_fit:], y[n_fit:]
    losses = [log_loss(yv, p[:, 1], labels=[0, 1]) for p in m.staged_predict_proba(Xv)]
    best = int(np.argmin(losses)) + 1
    m = HistGradientBoostingClassifier(max_iter=best, **HP).fit(tr[feats].values, y)
    return m, best


def capture(score, y, usd, b, w=None, tie=None):
    """(USD caught, total positive USD, positives caught, positives) at budget b."""
    order = np.lexsort((tie, -score)) if tie is not None else np.argsort(-score, kind="stable")
    if w is None:
        top = order[:math.ceil(b * len(score))]
    else:
        cw = np.cumsum(w[order]); top = order[(cw - w[order]) < b * w.sum()]
    return (usd[top] * y[top]).sum(), (usd * y).sum(), y[top].sum(), y.sum()


def ceil_score(y, usd):
    return y * (1.0 + usd / 1e9)


def ratio(g, f1, f2):
    f = max(f1, f2)
    return float("inf") if f == 0 and g > 0 else (float("nan") if f == 0 else g / f)


def main(dump=False):
    rng = np.random.default_rng(P.SEED)
    df = prep(pd.read_parquet(f"{OUT}/pairs.parquet"))
    df["y"] = (df.role == "pos").astype(int)
    grp = dict(pd.read_parquet(f"{OUT}/groups.parquet").values)
    nbr = pd.read_parquet(f"{OUT}/nbr.parquet")
    c = duckdb.connect()
    prop = {r[0] for r in c.sql(f"""SELECT f.address FROM '{G1}/frozen_set.parquet' f JOIN '{G1}/proposals.parquet' p
                                   ON p.target = f.address AND p.action = 'ban' AND p.t_submit <= f.first_ban_ts""").fetchall()}
    df["flag_prop"] = ((df.role == "pos") & df.address.isin(prop) & (df.token == "USDT")).astype(int)
    df["usd_raw"] = np.where(df.token == "USDT", df.bal_usdt, df.bal_usdc).clip(min=0)
    df["usd"] = df["usd_raw"].clip(upper=CAP)
    df["tie"] = rng.random(len(df))
    bounds = [pd.Timestamp(s) for s in STARTS] + [pd.Timestamp(END)]
    res = {"design_commit": "pre-specified evaluation design", "folds": [], "cap": CAP}
    tests, bases, usdc_tests = [], [], []
    for j in range(4):
        s0, s1 = bounds[j], bounds[j + 1]
        u = df[df.token == "USDT"]
        te = u[u.role.isin(["pos", "neg"]) & (u.D >= s0) & (u.D < s1)].copy()
        tr = u[u.role.isin(["pos", "neg"]) & (u.D < s0 - pd.Timedelta(days=EMB))].copy()
        n0 = (len(tr), int(tr.y.sum()))
        tpos = set(te.address[te.y == 1])
        gset = {grp[a] for a in tpos}
        drop_grp = tr.address.map(lambda a: grp.get(a) in gset if a in grp else False)
        nb = set(nbr.nbr[nbr.f_address.isin(tpos)])
        drop_nbr = (tr.y == 0) & tr.address.isin(nb)
        drop_reuse = tr.address.isin(set(te.address[te.y == 0]))
        tr = tr[~(drop_grp | drop_nbr | drop_reuse)]
        fo = {"fold": j + 1, "test": [str(s0.date()), str((s1 - pd.Timedelta(days=1)).date())],
              "n_test_pos": int(te.y.sum()), "n_test_neg": int((te.y == 0).sum()),
              "n_train_before_purge": n0, "n_train_pos": int(tr.y.sum()), "n_train_neg": int((tr.y == 0).sum()),
              "purged": {"group": int(drop_grp.sum()), "nbr_neg": int(drop_nbr.sum()), "reused_neg": int(drop_reuse.sum())}}
        models = {}
        for name, feats, sh in (("gbdt", FULL, False), ("floor1", FLOOR1, False), ("gbdt_noD", NO_D, False),
                                ("gbdt_noA", NO_A, False), ("shuffle", FULL, True), ("oper", FULL + ["flag_prop"], False)):
            m, best = fit(tr, feats, sh, rng); models[name] = (m, feats); fo[f"iter_{name}"] = best
            te[f"s_{name}"] = m.predict_proba(te[feats].values)[:, 1]
        te["s_floor2"] = te.bal_usdt
        te["s_ceil"] = ceil_score(te.y.values, te.usd.values)
        te["fold"] = j + 1; tests.append(te)
        # base rate
        ba = u[((u.role == "base") | (u.role == "pos")) & (u.D >= s0) & (u.D < s1)].copy()
        for name in ("gbdt", "floor1", "gbdt_noA"):
            m, feats = models[name]; ba[f"s_{name}"] = m.predict_proba(ba[feats].values)[:, 1]
        ba["s_floor2"] = ba.bal_usdt; ba["s_ceil"] = ceil_score(ba.y.values, ba.usd.values); ba["fold"] = j + 1; bases.append(ba)
        if dump:
            te["grp_key"] = [grp.get(a) if r == "pos" else grp.get(pid.split(":", 1)[1]) for a, r, pid in zip(te.address, te.role, te.pid)]
        # USDC exploratory: the USDT model applied to USDC
        uc = df[(df.token == "USDC") & df.role.isin(["pos", "neg"]) & (df.D >= s0) & (df.D < s1)].copy()
        if len(uc):
            for name in ("gbdt", "floor1"):
                m, feats = models[name]; uc[f"s_{name}"] = m.predict_proba(uc[feats].values)[:, 1]
            uc["s_floor2"] = uc.bal_usdc; uc["s_ceil"] = ceil_score(uc.y.values, uc.usd.values); uc["fold"] = j + 1; usdc_tests.append(uc)
        res["folds"].append(fo); print(fo, flush=True)
    T = pd.concat(tests).reset_index(drop=True)
    names = ["gbdt", "floor1", "floor2", "ceil", "gbdt_noD", "gbdt_noA", "shuffle", "oper"]

    def point(D, b, usdcol="usd", names=names, w=None):
        out = {}
        for nm in names:
            num = den = cy = ny = 0.0; per = []
            for f, g in D.groupby("fold"):
                a = capture(g[f"s_{nm}"].values, g.y.values, g[usdcol].values, b, None if w is None else g[w].values, g.tie.values)
                per.append(a[0] / a[1] if a[1] else float("nan")); num += a[0]; den += a[1]; cy += a[2]; ny += a[3]
            out[nm] = {"pooled": num / den, "per_fold": per, "count_share_pooled": cy / ny}
        return out

    def rset(pt):
        return {"pooled": ratio(pt["gbdt"]["pooled"], pt["floor1"]["pooled"], pt["floor2"]["pooled"]),
                "per_fold": [ratio(g, a, b) for g, a, b in zip(pt["gbdt"]["per_fold"], pt["floor1"]["per_fold"], pt["floor2"]["per_fold"])],
                "ceiling_over_stronger_floor_pooled": ratio(pt["ceil"]["pooled"], pt["floor1"]["pooled"], pt["floor2"]["pooled"]),
                "ceiling_over_stronger_floor_per_fold": [ratio(g, a, b) for g, a, b in zip(pt["ceil"]["per_fold"], pt["floor1"]["per_fold"], pt["floor2"]["per_fold"])]}

    main_ = {}
    for b in BUD:
        pt = point(T, b); main_[f"budget_{b}"] = {"usd_capped": pt, "R": rset(pt)}
        ptu = point(T, b, "usd_raw"); main_[f"budget_{b}"]["usd_uncapped"] = ptu; main_[f"budget_{b}"]["R_uncapped"] = rset(ptu)
        top10 = T[T.y == 1].nlargest(10, "usd_raw").index
        pt10 = point(T.drop(top10), b); main_[f"budget_{b}"]["drop_top10"] = pt10; main_[f"budget_{b}"]["R_drop_top10"] = rset(pt10)
        unf = T[(T.y == 1) & T.later_unfrozen.astype(bool)].index
        ptn = point(T.drop(unf), b); main_[f"budget_{b}"]["excl_later_unfrozen"] = ptn; main_[f"budget_{b}"]["R_excl_later_unfrozen"] = rset(ptn)
        main_[f"budget_{b}"]["random_expect_per_fold"] = [math.ceil(b * len(g)) / len(g) for _, g in T.groupby("fold")]
    main_["n_excl_later_unfrozen"] = int(len(unf))
    main_["auc_pr"] = {nm: [float(average_precision_score(g.y, g[f"s_{nm}"])) for _, g in T.groupby("fold")]
                       for nm in ("gbdt", "floor1", "floor2", "gbdt_noD", "gbdt_noA", "shuffle", "oper")}
    res["main_usdt"] = main_
    # bootstrap by batch (day d_T) within each fold, 1% and 5% budgets, capped USD
    boot = {}
    fold_days = {f: {d: g.index.values for d, g in G.groupby("D")} for f, G in T.groupby("fold")}
    S = {nm: T[f"s_{nm}"].values for nm in ("gbdt", "floor1", "floor2", "gbdt_noD", "shuffle")}
    yv, uv, tv = T.y.values, T.usd.values, T.tie.values
    for b in BUD:
        Rp, Rf = [], [[] for _ in range(4)]; noD, sh = [], []
        for _ in range(B):
            acc = {nm: [0.0, 0.0] for nm in S}
            for f in range(1, 5):
                dd = list(fold_days[f].keys()); pick = rng.integers(0, len(dd), len(dd))
                idx = np.concatenate([fold_days[f][dd[i]] for i in pick])
                v = {}
                for nm in S:
                    a = capture(S[nm][idx], yv[idx], uv[idx], b, None, tv[idx]); v[nm] = a[0] / a[1] if a[1] else 0.0
                    acc[nm][0] += a[0]; acc[nm][1] += a[1]
                Rf[f - 1].append(ratio(v["gbdt"], v["floor1"], v["floor2"]))
            pl = {nm: acc[nm][0] / acc[nm][1] for nm in S}
            Rp.append(ratio(pl["gbdt"], pl["floor1"], pl["floor2"])); noD.append(ratio(pl["gbdt_noD"], pl["floor1"], pl["floor2"]))
            sh.append(pl["shuffle"])
        q = lambda x: [float(np.nanpercentile(np.array(x, float), 2.5)), float(np.nanpercentile(np.array(x, float), 97.5))]
        boot[f"budget_{b}"] = {"R_pooled_ci": q(Rp), "R_fold_ci": [q(x) for x in Rf], "R_noD_pooled_ci": q(noD), "shuffle_usd_ci": q(sh)}
    res["bootstrap"] = boot
    # base rate
    BA = pd.concat(bases).reset_index(drop=True)
    res["base_rate_usdt"] = {f"budget_{b}": point(BA, b, names=["gbdt", "floor1", "floor2", "ceil", "gbdt_noA"], w="w") for b in BUD}
    res["base_rate_usdt"]["auc_pr_weighted"] = {nm: [float(average_precision_score(g.y, g[f"s_{nm}"], sample_weight=g.w)) for _, g in BA.groupby("fold")]
                                                for nm in ("gbdt", "floor1", "floor2", "gbdt_noA")}
    res["base_rate_usdt"]["n"] = BA.groupby("fold").agg(n=("y", "size"), pos=("y", "sum"), wsum=("w", "sum")).reset_index().to_dict("records")
    if usdc_tests:
        UC = pd.concat(usdc_tests).reset_index(drop=True)
        res["usdc_exploratory"] = {"n_pos_per_fold": UC.groupby("fold").y.sum().tolist(),
                                   **{f"budget_{b}": point(UC, b, names=["gbdt", "floor1", "floor2", "ceil"]) for b in BUD}}
    # decision
    r1, bt1 = main_["budget_0.01"]["R"], boot["budget_0.01"]
    a = r1["pooled"] >= 2 and bt1["R_pooled_ci"][0] > 1
    nb_ok = sum(1 for k in range(4) if r1["per_fold"][k] >= 2 and bt1["R_fold_ci"][k][0] > 1)
    rexp = float(np.mean(main_["budget_0.01"]["random_expect_per_fold"]))
    c1 = ratio(main_["budget_0.01"]["usd_capped"]["gbdt_noD"]["pooled"], main_["budget_0.01"]["usd_capped"]["floor1"]["pooled"],
               main_["budget_0.01"]["usd_capped"]["floor2"]["pooled"]) > 1
    c2 = bt1["shuffle_usd_ci"][0] <= rexp <= bt1["shuffle_usd_ci"][1]
    c3 = max(main_["auc_pr"]["gbdt"]) <= 0.95
    res["decision"] = {"a": a, "b_folds_ok": nb_ok, "b": nb_ok >= 3, "c_noD_beats_floor": c1, "c_shuffle_random": c2,
                       "c_aucpr_le_095": c3, "random_expect": rexp, "PASS": bool(a and nb_ok >= 3 and c1 and c2 and c3),
                       "ceiling_over_floor_pooled": r1["ceiling_over_stronger_floor_pooled"],
                       "fail_type_ii_arithmetic": r1["ceiling_over_stronger_floor_pooled"] < 2}
    sfx = "_rerun" if dump else ""
    json.dump(res, open(f"{OUT}/results{sfx}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    cols = ["fold", "D", "role", "y", "usd", "usd_raw", "later_unfrozen"] + [f"s_{n}" for n in names]
    if dump:
        T["grp_id"] = pd.factorize(T["grp_key"].fillna("__none__"))[0]
        T[cols + ["grp_id", "tie"]].to_parquet(f"{OUT}/test_scores_rerun.parquet")
        BA[["fold", "D", "role", "y", "w", "usd", "usd_raw", "tie", "s_gbdt", "s_floor1", "s_floor2", "s_gbdt_noA", "s_ceil"]].to_parquet(f"{OUT}/base_scores.parquet")
    else:
        T[cols].to_parquet(f"{OUT}/test_scores.parquet")
    print(json.dumps(res["decision"], ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main(dump="--dump" in sys.argv)
