"""Sensitivity of the primary comparison to the training-set purging of Section 4.4.
    python src/g2_purge_sens.py -> g2/purge_sens.json
"full" applies the three purging rules as in g2_run.py; "none" applies none of them.
Reports pooled capped USD captured at each budget for the GBDT probability ranking and the
balance ranking, and their ratio R. Does not overwrite any other result."""
import json
import numpy as np, pandas as pd
import g2_run as G, params as P

def run(mode):
    rng = np.random.default_rng(P.SEED)
    df = G.prep(pd.read_parquet(f"{G.OUT}/pairs.parquet")); df["y"] = (df.role == "pos").astype(int)
    grp = dict(pd.read_parquet(f"{G.OUT}/groups.parquet").values); nbr = pd.read_parquet(f"{G.OUT}/nbr.parquet")
    df["usd"] = np.where(df.token == "USDT", df.bal_usdt, df.bal_usdc).clip(min=0).clip(max=G.CAP); df["tie"] = rng.random(len(df))
    bounds = [pd.Timestamp(s) for s in G.STARTS] + [pd.Timestamp(G.END)]
    acc = {(m, b): [0.0, 0.0] for m in ("gbdt", "floor2") for b in G.BUD}; ntr = []; per = []
    for j in range(4):
        s0, s1 = bounds[j], bounds[j + 1]; u = df[df.token == "USDT"]
        te = u[u.role.isin(["pos", "neg"]) & (u.D >= s0) & (u.D < s1)].copy()
        tr = u[u.role.isin(["pos", "neg"]) & (u.D < s0 - pd.Timedelta(days=G.EMB))].copy()
        if mode == "full":
            tpos = set(te.address[te.y == 1]); gset = {grp[a] for a in tpos}
            dg = tr.address.map(lambda a: grp.get(a) in gset if a in grp else False)
            dn = (tr.y == 0) & tr.address.isin(set(nbr.nbr[nbr.f_address.isin(tpos)]))
            dr = tr.address.isin(set(te.address[te.y == 0])); tr = tr[~(dg | dn | dr)]
        ntr.append(int(tr.y.sum()))
        m, _ = G.fit(tr, G.FULL, False, rng)
        sc = {"gbdt": m.predict_proba(te[G.FULL].values)[:, 1], "floor2": te.bal_usdt.values}
        row = []
        for b in G.BUD:
            v = {}
            for k in sc:
                a, t, _, _ = G.capture(sc[k], te.y.values, te.usd.values, b, tie=te.tie.values); acc[(k, b)][0] += a; acc[(k, b)][1] += t; v[k] = a / t
            row.append(round(v["gbdt"] / v["floor2"], 2))
        per.append(row)
    print(mode, "train pos/fold", ntr)
    for b in G.BUD:
        g = acc[("gbdt", b)][0] / acc[("gbdt", b)][1]; f = acc[("floor2", b)][0] / acc[("floor2", b)][1]
        print(f"  USD@{b:.0%}: GBDT {g:.3f}  balance {f:.3f}  R {g / f:.2f}")
    print("  R per fold (1%, 5%):", per)
    return {"train_pos_per_fold": ntr, "R_per_fold": per,
            **{f"usd@{b:.0%}": {"gbdt": round(acc[("gbdt", b)][0] / acc[("gbdt", b)][1], 4),
                                "balance": round(acc[("floor2", b)][0] / acc[("floor2", b)][1], 4),
                                "R": round((acc[("gbdt", b)][0] / acc[("gbdt", b)][1]) / (acc[("floor2", b)][0] / acc[("floor2", b)][1]), 4)}
               for b in G.BUD}}

if __name__ == "__main__":
    res = {mode: run(mode) for mode in ("full", "none")}
    json.dump(res, open(f"{G.OUT}/purge_sens.json", "w"), indent=1)
