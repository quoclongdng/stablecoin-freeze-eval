"""Standardised coefficients of the L2 logistic regression of g2_rules.py, per fold (same fit/validation split, same transform).
    python src/g2_rules_coef.py → <DATA>/g2/rules_coef.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import g2_rules_common as R
H = R.G2_DIR
df = R.prep(pd.read_parquet(os.path.join(R.G2_DIR, "pairs.parquet"))); df["y"] = (df.role == "pos").astype(int)
grp = dict(pd.read_parquet(os.path.join(R.G2_DIR, "groups.parquet")).values); nbr = pd.read_parquet(os.path.join(R.G2_DIR, "nbr.parquet"))
u = df[df.token == "USDT"].copy(); b = [pd.Timestamp(s) for s in R.STARTS] + [pd.Timestamp(R.END)]; F = R.FULL
P = json.load(open(f"{H}/rules.json")); coefs = []
for j in range(4):
    s0, s1 = b[j], b[j + 1]
    te = u[u.role.isin(["pos", "neg"]) & (u.D >= s0) & (u.D < s1)]
    tr = u[u.role.isin(["pos", "neg"]) & (u.D < s0 - pd.Timedelta(days=R.EMB))].copy()
    tpos = set(te.address[te.y == 1]); gset = {grp[a] for a in tpos}
    drop = tr.address.map(lambda a: grp.get(a) in gset if a in grp else False)
    drop |= (tr.y == 0) & tr.address.isin(set(nbr.nbr[nbr.f_address.isin(tpos)]))
    drop |= tr.address.isin(set(te.address[te.y == 0]))
    fit, val, _ = R.split_temporal_val(tr[~drop].copy(), 0.15)
    C = P["info"]["folds"][j]["logreg_C"]
    m = R.SignedLogLogistic(C=C).fit(fit[F].values, fit.y.values)
    coefs.append(m.clf_.coef_[0])
A = np.array(coefs); mean = A.mean(0)
out = [dict(feature=f, mean=float(mean[i]), per_fold=[float(x) for x in A[:, i]], same_sign_all=bool((np.sign(A[:, i]) == np.sign(mean[i])).all()))
       for i, f in enumerate(F)]
out.sort(key=lambda d: -abs(d["mean"]))
json.dump(out, open(f"{H}/rules_coef.json", "w"), indent=1)
for d in out[:12]: print(f"{d['feature']:12s} {d['mean']:+.3f} {[round(x,3) for x in d['per_fold']]} {d['same_sign_all']}")
