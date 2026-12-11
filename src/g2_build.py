"""G2 step 1 — build the sample and features according to the pre-specified evaluation design.
    python src/g2_build.py     → <DATA>/g2/pairs.parquet, g2/groups.parquet, g2/nbr.parquet, g2/build.json
Samples (for each analysed token k in {USDT, USDC}):
  pos  : positives in the eligible set (token-k balance at T >= 1,000 USD, >= 5 transfers, days < d_T).
  neg  : 10 negatives per positive from hash sample S, same d_T, same activity-tier × age cell (relaxed progressively: same activity tier → whole day).
  base : base-rate test set: <= 2,000 S addresses per day in the eligible set on days with a positive (d_T >= 05/12/2024), weighted.
Negatives: in S, eligible at d_T, with no event (ban proposal / first freeze) on a day <= d_T + 31.
Features use only days < d_T; units are USD.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, duckdb
import params as P

G1 = f"{P.DATA}/g1"; PASS = f"{P.DATA}/aws/pass"; OUT = f"{P.DATA}/g2"
TH = 1000 * 1e6
SAMPLE = "substr(md5({a}), 1, 4) < '0ccd'"
W_S = 65536 / 3277
TEST0 = "2024-12-05"
ACT = [5, 20, 100, 1000]; AGE = [0, 90, 365, 1095]
NNEG, NBASE = 10, 2000


def tier(x, cuts):
    return np.searchsorted(np.array(cuts), np.asarray(x), side="right") - 1


def main():
    os.makedirs(OUT, exist_ok=True)
    c = duckdb.connect(); c.execute("SET memory_limit='40GB'"); info = {}
    rng = np.random.default_rng(P.SEED)
    c.execute(f"CREATE TABLE tokmap AS SELECT * FROM (VALUES ('{P.USDT}','USDT'),('{P.USDC}','USDC'),('{P.PYUSD}','PYUSD')) t(contract, sym)")
    c.execute(f"""CREATE TABLE fz AS
      WITH f AS (SELECT address, first_ban_ts tf, first_token token FROM '{G1}/frozen_set.parquet'),
           pr AS (SELECT target address, MIN(t_submit) t_submit FROM '{G1}/proposals.parquet' WHERE action='ban' GROUP BY 1),
           ub AS (SELECT DISTINCT e.address, e.token FROM '{G1}/events.parquet' e JOIN f ON e.address=f.address AND e.token=f.token
                  WHERE e.type='unban' AND e.ts > f.tf)
      SELECT f.address, f.token, f.tf, CASE WHEN f.token='USDT' AND pr.t_submit <= f.tf THEN pr.t_submit END t_prop,
             ub.address IS NOT NULL later_unfrozen,
             CAST(to_timestamp(f.tf) AT TIME ZONE 'UTC' AS DATE) fday
      FROM f LEFT JOIN pr USING (address) LEFT JOIN ub ON ub.address=f.address AND ub.token=f.token""")
    c.execute("""CREATE OR REPLACE TABLE fz AS SELECT *, COALESCE(t_prop, tf) - 86400 tT,
                 CAST(to_timestamp(COALESCE(t_prop, tf) - 86400) AT TIME ZONE 'UTC' AS DATE) d_T FROM fz""")
    # earliest event day of every address ever proposed for ban or frozen (to exclude from negatives)
    c.execute(f"""CREATE TABLE evx AS SELECT address, CAST(to_timestamp(MIN(t)) AT TIME ZONE 'UTC' AS DATE) ev_day FROM (
                    SELECT address, COALESCE(t_prop, tf) t FROM fz UNION ALL
                    SELECT target, t_submit FROM '{G1}/proposals.parquet' WHERE action='ban') GROUP BY 1""")
    c.execute(f"""CREATE TABLE st AS SELECT m.sym, s.address, s."day", s.net / 1e6 net, COALESCE(s.inflow, 0) / 1e6 inflow,
                         s.n_in, s.n_out, s.n_cp FROM read_parquet('{PASS}/s_tok/*.parquet') s JOIN tokmap m ON s.token = m.contract""")
    c.execute(f"""CREATE TABLE hall AS
        SELECT address, "day", n_in + n_out n, n_cp, n_tok FROM read_parquet('{PASS}/s_all/*.parquet')
        UNION ALL SELECT address, "day", n_in + n_out, n_cp, n_tok FROM read_parquet('{PASS}/f_all/*.parquet') WHERE NOT ({SAMPLE.format(a='address')})""")
    # positives
    c.execute("""CREATE TABLE pos AS
      WITH b AS (SELECT f.address, COALESCE(SUM(s.net) FILTER (WHERE s.sym = f.token), 0) b_tok
                 FROM fz f LEFT JOIN st s ON s.address = f.address AND s."day" < f.d_T GROUP BY 1),
           h AS (SELECT f.address, COALESCE(SUM(a.n), 0) n_hist, MIN(a."day") first_day
                 FROM fz f LEFT JOIN hall a ON a.address = f.address AND a."day" < f.d_T GROUP BY 1)
      SELECT f.*, b.b_tok, h.n_hist, h.first_day FROM fz f JOIN b USING (address) JOIN h USING (address)
      WHERE b.b_tok >= 1000 AND h.n_hist >= 5 AND f.token IN ('USDT','USDC')""")
    info["n_pos"] = c.sql("SELECT token, COUNT(*) FROM pos GROUP BY 1 ORDER BY 1").fetchall()
    # cumulative count ranges (all tokens) for S addresses
    c.execute(f"""CREATE TABLE hv AS SELECT address, "day" d0, LEAD("day", 1, DATE '2100-01-01') OVER w d1,
                    SUM(n) OVER (w ROWS UNBOUNDED PRECEDING) cum, MIN("day") OVER (PARTITION BY address) first_day
                  FROM hall WHERE {SAMPLE.format(a='address')} WINDOW w AS (PARTITION BY address ORDER BY "day")""")
    c.execute("DELETE FROM hv WHERE cum < 5")
    rows = []
    for k in ("USDT", "USDC"):
        c.execute(f"""CREATE OR REPLACE TABLE iv AS SELECT * FROM (
                        SELECT address, "day" d0, LEAD("day", 1, DATE '2100-01-01') OVER w d1, SUM(net) OVER (w ROWS UNBOUNDED PRECEDING) bal
                        FROM st WHERE sym = '{k}' AND {SAMPLE.format(a='address')} WINDOW w AS (PARTITION BY address ORDER BY "day"))
                      WHERE bal >= 1000""")
        c.execute(f"CREATE OR REPLACE TABLE pd_ AS SELECT DISTINCT d_T d FROM pos WHERE token = '{k}'")
        cand = c.sql("""SELECT p.d D, iv.address, hv.cum, hv.first_day FROM pd_ p
                        JOIN iv ON iv.d0 < p.d AND p.d <= iv.d1
                        JOIN hv ON hv.address = iv.address AND hv.d0 < p.d AND p.d <= hv.d1
                        LEFT JOIN evx ON evx.address = iv.address
                        WHERE evx.ev_day IS NULL OR evx.ev_day > p.d + 31""").df()
        for col in ("D", "first_day"):
            cand[col] = pd.to_datetime(cand[col])
        cand["ta"] = tier(cand["cum"], ACT); cand["tg"] = tier((cand["D"] - cand["first_day"]).dt.days, AGE)
        pos = c.sql(f"SELECT address, d_T D, tT, later_unfrozen, n_hist, first_day, b_tok FROM pos WHERE token = '{k}' ORDER BY d_T, address").df()
        for col in ("D", "first_day"):
            pos[col] = pd.to_datetime(pos[col])
        pos["ta"] = tier(pos["n_hist"], ACT); pos["tg"] = tier((pos["D"] - pos["first_day"]).dt.days, AGE)
        lv = {1: 0, 2: 0, 3: 0, "short": 0}; later_frozen = 0
        cg = dict(tuple(cand.groupby("D")))
        evd = dict(c.sql("SELECT address, ev_day FROM evx").fetchall())
        for D, pg in pos.groupby("D"):
            cd = cg.get(D)
            for i, r in enumerate(pg.itertuples()):
                pid = f"{k}:{r.address}"
                rows.append(dict(token=k, role="pos", address=r.address, D=D, tT=r.tT, pid=pid, w=1.0, level=0, later_unfrozen=r.later_unfrozen))
            if cd is None:
                lv["short"] += NNEG * len(pg); continue
            cd = cd.iloc[rng.permutation(len(cd))].reset_index(drop=True)
            used = np.zeros(len(cd), bool)
            for r in pg.itertuples():
                need = NNEG
                for level, m in ((1, (cd.ta.values == r.ta) & (cd.tg.values == r.tg)), (2, cd.ta.values == r.ta), (3, np.ones(len(cd), bool))):
                    idx = np.flatnonzero(m & ~used)[:need]
                    used[idx] = True; need -= len(idx); lv[level] += len(idx)
                    for j in idx:
                        a = cd.address.iat[j]
                        later_frozen += a in evd
                        rows.append(dict(token=k, role="neg", address=a, D=D, tT=r.tT, pid=f"{k}:{r.address}", w=1.0, level=level, later_unfrozen=False))
                    if need == 0:
                        break
                lv["short"] += need
            # base-rate set (only days in the test range)
            if D >= pd.Timestamp(TEST0):
                m = min(NBASE, len(cd)); sel = rng.choice(len(cd), m, replace=False)
                for j in sel:
                    rows.append(dict(token=k, role="base", address=cd.address.iat[j], D=D, tT=None, pid=None,
                                     w=len(cd) / m * W_S, level=0, later_unfrozen=False))
        info[f"neg_levels_{k}"] = lv; info[f"neg_later_frozen_beyond_30d_{k}"] = int(later_frozen)
        info[f"pool_rows_{k}"] = len(cand)
        print(k, lv, flush=True)
    pairs = pd.DataFrame(rows)
    c.register("pairs_df", pairs)
    c.execute("CREATE TABLE pairs AS SELECT * REPLACE (CAST(D AS DATE) AS D) FROM pairs_df")
    c.execute("CREATE TABLE pr AS SELECT DISTINCT address, D FROM pairs")
    info["n_pairs"] = c.sql("SELECT token, role, COUNT(*) FROM pairs GROUP BY ALL ORDER BY ALL").fetchall()
    info["n_unique_address_day"] = c.sql("SELECT COUNT(*) FROM pr").fetchall()[0][0]
    print(info["n_pairs"], flush=True)
    # (A)(B)(C) over the 3 tokens
    win = lambda w: f's."day" >= p.D - {w}'
    agg = ["SUM(net) FILTER (WHERE sym='USDT') bal_usdt", "SUM(net) FILTER (WHERE sym='USDC') bal_usdc",
           "SUM(net) FILTER (WHERE sym='PYUSD') bal_pyusd",
           f"SUM(net) FILTER (WHERE {win(7)}) dnet7", f"SUM(net) FILTER (WHERE {win(30)}) dnet30",
           f"SUM(net) FILTER (WHERE sym='USDT' AND {win(30)}) dnet30_usdt",
           f"MAX(inflow) FILTER (WHERE {win(30)}) maxin30", 'p.D - MAX(s."day") FILTER (WHERE inflow > 0) rec_in']
    for w in (1, 7, 30, 90):
        agg += [f"SUM(inflow) FILTER (WHERE {win(w)}) in{w}", f"SUM(inflow - net) FILTER (WHERE {win(w)}) out{w}"]
    for w in (7, 30, 90):
        agg += [f"SUM(n_in) FILTER (WHERE {win(w)}) nin{w}", f"SUM(n_out) FILTER (WHERE {win(w)}) nout{w}",
                f"SUM(n_cp) FILTER (WHERE {win(w)}) scp{w}"]
    for w in (30, 90):
        agg += [f"SUM(inflow) FILTER (WHERE sym='USDT' AND {win(w)}) inu{w}", f"SUM(inflow - net) FILTER (WHERE sym='USDT' AND {win(w)}) outu{w}"]
    c.execute(f"""CREATE TABLE fs AS SELECT p.address, p.D, {', '.join(agg)} FROM pr p JOIN st s ON s.address = p.address AND s."day" < p.D GROUP BY p.address, p.D""")
    print("fs xong", flush=True)
    c.execute(f"""CREATE TABLE fa AS SELECT p.address, p.D, SUM(n) ntx_all, SUM(n) FILTER (WHERE {win(30)}) ntx30,
                    SUM(n_cp) deg_all, SUM(n_cp) FILTER (WHERE {win(30)}) deg30, p.D - MIN(s."day") age, p.D - MAX(s."day") recency,
                    COUNT(*) active_days, COUNT(*) FILTER (WHERE {win(7)}) act7, COUNT(*) FILTER (WHERE {win(30)}) act30,
                    COUNT(*) FILTER (WHERE {win(90)}) act90, MAX(n_tok) ntok_max, MAX(n) max_daily_n
                  FROM pr p JOIN hall s ON s.address = p.address AND s."day" < p.D GROUP BY p.address, p.D""")
    print("fa xong", flush=True)
    # (D) first-order exposure to addresses frozen before d_T
    c.execute(f"""CREATE TABLE fr AS SELECT src, dst, value / 1e6 v, CAST(block_timestamp AS DATE) "day" FROM read_parquet('{PASS}/f_raw/*.parquet')""")
    c.execute("""CREATE TABLE ex AS
        SELECT x.a, x.cp, x."day", x.vin, x.vout, f.fday FROM (
          SELECT dst a, src cp, "day", v vin, 0.0 vout FROM fr UNION ALL SELECT src, dst, "day", 0.0, v FROM fr) x
        JOIN fz f ON f.address = x.cp WHERE x.a IN (SELECT DISTINCT address FROM pr)""")
    c.execute(f"""CREATE TABLE fe AS SELECT p.address, p.D, COUNT(DISTINCT cp) x_ncp, COUNT(*) x_ntx, COUNT(*) FILTER (WHERE {win(30)}) x_ntx30,
                    SUM(vin) x_in, SUM(vin) FILTER (WHERE {win(30)}) x_in30, SUM(vout) x_out, SUM(vout) FILTER (WHERE {win(30)}) x_out30,
                    p.D - MAX(s."day") x_rec
                  FROM pr p JOIN ex s ON s.a = p.address AND s."day" < p.D AND s.fday < p.D GROUP BY p.address, p.D""")
    print("fe xong", flush=True)
    c.execute("""CREATE TABLE feat AS SELECT pr.address, pr.D, fs.* EXCLUDE (address, D), fa.* EXCLUDE (address, D), fe.* EXCLUDE (address, D)
                 FROM pr LEFT JOIN fs USING (address, D) LEFT JOIN fa USING (address, D) LEFT JOIN fe USING (address, D)""")
    c.execute(f"COPY (SELECT p.*, f.* EXCLUDE (address, D) FROM pairs p JOIN feat f USING (address, D)) TO '{OUT}/pairs.parquet' (FORMAT parquet)")
    # groups: batch (same first-freeze day) + direct transfers between two F addresses
    ff = c.sql("SELECT DISTINCT LEAST(src, dst) a, GREATEST(src, dst) b FROM fr WHERE src IN (SELECT address FROM fz) AND dst IN (SELECT address FROM fz) AND src <> dst").fetchall()
    fzl = c.sql("SELECT address, fday FROM fz").fetchall()
    par = {a: a for a, _ in fzl}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x

    def uni(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)
    first = {}
    for a, d in fzl:
        if d in first: uni(a, first[d])
        else: first[d] = a
    for a, b in ff:
        uni(a, b)
    groups = pd.DataFrame({"address": [a for a, _ in fzl], "grp": [find(a) for a, _ in fzl]})
    groups.to_parquet(f"{OUT}/groups.parquet")
    info["n_ff_edges"] = len(ff); info["n_groups"] = int(groups.grp.nunique())
    info["largest_group"] = int(groups.grp.value_counts().iloc[0])
    # direct neighbours (3 tokens) of F addresses, keeping only neighbours present in the sample
    c.execute(f"""COPY (SELECT DISTINCT cp f_address, a nbr FROM ex WHERE a IN (SELECT address FROM pairs WHERE role <> 'pos'))
                  TO '{OUT}/nbr.parquet' (FORMAT parquet)""")
    json.dump(info, open(f"{OUT}/build.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(info, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
