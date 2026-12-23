"""Dense base-rate set for USDT: every address of the 5% hash sample that is eligible on each test day with a positive
(no cap of 2,000 per day as in g2_build.py); same candidate definition and same feature queries.
    python src/g2_dense.py → <DATA>/g2/base_dense.parquet, g2/base_dense.json
Check: rows that share (address, D) with the base-rate set of pairs.parquet must have identical features.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, duckdb
import params as P
import g2_build as B

OUT = B.OUT; G1 = B.G1; PASS = B.PASS; S = B.SAMPLE
BATCH = 20


def main():
    t0 = time.time(); c = duckdb.connect(); c.execute("SET memory_limit='36GB'"); c.execute(f"SET temp_directory='{OUT}/_tmp_dense'")
    c.execute(f"CREATE TABLE tokmap AS SELECT * FROM (VALUES ('{P.USDT}','USDT'),('{P.USDC}','USDC'),('{P.PYUSD}','PYUSD')) t(contract, sym)")
    # fz, evx: as in g2_build.py
    c.execute(f"""CREATE TABLE fz AS
      WITH f AS (SELECT address, first_ban_ts tf, first_token token FROM '{G1}/frozen_set.parquet'),
           pr AS (SELECT target address, MIN(t_submit) t_submit FROM '{G1}/proposals.parquet' WHERE action='ban' GROUP BY 1)
      SELECT f.address, f.token, f.tf, CASE WHEN f.token='USDT' AND pr.t_submit <= f.tf THEN pr.t_submit END t_prop,
             CAST(to_timestamp(f.tf) AT TIME ZONE 'UTC' AS DATE) fday
      FROM f LEFT JOIN pr USING (address)""")
    c.execute(f"""CREATE TABLE evx AS SELECT address, CAST(to_timestamp(MIN(t)) AT TIME ZONE 'UTC' AS DATE) ev_day FROM (
                    SELECT address, COALESCE(t_prop, tf) t FROM fz UNION ALL
                    SELECT target, t_submit FROM '{G1}/proposals.parquet' WHERE action='ban') GROUP BY 1""")
    c.execute(f"""CREATE TABLE st AS SELECT m.sym, s.address, s."day", s.net / 1e6 net, COALESCE(s.inflow, 0) / 1e6 inflow,
                         s.n_in, s.n_out, s.n_cp FROM read_parquet('{PASS}/s_tok/*.parquet') s JOIN tokmap m ON s.token = m.contract
                  WHERE {S.format(a='s.address')}""")
    c.execute(f"""CREATE TABLE hall AS SELECT address, "day", n_in + n_out n, n_cp, n_tok FROM read_parquet('{PASS}/s_all/*.parquet')
                  WHERE {S.format(a='address')}""")
    print("st, hall done", round(time.time() - t0), flush=True)
    c.execute("""CREATE TABLE hv AS SELECT address, "day" d0, LEAD("day", 1, DATE '2100-01-01') OVER w d1,
                    SUM(n) OVER (w ROWS UNBOUNDED PRECEDING) cum FROM hall WINDOW w AS (PARTITION BY address ORDER BY "day")""")
    c.execute("DELETE FROM hv WHERE cum < 5")
    c.execute("""CREATE TABLE iv AS SELECT * FROM (
                    SELECT address, "day" d0, LEAD("day", 1, DATE '2100-01-01') OVER w d1, SUM(net) OVER (w ROWS UNBOUNDED PRECEDING) bal
                    FROM st WHERE sym = 'USDT' WINDOW w AS (PARTITION BY address ORDER BY "day")) WHERE bal >= 1000""")
    pairs = pd.read_parquet(f"{OUT}/pairs.parquet", columns=["token", "role", "D"])
    days = sorted(pairs[(pairs.token == "USDT") & (pairs.role == "base")].D.unique())
    c.register("days_df", pd.DataFrame({"d": pd.to_datetime(days).date}))
    c.execute("CREATE TABLE pd_ AS SELECT CAST(d AS DATE) d FROM days_df")
    c.execute("""CREATE TABLE prall AS SELECT DISTINCT iv.address, p.d D FROM pd_ p
                    JOIN iv ON iv.d0 < p.d AND p.d <= iv.d1
                    JOIN hv ON hv.address = iv.address AND hv.d0 < p.d AND p.d <= hv.d1
                    LEFT JOIN evx ON evx.address = iv.address
                    WHERE evx.ev_day IS NULL OR evx.ev_day > p.d + 31""")
    n = c.sql("SELECT COUNT(*), COUNT(DISTINCT address) FROM prall").fetchall()[0]
    print("candidates:", n, "days:", len(days), round(time.time() - t0), flush=True)
    c.execute(f"""CREATE TABLE fr AS SELECT src, dst, value / 1e6 v, CAST(block_timestamp AS DATE) "day" FROM read_parquet('{PASS}/f_raw/*.parquet')""")
    c.execute("""CREATE TABLE ex AS
        SELECT x.a, x.cp, x."day", x.vin, x.vout, f.fday FROM (
          SELECT dst a, src cp, "day", v vin, 0.0 vout FROM fr UNION ALL SELECT src, dst, "day", 0.0, v FROM fr) x
        JOIN fz f ON f.address = x.cp WHERE x.a IN (SELECT DISTINCT address FROM prall)""")
    print("ex done", round(time.time() - t0), flush=True)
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
    os.makedirs(f"{OUT}/_dense_parts", exist_ok=True)
    for bi in range(0, len(days), BATCH):
        ds = days[bi:bi + BATCH]; lo, hi = pd.Timestamp(ds[0]).date(), pd.Timestamp(ds[-1]).date()
        c.execute(f"CREATE OR REPLACE TABLE pr AS SELECT * FROM prall WHERE D BETWEEN DATE '{lo}' AND DATE '{hi}'")
        c.execute(f"""CREATE OR REPLACE TABLE fs AS SELECT p.address, p.D, {', '.join(agg)} FROM pr p JOIN st s ON s.address = p.address AND s."day" < p.D GROUP BY p.address, p.D""")
        c.execute(f"""CREATE OR REPLACE TABLE fa AS SELECT p.address, p.D, SUM(n) ntx_all, SUM(n) FILTER (WHERE {win(30)}) ntx30,
                    SUM(n_cp) deg_all, SUM(n_cp) FILTER (WHERE {win(30)}) deg30, p.D - MIN(s."day") age, p.D - MAX(s."day") recency,
                    COUNT(*) active_days, COUNT(*) FILTER (WHERE {win(7)}) act7, COUNT(*) FILTER (WHERE {win(30)}) act30,
                    COUNT(*) FILTER (WHERE {win(90)}) act90, MAX(n_tok) ntok_max, MAX(n) max_daily_n
                  FROM pr p JOIN hall s ON s.address = p.address AND s."day" < p.D GROUP BY p.address, p.D""")
        c.execute(f"""CREATE OR REPLACE TABLE fe AS SELECT p.address, p.D, COUNT(DISTINCT cp) x_ncp, COUNT(*) x_ntx, COUNT(*) FILTER (WHERE {win(30)}) x_ntx30,
                    SUM(vin) x_in, SUM(vin) FILTER (WHERE {win(30)}) x_in30, SUM(vout) x_out, SUM(vout) FILTER (WHERE {win(30)}) x_out30,
                    p.D - MAX(s."day") x_rec
                  FROM pr p JOIN ex s ON s.a = p.address AND s."day" < p.D AND s.fday < p.D GROUP BY p.address, p.D""")
        c.execute(f"""COPY (SELECT pr.address, pr.D, fs.* EXCLUDE (address, D), fa.* EXCLUDE (address, D), fe.* EXCLUDE (address, D)
                 FROM pr LEFT JOIN fs USING (address, D) LEFT JOIN fa USING (address, D) LEFT JOIN fe USING (address, D))
                 TO '{OUT}/_dense_parts/p{bi:04d}.parquet' (FORMAT parquet)""")
        print("batch", bi, lo, hi, round(time.time() - t0), flush=True)
    c.execute(f"COPY (SELECT * FROM read_parquet('{OUT}/_dense_parts/*.parquet')) TO '{OUT}/base_dense.parquet' (FORMAT parquet)")
    # check against the base-rate set of pairs.parquet
    old = pd.read_parquet(f"{OUT}/pairs.parquet"); old = old[(old.token == "USDT") & (old.role == "base")]
    new = pd.read_parquet(f"{OUT}/base_dense.parquet"); new["D"] = pd.to_datetime(new["D"]); old["D"] = pd.to_datetime(old["D"])
    m = old.merge(new, on=["address", "D"], suffixes=("_o", "_n"))
    feats = [x for x in new.columns if x not in ("address", "D")]
    bad = {f: int((~(np.isclose(m[f + "_o"].astype(float), m[f + "_n"].astype(float), rtol=1e-9, atol=1e-6, equal_nan=True))).sum()) for f in feats}
    info = dict(n_rows=len(new), n_days=int(new.D.nunique()), per_day_median=float(new.groupby("D").size().median()),
                old_base_rows=len(old), matched_rows=len(m), mismatched_cells={k: v for k, v in bad.items() if v}, seconds=round(time.time() - t0))
    json.dump(info, open(f"{OUT}/base_dense.json", "w"), indent=1); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
