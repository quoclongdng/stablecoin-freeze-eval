"""G2 — DESCRIPTIVE figures needed for the design (no model is run, no model results are viewed).
    python src/g2_describe.py      → <DATA>/g2/describe.json
Rules fixed BEFORE counting (25/11/2026, recorded in the pre-specified evaluation design):
- Time T as in G1: USDT = earliest Submission proposing a ban (<= ban time) - 24 hours; USDC/PYUSD (and USDT without a proposal) = freeze time - 24 hours.
  d_T = UTC day of T. Every figure "at T" uses only DAYS < d_T (daily aggregate tables s_tok/s_all/f_all), identically for positives and negatives.
- Eligible set at T (token k): token-k balance at T >= 1,000 USD AND total transfers of any token on days < d_T >= 5.
  Secondary version: pooled 3-token balance >= 1,000 USD.
- Later unfreezing: address with UnBlacklisted/RemovedBlackList/Unfreeze after the first ban, same token.
- Folds (USDT): USDT positives in the eligible set, ordered by T; the second half is split into 4 consecutive chunks with equal numbers of positives;
  the start day of each chunk is the start day of the test fold. USDC/PYUSD use the same day boundaries.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import params as P
import duckdb

G1 = f"{P.DATA}/g1"; PASS = f"{P.DATA}/aws/pass"; OUT = f"{P.DATA}/g2"
TH = 1000 * 1e6   # 1,000 USD, base unit 1e-6


def q(c, s):
    r = c.sql(s); cols = r.columns
    return [dict(zip(cols, x)) for x in r.fetchall()]


def one(c, s):
    return c.sql(s).fetchall()[0][0]


def main():
    os.makedirs(OUT, exist_ok=True)
    c = duckdb.connect(); o = {"rules": __doc__}
    c.execute(f"""CREATE TABLE tokmap AS SELECT * FROM (VALUES ('{P.USDT}','USDT'),('{P.USDC}','USDC'),('{P.PYUSD}','PYUSD')) t(contract, sym)""")
    c.execute(f"""CREATE TABLE fz AS
      WITH f AS (SELECT address, first_ban_ts tf, first_token token FROM '{G1}/frozen_set.parquet'),
           pr AS (SELECT target address, MIN(t_submit) t_submit FROM '{G1}/proposals.parquet' WHERE action='ban' GROUP BY 1),
           ub AS (SELECT DISTINCT e.address, e.token FROM '{G1}/events.parquet' e JOIN f ON e.address=f.address AND e.token=f.token
                  WHERE e.type='unban' AND e.ts > f.tf)
      SELECT f.address, f.token, f.tf, CASE WHEN f.token='USDT' AND pr.t_submit <= f.tf THEN pr.t_submit END t_prop,
             ub.address IS NOT NULL later_unfrozen
      FROM f LEFT JOIN pr USING (address) LEFT JOIN ub ON ub.address=f.address AND ub.token=f.token""")
    c.execute("""CREATE OR REPLACE TABLE fz AS SELECT *, COALESCE(t_prop, tf) - 86400 tT,
                 CAST(to_timestamp(COALESCE(t_prop, tf) - 86400) AT TIME ZONE 'UTC' AS DATE) d_T,
                 year(to_timestamp(COALESCE(t_prop, tf) - 86400) AT TIME ZONE 'UTC') yr FROM fz""")
    c.execute(f"""CREATE TABLE st AS SELECT m.sym, s.address, s."day", s.net, s.n_in + s.n_out n
                  FROM read_parquet('{PASS}/s_tok/*.parquet') s JOIN tokmap m ON s.token = m.contract""")
    # per-token balance at T and history of positives (same daily aggregate tables as negatives)
    c.execute("""CREATE TABLE pb AS SELECT f.address,
                   COALESCE(SUM(s.net) FILTER (WHERE s.sym = f.token), 0) b_tok,
                   COALESCE(SUM(s.net), 0) b_all,
                   COALESCE(SUM(s.net) FILTER (WHERE s.sym = 'USDT'), 0) b_usdt
                 FROM fz f LEFT JOIN st s ON s.address = f.address AND s."day" < f.d_T GROUP BY 1""")
    c.execute(f"""CREATE TABLE ph AS SELECT f.address, COALESCE(SUM(a.n_in + a.n_out), 0) n_hist
                  FROM fz f LEFT JOIN read_parquet('{PASS}/f_all/*.parquet') a ON a.address = f.address AND a."day" < f.d_T GROUP BY 1""")
    c.execute(f"""CREATE TABLE pos AS SELECT f.*, b.b_tok, b.b_all, b.b_usdt, h.n_hist,
                   (b.b_tok >= {TH} AND h.n_hist >= 5) elig, (b.b_all >= {TH} AND h.n_hist >= 5) elig_all
                  FROM fz f JOIN pb b USING (address) JOIN ph h USING (address)""")
    o["positives"] = {
        "n_frozen": one(c, "SELECT COUNT(*) FROM pos"),
        "n_eligible_token_balance": one(c, "SELECT COUNT(*) FROM pos WHERE elig"),
        "n_eligible_combined_balance": one(c, "SELECT COUNT(*) FROM pos WHERE elig_all"),
        "n_ok_balance_token": one(c, f"SELECT COUNT(*) FROM pos WHERE b_tok >= {TH}"),
        "n_ok_hist": one(c, "SELECT COUNT(*) FROM pos WHERE n_hist >= 5"),
        "by_token": q(c, "SELECT token, COUNT(*) n, SUM(elig::INT) elig, SUM(elig_all::INT) elig_all, SUM((elig AND NOT later_unfrozen)::INT) elig_never_unfrozen FROM pos GROUP BY 1 ORDER BY 1"),
        "by_token_year": q(c, "SELECT token, yr, COUNT(*) n, SUM(elig::INT) elig FROM pos GROUP BY 1,2 ORDER BY 1,2"),
        "threshold_flag_1500": None}
    o["positives"]["threshold_flag_1500"] = o["positives"]["n_eligible_token_balance"] < 1500
    # description 4: share of USD at T
    o["usd_at_T"] = {
        "all_frozen_token_usd": one(c, "SELECT SUM(GREATEST(b_tok,0))/1e6 FROM pos"),
        "eligible_token_usd": one(c, "SELECT SUM(GREATEST(b_tok,0))/1e6 FROM pos WHERE elig"),
        "all_frozen_combined_usd": one(c, "SELECT SUM(GREATEST(b_all,0))/1e6 FROM pos"),
        "eligible_combined_usd": one(c, "SELECT SUM(GREATEST(b_all,0))/1e6 FROM pos WHERE elig_all"),
        "usdt_all_frozen_usd": one(c, "SELECT SUM(GREATEST(b_tok,0))/1e6 FROM pos WHERE token='USDT'"),
        "usdt_eligible_usd": one(c, "SELECT SUM(GREATEST(b_tok,0))/1e6 FROM pos WHERE token='USDT' AND elig"),
        "eligible_b_tok_quantiles_usd": q(c, "SELECT token, quantile_cont(b_tok/1e6, [0.5,0.9,0.95,0.99]) q, MAX(b_tok)/1e6 mx, SUM((b_tok > 1e12)::INT) n_gt_1m FROM pos WHERE elig GROUP BY 1 ORDER BY 1")}
    # largest address at freeze (pooled balance up to the freeze day) — no address is written
    c.execute("""CREATE TABLE bf AS SELECT f.address, COALESCE(SUM(s.net), 0) b_fz FROM fz f LEFT JOIN st s
                 ON s.address = f.address AND s."day" <= CAST(to_timestamp(f.tf) AT TIME ZONE 'UTC' AS DATE) GROUP BY 1""")
    w = c.sql("SELECT address FROM bf ORDER BY b_fz DESC LIMIT 1").fetchall()[0][0]
    o["largest_at_freeze"] = q(c, f"""SELECT p.token, p.yr, b.b_fz/1e6 usd_at_freeze_day, p.b_tok/1e6 usd_at_T_token, p.b_all/1e6 usd_at_T_combined,
                                     p.n_hist, p.elig, p.later_unfrozen, (p.tf - p.tT)/3600.0 hours_T_to_freeze
                                     FROM pos p JOIN bf b USING (address) WHERE p.address = '{w}'""")
    # recompute the balance at T to the second (f_raw) for this address, to compare with the 3.71 billion of G1
    o["largest_at_freeze_exact_bT"] = one(c, f"""SELECT COALESCE(SUM(CASE WHEN dst='{w}' THEN value WHEN src='{w}' THEN -value END), 0)/1e6
        FROM read_parquet('{PASS}/f_raw/*.parquet') WHERE (src='{w}' OR dst='{w}')
          AND epoch(block_timestamp) < (SELECT tT FROM fz WHERE address='{w}')""")
    o["lag_T_to_freeze_hours"] = q(c, "SELECT token, quantile_cont((tf - tT)/3600.0, [0.5,0.9,0.99]) q, SUM(((tf - tT) > 30*86400)::INT) n_gt_30d FROM pos GROUP BY 1 ORDER BY 1")
    # folds
    folds = c.sql("""WITH e AS (SELECT tT, d_T, ROW_NUMBER() OVER (ORDER BY tT) rn, COUNT(*) OVER () n FROM pos WHERE token='USDT' AND elig)
                     SELECT MIN(d_T) FROM e WHERE rn > n/2 GROUP BY floor((rn - n/2 - 1) / ((n - n/2) / 4.0)) ORDER BY 1""").fetchall()
    starts = [str(r[0]) for r in folds][:4]
    o["fold_test_starts"] = starts
    bounds = starts + ["2026-11-23"]
    o["fold_counts"] = [q(c, f"""SELECT '{bounds[i]}' start, '{bounds[i+1]}' end_excl, token, COUNT(*) n_elig, SUM(GREATEST(b_tok,0))/1e6 usd
                               FROM pos WHERE elig AND d_T >= DATE '{bounds[i]}' AND d_T < DATE '{bounds[i+1]}' GROUP BY token ORDER BY token""") for i in range(4)]
    # negative population (hash sample S, excluding all F addresses): number of addresses in the USDT eligible set on days with a USDT positive
    c.execute("CREATE TABLE fset AS SELECT address FROM fz")
    c.execute("""CREATE TABLE iv AS SELECT sym, address, "day" d0,
                   LEAD("day", 1, DATE '2100-01-01') OVER w d1, SUM(net) OVER (w ROWS UNBOUNDED PRECEDING) bal
                 FROM st WHERE sym = 'USDT' AND address NOT IN (SELECT address FROM fset)
                 WINDOW w AS (PARTITION BY sym, address ORDER BY "day")""")
    c.execute(f"""CREATE TABLE h5 AS SELECT address, MIN("day") d5 FROM (
                   SELECT address, "day", SUM(n_in + n_out) OVER (PARTITION BY address ORDER BY "day") cum
                   FROM read_parquet('{PASS}/s_all/*.parquet')) WHERE cum >= 5 GROUP BY 1""")
    c.execute("CREATE TABLE pdays AS SELECT DISTINCT d_T d FROM pos WHERE token='USDT' AND elig")
    c.execute(f"""CREATE TABLE pool AS SELECT p.d, COUNT(*) n_pool FROM pdays p
                  JOIN iv ON iv.d0 < p.d AND p.d <= iv.d1 AND iv.bal >= {TH}
                  JOIN h5 ON h5.address = iv.address AND h5.d5 < p.d GROUP BY p.d""")
    o["negative_pool_usdt"] = {
        "sample_fraction": 3277 / 65536,
        "n_days": one(c, "SELECT COUNT(*) FROM pdays"),
        "pool_per_day_quantiles_in_S": q(c, "SELECT quantile_cont(n_pool, [0.0,0.1,0.5,0.9,1.0]) q FROM pool"),
        "pool_by_year_median_in_S": q(c, "SELECT year(d) yr, median(n_pool) med, COUNT(*) n_days FROM pool GROUP BY 1 ORDER BY 1"),
        "days_with_pool_lt_10": one(c, "SELECT COUNT(*) FROM pdays LEFT JOIN pool USING (d) WHERE COALESCE(n_pool,0) < 10")}
    json.dump(o, open(f"{OUT}/describe.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    o.pop("rules"); print(json.dumps(o, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
