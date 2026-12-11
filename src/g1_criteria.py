"""G1 — criteria (b)-(d) and accompanying figures, from the event table (RPC) + token-transfer scan (AWS).
    python src/g1_criteria.py            # writes <DATA>/g1/criteria.json
Definitions (fixed before seeing the full results, 24/11/2026):
- Freezing of an address = its FIRST ban (any token) — frozen_set.parquet.
- Forecast time T: USDT = earliest Submission proposing a ban for the same address (<= ban time) - 24 hours; USDC, PYUSD = freeze time - 24 hours.
- Balance = cumulative USDT+USDC+PYUSD transfers (f_raw, unit 1e-6, 1 token = 1 USD), only transfers with time < T.
  (DestroyedBlackFunds occurs after freezing, so it does not affect the pre-freeze balance.)
- (b) max pooled 3-token balance in [freeze - 30 days, freeze) >= 1,000 USD
      AND number of transfers of any token (f_all, DAYS before the day of T, lower bound) >= 5.
- (c) 10 largest batches in set (b): batch = same UTC freeze day (covers the same transaction); batches by transaction are also reported.
- (d) mean number of (b) addresses per week over the last 26 weeks (up to the cut date 22/11/2026).
- "New" address: total transfers of any token before the day of T < 5, OR first transfer day within 30 days before T.
If the scan is incomplete, only addresses whose freeze day <= the last continuously scanned day are considered (recorded in the output file).
"""
import json, os, sys, datetime as dt
sys.path.insert(0, os.path.dirname(__file__))
import params as P
import duckdb

G1 = f"{P.DATA}/g1"; PASS = f"{P.DATA}/aws/pass"
CUT = "2026-11-22"


def q(c, s):
    r = c.sql(s); cols = r.columns
    return [dict(zip(cols, x)) for x in r.fetchall()]


def one(c, s):
    return c.sql(s).fetchall()[0][0]


def covered_until():
    have = {f[5:15] for f in os.listdir(f"{PASS}/f_raw") if f.endswith(".parquet")}
    d = dt.date(2017, 11, 28)
    while str(d) in have:
        d += dt.timedelta(1)
    return str(d - dt.timedelta(1)), len(have)


def main():
    cov, nfiles = covered_until()
    c = duckdb.connect(); o = {"pass_covered_until": cov, "pass_days": nfiles, "cutoff": CUT}
    c.execute(f"CREATE VIEW ev AS SELECT * FROM '{G1}/events.parquet'")
    c.execute(f"""CREATE TABLE fz0 AS
      WITH f AS (SELECT address, first_ban_ts tf, first_token token FROM '{G1}/frozen_set.parquet'),
           b AS (SELECT address, token, ts, ANY_VALUE(tx) tx FROM ev WHERE type='ban' GROUP BY ALL),
           pr AS (SELECT target address, MIN(t_submit) t_submit FROM '{G1}/proposals.parquet' WHERE action='ban' GROUP BY 1)
      SELECT f.address, f.token, f.tf, b.tx tx_freeze,
             CASE WHEN f.token='USDT' AND pr.t_submit <= f.tf THEN pr.t_submit END t_prop,
             year(to_timestamp(f.tf) AT TIME ZONE 'UTC') yr,
             CAST(to_timestamp(f.tf) AT TIME ZONE 'UTC' AS DATE) d_freeze
      FROM f LEFT JOIN b ON b.address=f.address AND b.token=f.token AND b.ts=f.tf
             LEFT JOIN pr ON pr.address=f.address""")
    c.execute("""CREATE TABLE fz AS SELECT *, COALESCE(t_prop, tf) - 86400 tT,
                 CAST(to_timestamp(COALESCE(t_prop, tf) - 86400) AT TIME ZONE 'UTC' AS DATE) d_T FROM fz0""")
    o["usdt_without_proposal"] = one(c, "SELECT COUNT(*) FROM fz WHERE token='USDT' AND t_prop IS NULL")
    c.execute(f"CREATE TABLE fz_in AS SELECT * FROM fz WHERE d_freeze <= DATE '{cov}'")
    o["n_frozen_total"] = one(c, "SELECT COUNT(*) FROM fz")
    o["n_frozen_in_coverage"] = one(c, "SELECT COUNT(*) FROM fz_in")
    # transfers of the 3 tokens of F, by address side: +in, -out
    c.execute(f"""CREATE TABLE mv AS
      WITH r AS (SELECT src, dst, value/1e6 v, epoch(block_timestamp) t FROM read_parquet('{PASS}/f_raw/*.parquet'))
      SELECT dst address, t, v d FROM r WHERE dst IN (SELECT address FROM fz_in)
      UNION ALL SELECT src, t, -v FROM r WHERE src IN (SELECT address FROM fz_in)""")
    c.execute("""CREATE TABLE bal AS
      SELECT f.address,
        COALESCE(SUM(m.d) FILTER (WHERE m.t < f.tf - 30*86400), 0) b_w0,
        COALESCE(SUM(m.d) FILTER (WHERE m.t < f.tT), 0) b_T,
        COALESCE(SUM(m.d) FILTER (WHERE m.t < f.tf), 0) b_freeze
      FROM fz_in f LEFT JOIN mv m USING (address) GROUP BY f.address""")
    # max balance in the 30-day window = balance at window start + max(0, max cumulative sum in window)
    c.execute("""CREATE TABLE wmax AS
      WITH w AS (SELECT m.address, m.t, m.d FROM mv m JOIN fz_in f USING (address) WHERE m.t >= f.tf - 30*86400 AND m.t < f.tf),
           cs AS (SELECT address, SUM(d) OVER (PARTITION BY address ORDER BY t ROWS UNBOUNDED PRECEDING) cum FROM w)
      SELECT address, MAX(cum) mx FROM cs GROUP BY 1""")
    # history of all tokens (f_all, by day)
    c.execute(f"""CREATE TABLE hist AS
      WITH a AS (SELECT address, "day", n_in + n_out n FROM read_parquet('{PASS}/f_all/*.parquet'))
      SELECT f.address, COALESCE(SUM(a.n) FILTER (WHERE a."day" < f.d_T), 0) n_before_T,
             MIN(a."day") FILTER (WHERE a."day" < f.d_T) first_day
      FROM fz_in f LEFT JOIN a USING (address) GROUP BY 1""")
    c.execute("""CREATE TABLE g AS SELECT f.*, b.b_w0, b.b_T, b.b_freeze,
                   b.b_w0 + GREATEST(COALESCE(w.mx, 0), 0) max30, h.n_before_T, h.first_day,
                   (b.b_w0 + GREATEST(COALESCE(w.mx, 0), 0) >= 1000) ok_bal, (h.n_before_T >= 5) ok_hist,
                   (h.n_before_T < 5 OR h.first_day IS NULL OR h.first_day >= f.d_T - 30) is_new
                 FROM fz_in f JOIN bal b USING (address) LEFT JOIN wmax w USING (address) JOIN hist h USING (address)""")
    c.execute("CREATE VIEW gb AS SELECT * FROM g WHERE ok_bal AND ok_hist")
    o["b"] = {"n_pass": one(c, "SELECT COUNT(*) FROM gb"),
              "n_ok_balance": one(c, "SELECT COUNT(*) FROM g WHERE ok_bal"),
              "n_ok_history": one(c, "SELECT COUNT(*) FROM g WHERE ok_hist"),
              "by_token": q(c, "SELECT token, COUNT(*) n, SUM(ok_bal::INT) ok_bal, SUM(ok_hist::INT) ok_hist, SUM((ok_bal AND ok_hist)::INT) ok_b FROM g GROUP BY 1 ORDER BY 1"),
              "by_year": q(c, "SELECT yr, COUNT(*) n, SUM((ok_bal AND ok_hist)::INT) ok_b FROM g GROUP BY 1 ORDER BY 1"),
              "threshold": 1500}
    nb = max(o["b"]["n_pass"], 1)
    o["c"] = {"top10_by_day": q(c, "SELECT d_freeze, COUNT(*) n FROM gb GROUP BY 1 ORDER BY n DESC LIMIT 10"),
              "top10_by_tx": q(c, "SELECT tx_freeze, COUNT(*) n FROM gb GROUP BY 1 ORDER BY n DESC LIMIT 10")}
    o["c"]["share_day"] = round(sum(r["n"] for r in o["c"]["top10_by_day"]) / nb, 4)
    o["c"]["share_tx"] = round(sum(r["n"] for r in o["c"]["top10_by_tx"]) / nb, 4)
    o["c"]["threshold"] = 0.5
    wk0 = dt.date.fromisoformat(CUT) - dt.timedelta(weeks=26) + dt.timedelta(1)
    o["d"] = {"window": [str(wk0), CUT], "complete": cov >= CUT,
              "mean_per_week": one(c, f"SELECT COUNT(*) / 26.0 FROM gb WHERE d_freeze BETWEEN DATE '{wk0}' AND DATE '{CUT}'"),
              "threshold": 8,
              "weekly": [r[0] for r in c.sql(f"""WITH w AS (SELECT range wk FROM range(0, 26)),
                        x AS (SELECT CAST(floor((d_freeze - DATE '{wk0}') / 7) AS BIGINT) wk FROM gb WHERE d_freeze BETWEEN DATE '{wk0}' AND DATE '{CUT}')
                        SELECT COUNT(x.wk) FROM w LEFT JOIN x USING (wk) GROUP BY w.wk ORDER BY w.wk""").fetchall()]}
    wl = sorted(o["d"]["weekly"])
    o["d"]["median_week"] = (wl[12] + wl[13]) / 2
    o["d"]["mean_drop_max_week"] = round(sum(wl[:-1]) / 25, 3)
    o["d"]["mean_last_13_weeks"] = round(sum(o["d"]["weekly"][13:]) / 13, 3)
    o["top10_balance_at_freeze"] = q(c, "SELECT token, yr, round(b_freeze) usd, n_before_T FROM g ORDER BY b_freeze DESC LIMIT 10")
    o["extra"] = {
        "balance_at_freeze_quantiles": q(c, "SELECT quantile_cont(b_freeze, [0.1,0.25,0.5,0.75,0.9,0.99]) q, AVG((abs(b_freeze) < 1)::INT) share_zero_lt1usd, AVG((b_freeze < -1)::INT) share_negative FROM g"),
        "balance_at_freeze_by_token": q(c, "SELECT token, COUNT(*) n, median(b_freeze) med, AVG((abs(b_freeze) < 1)::INT) share_zero, SUM(GREATEST(b_freeze,0)) total_usd FROM g GROUP BY 1 ORDER BY 1"),
        "balance_at_T_vs_freeze": q(c, "SELECT SUM(GREATEST(b_T,0)) usd_at_T, SUM(GREATEST(b_freeze,0)) usd_at_freeze, AVG((b_T >= 1000)::INT) share_T_ge1000 FROM g"),
        "new_address_by_token_year": q(c, "SELECT token, yr, COUNT(*) n, SUM(is_new::INT) n_new, ROUND(100.0*AVG(is_new::INT),1) pct FROM g GROUP BY 1,2 ORDER BY 1,2"),
        "negative_balance_note": "negative balance < -1 USD signals missing transfers (e.g. mint without a Transfer event); check when present"}
    json.dump(o, open(f"{G1}/criteria.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(o, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
