"""Scope cross-table: "new" addresses (G1 definition) × eligible for G2 evaluation (positive present in pairs.parquet).
Answers a reviewer comment: is the 60.5% "new" consistent with the share not eligible for forecasting?
    python src/g2_scope.py   → <DATA>/g2/scope.json
No definition is changed; only recounting. The "new" definition is copied verbatim from g1_criteria.py.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import params as P
import duckdb

G1 = f"{P.DATA}/g1"; G2 = f"{P.DATA}/g2"; PASS = f"{P.DATA}/aws/pass"


def main():
    c = duckdb.connect()
    c.execute(f"CREATE VIEW ev AS SELECT * FROM '{G1}/events.parquet'")
    c.execute(f"""CREATE TABLE fz AS
      WITH f AS (SELECT address, first_ban_ts tf, first_token token FROM '{G1}/frozen_set.parquet'),
           pr AS (SELECT target address, MIN(t_submit) t_submit FROM '{G1}/proposals.parquet' WHERE action='ban' GROUP BY 1)
      SELECT f.address, f.token, f.tf, year(to_timestamp(f.tf) AT TIME ZONE 'UTC') yr,
             CAST(to_timestamp(COALESCE(CASE WHEN f.token='USDT' AND pr.t_submit <= f.tf THEN pr.t_submit END, f.tf) - 86400)
                  AT TIME ZONE 'UTC' AS DATE) d_T
      FROM f LEFT JOIN pr ON pr.address=f.address""")
    c.execute(f"""CREATE TABLE hist AS
      WITH a AS (SELECT address, "day", n_in + n_out n FROM read_parquet('{PASS}/f_all/*.parquet'))
      SELECT f.address, COALESCE(SUM(a.n) FILTER (WHERE a."day" < f.d_T), 0) n_before_T,
             MIN(a."day") FILTER (WHERE a."day" < f.d_T) first_day
      FROM fz f LEFT JOIN a USING (address) GROUP BY 1""")
    c.execute(f"""CREATE TABLE pos AS SELECT DISTINCT address, token FROM '{G2}/pairs.parquet' WHERE role='pos'""")
    c.execute("""CREATE TABLE g AS SELECT f.address, f.token, f.yr,
                   (h.n_before_T < 5 OR h.first_day IS NULL OR h.first_day >= f.d_T - 30) is_new,
                   (h.n_before_T >= 5) ok_hist,
                   (p.address IS NOT NULL) eligible
                 FROM fz f JOIN hist h USING (address) LEFT JOIN pos p ON p.address=f.address AND p.token=f.token""")
    q = lambda s: [dict(zip(r.columns, x)) for r in [c.sql(s)] for x in r.fetchall()]
    o = {
        "n_frozen": c.sql("SELECT COUNT(*) FROM g").fetchall()[0][0],
        "crosstab_all": q("SELECT is_new, eligible, COUNT(*) n FROM g GROUP BY ALL ORDER BY ALL"),
        "by_token": q("""SELECT token, COUNT(*) n, SUM(is_new::INT) n_new, SUM(eligible::INT) n_elig,
                          SUM((NOT eligible)::INT) n_inelig,
                          SUM((NOT eligible AND is_new)::INT) inelig_new,
                          SUM((NOT eligible AND NOT is_new AND NOT ok_hist)::INT) inelig_hist_only,
                          SUM((NOT eligible AND NOT is_new AND ok_hist)::INT) inelig_old_lowbal,
                          SUM((eligible AND is_new)::INT) elig_but_new
                        FROM g GROUP BY 1 ORDER BY 1"""),
        "note": "is_new per g1_criteria (n<5 before day T or first transfer within 30 days); eligible = positive present in g2/pairs.parquet "
                "(token-k balance at T >= 1,000 USD and >= 5 transfers). inelig_old_lowbal = has history, not 'new', but token-k balance < 1,000.",
    }
    tot = o["n_frozen"]; ne = sum(r["n_inelig"] for r in o["by_token"]); nn = sum(r["n_new"] for r in o["by_token"])
    o["share_new"] = round(nn / tot, 4); o["share_ineligible"] = round(ne / tot, 4)
    json.dump(o, open(f"{G2}/scope.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(o, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    main()
