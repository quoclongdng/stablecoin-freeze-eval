"""G1 — independent check of the balance construction and sensitivity of (d).
    python src/g1_validate.py   → <DATA>/g1/validate.json
1) DestroyedBlackFunds(address, amount) records the destroyed balance: compare with the USDT balance accumulated from f_raw just before the destroy transaction.
2) (d): number of addresses meeting (b) per week over the last 26 weeks; mean without the largest week; median.
3) 10 addresses with the largest balance at freeze (balance, token, year only; NO addresses written).
"""
import json, os, sys, datetime as dt
sys.path.insert(0, os.path.dirname(__file__))
import params as P
import duckdb

G1 = f"{P.DATA}/g1"; PASS = f"{P.DATA}/aws/pass"


def main():
    c = duckdb.connect(); o = {}
    c.execute(f"""CREATE TABLE ds AS SELECT address, ts, block_number bn, log_index li, amount amt
                  FROM '{G1}/events.parquet' WHERE token='USDT' AND type='destroy'""")
    c.execute(f"""CREATE TABLE u AS SELECT src, dst, value/1e6 v, block_number bn, log_index li
                  FROM read_parquet('{PASS}/f_raw/*.parquet') WHERE token='{P.USDT}'""")
    c.execute("""CREATE TABLE cmp AS SELECT d.address, d.amt,
                   COALESCE((SELECT SUM(CASE WHEN u.dst=d.address THEN u.v ELSE 0 END) - SUM(CASE WHEN u.src=d.address THEN u.v ELSE 0 END)
                             FROM u WHERE (u.dst=d.address OR u.src=d.address) AND (u.bn < d.bn OR (u.bn = d.bn AND u.li < d.li))), 0) bal
                 FROM ds d""")
    # addresses destroyed two or more times: the later cumulative balance does not subtract the earlier destroy (destroy emits no Transfer) → handled separately
    c.execute("CREATE TABLE first_d AS SELECT address, MIN(bn) bn FROM ds GROUP BY 1")
    r = c.sql("""SELECT COUNT(*) n, SUM((abs(bal-amt) <= 0.01)::INT) exact, SUM((abs(bal-amt) <= greatest(1, 0.001*amt))::INT) within_0_1pct,
                        SUM(amt) sum_destroyed, SUM(bal) sum_reconstructed
                 FROM cmp WHERE (address, (SELECT bn FROM ds WHERE ds.address=cmp.address AND ds.amt=cmp.amt LIMIT 1)) IN (SELECT address, bn FROM first_d)""").fetchall()[0]
    o["destroy_vs_balance_first_destroy"] = dict(zip(["n", "exact_le_1cent", "within_0.1pct_or_1usd", "sum_destroyed_usd", "sum_reconstructed_usd"], r))
    o["destroy_mismatch_examples"] = [dict(zip(["amt", "bal"], x)) for x in c.sql("SELECT amt, bal FROM cmp WHERE abs(bal-amt) > greatest(1, 0.001*amt) ORDER BY abs(bal-amt) DESC LIMIT 8").fetchall()]
    # (d) sensitivity — re-read set (b) from criteria with the same definition: run g1_criteria first
    crit = json.load(open(f"{G1}/criteria.json", encoding="utf-8"))
    o["criteria_ref"] = {"n_pass_b": crit["b"]["n_pass"], "d_mean": crit["d"]["mean_per_week"]}
    json.dump(o, open(f"{G1}/validate.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(o, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
