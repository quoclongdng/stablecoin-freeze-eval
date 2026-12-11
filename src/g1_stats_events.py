"""G1 — figures that need only the event table (no token transfers): HF cross-check, removal rate, proposal→execution latency, batch structure, OFAC overlap.
    python src/g1_stats_events.py
Writes <DATA>/g1/stats_events.json (every event figure in the paper comes from this file).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import params as P
import duckdb

G1 = f"{P.DATA}/g1"; HF = f"{P.DATA}/hf_cryptoalert_f3f0e38/events.parquet"
OFAC = f"{P.DATA}/ofac_20261124/eth_addresses.txt"


def q(c, s):
    r = c.sql(s); cols = r.columns
    return [dict(zip(cols, x)) for x in r.fetchall()]


def main():
    c = duckdb.connect(); o = {}
    c.execute(f"CREATE VIEW e AS SELECT *, year(to_timestamp(ts) AT TIME ZONE 'UTC') yr FROM '{G1}/events.parquet'")
    c.execute(f"CREATE VIEW p AS SELECT * FROM '{G1}/proposals.parquet'")
    c.execute(f"""CREATE VIEW h AS SELECT type, token, '0x'||lower(tx_hash) tx, CAST(log_index AS INT) li,
                  '0x'||lower(target_address) addr, CAST(block_number AS BIGINT) hb FROM '{HF}' WHERE chain='eth'""")
    o["counts"] = q(c, "SELECT token, type, COUNT(*) n, COUNT(DISTINCT address) n_addr FROM e GROUP BY ALL ORDER BY 1, 2")
    o["bans_by_year"] = q(c, "SELECT token, yr, COUNT(*) n FROM e WHERE type='ban' GROUP BY ALL ORDER BY 1, 2")
    # (a) match against HF by key (tx, log_index), within the HF block range
    hfc = []
    for tok, typ in [("USDT", "ban"), ("USDC", "ban"), ("USDT", "destroy"), ("USDT", "unban")]:
        w = f"token='{tok}' AND type='{typ}'"
        mx = c.sql(f"SELECT MAX(hb) FROM h WHERE {w}").fetchall()[0][0]
        rc = c.sql(f"SELECT COUNT(*) FROM e WHERE {w} AND block_number <= {mx}").fetchall()[0][0]
        hc = c.sql(f"SELECT COUNT(*) FROM h WHERE {w}").fetchall()[0][0]
        oc = c.sql(f"SELECT COUNT(*) FROM (SELECT tx||':'||log_index FROM e WHERE {w} AND block_number <= {mx} EXCEPT SELECT tx||':'||li FROM h WHERE {w})").fetchall()[0][0]
        oh = c.sql(f"SELECT COUNT(*) FROM (SELECT tx||':'||li FROM h WHERE {w} EXCEPT SELECT tx||':'||log_index FROM e WHERE {w})").fetchall()[0][0]
        hfc.append({"token": tok, "type": typ, "hf_max_block": mx, "chain": rc, "hf": hc, "only_chain": oc, "only_hf": oh,
                    "diff_pct": round(100 * (rc - hc) / hc, 2)})
    # proposal: HF 'preban' = Submission tx
    hp = c.sql("SELECT COUNT(*) FROM h WHERE type='preban'").fetchall()[0][0]
    mj = q(c, "SELECT p.action, COUNT(*) n, SUM(CASE WHEN p.target = h.addr THEN 1 ELSE 0 END) same_target FROM h JOIN p ON p.tx_submit = h.tx WHERE h.type='preban' GROUP BY 1")
    mxs = c.sql("SELECT MAX(p.block_submit) FROM h JOIN p ON p.tx_submit = h.tx WHERE h.type='preban'").fetchall()[0][0]
    pc = c.sql(f"SELECT COUNT(*) FROM p WHERE action='ban' AND block_submit <= {mxs}").fetchall()[0][0]
    hfc.append({"token": "USDT", "type": "preban(ban proposals)", "hf": hp, "chain_ban_proposals_to_same_block": pc,
                "hf_matched_by_action": mj, "hf_block_field_equals_submit_block": c.sql("SELECT SUM(CASE WHEN p.block_submit=h.hb THEN 1 ELSE 0 END) FROM h JOIN p ON p.tx_submit=h.tx WHERE h.type='preban'").fetchall()[0][0]})
    o["hf_reconcile"] = hfc
    # removal rate by token and freeze year (addresses banned and later unbanned)
    o["unban_rate"] = q(c, """WITH b AS (SELECT token, address, MIN(ts) tb, ANY_VALUE(yr) yr FROM e WHERE type='ban' GROUP BY 1, 2),
                               u AS (SELECT token, address, MIN(ts) tu FROM e WHERE type='unban' GROUP BY 1, 2)
                             SELECT b.token, b.yr, COUNT(*) n_frozen, COUNT(u.tu) FILTER (WHERE u.tu > b.tb) n_unfrozen,
                                    ROUND(100.0 * COUNT(u.tu) FILTER (WHERE u.tu > b.tb) / COUNT(*), 1) pct
                             FROM b LEFT JOIN u USING (token, address) GROUP BY ALL ORDER BY 1, 2""")
    # proposal → execution latency (USDT ban), hours
    o["lag_hours_usdt_ban"] = q(c, """SELECT COUNT(*) n, COUNT(t_exec) n_exec,
                 quantile_cont((t_exec - t_submit) / 3600.0, [0.1, 0.25, 0.5, 0.75, 0.9]) q,
                 AVG(CASE WHEN t_exec - t_submit < 86400 THEN 1.0 ELSE 0 END) FILTER (WHERE t_exec IS NOT NULL) share_lt_24h,
                 AVG(CASE WHEN t_exec - t_submit < 3600 THEN 1.0 ELSE 0 END) FILTER (WHERE t_exec IS NOT NULL) share_lt_1h
               FROM p WHERE action='ban'""")
    o["lag_by_year"] = q(c, """SELECT year(to_timestamp(t_submit)) yr, COUNT(t_exec) n, median((t_exec - t_submit) / 3600.0) med_h
                               FROM p WHERE action='ban' AND t_exec IS NOT NULL GROUP BY 1 ORDER BY 1""")
    # join: does each USDT AddedBlackList have an earlier ban proposal for the same address
    o["usdt_ban_with_proposal"] = q(c, """SELECT COUNT(*) n_ban, COUNT(pp.target) n_with_prop FROM e
             LEFT JOIN (SELECT target, MIN(t_submit) ts0 FROM p WHERE action='ban' GROUP BY 1) pp ON pp.target = e.address AND pp.ts0 <= e.ts
             WHERE e.token='USDT' AND e.type='ban'""")
    # batch structure over all of F (criterion b not applied): batch = UTC day
    o["batch_top10_share_all_frozen"] = q(c, f"""WITH f AS (SELECT address, first_ban_ts, strftime(to_timestamp(first_ban_ts) AT TIME ZONE 'UTC', '%Y-%m-%d') d FROM '{G1}/frozen_set.parquet'),
             l AS (SELECT d, COUNT(*) n FROM f GROUP BY 1 ORDER BY n DESC)
             SELECT (SELECT COUNT(*) FROM f) n_frozen, (SELECT SUM(n) FROM (SELECT n FROM l LIMIT 10)) top10,
                    (SELECT LIST(d || ':' || n) FROM (SELECT * FROM l LIMIT 10)) top10_days""")
    # OFAC overlap (SDN list downloaded 24/11/2026; 0x… addresses in any column, may include other EVM chains)
    ofac = {l.strip() for l in open(OFAC) if l.strip()}
    c.execute("CREATE TABLE ofac(address VARCHAR)"); c.executemany("INSERT INTO ofac VALUES (?)", [[a] for a in ofac])
    o["ofac"] = {"n_ofac_0x": len(ofac),
                 "overlap_frozen": c.sql(f"SELECT COUNT(*) FROM '{G1}/frozen_set.parquet' WHERE address IN (SELECT address FROM ofac)").fetchall()[0][0],
                 "overlap_by_token": q(c, "SELECT token, COUNT(DISTINCT address) n FROM e WHERE type='ban' AND address IN (SELECT address FROM ofac) GROUP BY 1")}
    json.dump(o, open(f"{G1}/stats_events.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(o, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
