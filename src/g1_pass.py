"""G1 — ONE pass over token_transfers (AWS) for the whole period, writing 4 tables per day (row filtering, no raw copy):
  f_raw   : every USDT/USDC/PYUSD transfer with from or to in set F (frozen addresses, from the RPC event table).
  f_all   : per day-address, number of transfers of ANY token of F (in/out, distinct tokens, counterparties) → "new address" question.
  s_tok   : per day-address-token (3 tokens) for hash sample S and for F: net, inflow, n_in, n_out, n_cp.
  s_all   : like f_all for hash sample S.
Hash sample S (decided in advance, 24/11/2026): substr(md5('0x'+40 lowercase hex), 1, 4) < '0ccd'  → 3277/65536 ≈ 5.0%.
F and S are extracted with the same statement (s_tok includes F) so positive and negative samples share one procedure.
    python src/g1_pass.py --start 2017-11-28 --end 2026-11-22 --frozen <DATA>/g1/frozen_set.parquet [--days ...]
Output <DATA>/aws/pass/<table>/date=….parquet + .json (rows, seconds, SHA-256). Safe to rerun.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import params as P
from g1_extract import con_, write, manifest, days, TOK

SAMPLE = "substr(md5({a}), 1, 4) < '0ccd'"


def run(a):
    c = con_(); load_f(c, a)
    nf = c.execute("SELECT COUNT(*) FROM f").fetchall()[0][0]
    print(f"set F: {nf:,} addresses", flush=True)
    for ds in days(a):
        outs = {k: f"{P.DATA}/aws/pass{a.tag}/{k}/date={ds}.parquet" for k in ("f_raw", "f_all", "s_tok", "s_all")}
        if all(os.path.exists(p) for p in outs.values()) and not a.force:
            continue
        for k_try in range(4):
            try:
                one(c, a, ds, outs); break
            except Exception as ex:
                print(f"{ds}: ERROR attempt {k_try+1}: {str(ex)[:160]}", flush=True)
                time.sleep(20 * (k_try + 1)); c = con_(); load_f(c, a)


def load_f(c, a):
    c.execute(f"CREATE OR REPLACE TABLE f AS SELECT DISTINCT CASE WHEN lower(address) LIKE '0x%' THEN lower(address) ELSE '0x' || lower(address) END address FROM read_parquet('{a.frozen}')")


def one(c, a, ds, outs):
        t = time.time()
        tt = f"read_parquet('{a.src}')" if a.src else f"read_parquet('{P.AWS}/token_transfers/date={ds}/*.parquet')"
        # one remote read → in-memory temp table with only rows relevant to F or S
        c.execute(f"""CREATE OR REPLACE TEMP TABLE e AS
            WITH r AS (SELECT lower(token_address) token, a20(from_address) src, a20(to_address) dst, value,
                              transaction_hash, log_index, block_number, block_timestamp FROM {tt})
            SELECT *, src IN (SELECT address FROM f) sf, dst IN (SELECT address FROM f) df,
                   {SAMPLE.format(a='src')} ss, {SAMPLE.format(a='dst')} sd
            FROM r WHERE src IN (SELECT address FROM f) OR dst IN (SELECT address FROM f)
                      OR {SAMPLE.format(a='src')} OR {SAMPLE.format(a='dst')}""")
        side = """SELECT token, src a, dst cp, -value v, 1 o, value FROM e WHERE {c1}
                  UNION ALL SELECT token, dst, src, value, 0, value FROM e WHERE {c2}"""
        q = {
            "f_raw": f"SELECT token, src, dst, value, transaction_hash, log_index, block_number, block_timestamp FROM e "
                     f"WHERE token IN {TOK} AND (sf OR df)",
            "f_all": f"""WITH x AS ({side.format(c1='sf', c2='df')})
                         SELECT a address, DATE '{ds}' AS "day", COUNT(*) FILTER (WHERE o=0) n_in, COUNT(*) FILTER (WHERE o=1) n_out,
                                COUNT(DISTINCT token) n_tok, COUNT(DISTINCT cp) n_cp FROM x GROUP BY a""",
            "s_tok": f"""WITH x AS ({side.format(c1='(sf OR ss)', c2='(df OR sd)')})
                         SELECT token, a address, DATE '{ds}' AS "day", SUM(v) net, SUM(CASE WHEN o=0 THEN value END) inflow,
                                COUNT(*) FILTER (WHERE o=0) n_in, COUNT(*) FILTER (WHERE o=1) n_out, COUNT(DISTINCT cp) n_cp
                         FROM x WHERE token IN {TOK} GROUP BY token, a""",
            "s_all": f"""WITH x AS ({side.format(c1='ss', c2='sd')})
                         SELECT a address, DATE '{ds}' AS "day", COUNT(*) FILTER (WHERE o=0) n_in, COUNT(*) FILTER (WHERE o=1) n_out,
                                COUNT(DISTINCT token) n_tok, COUNT(DISTINCT cp) n_cp FROM x GROUP BY a""",
        }
        ns = {k: write(c, q[k], outs[k]) for k in q}
        sec = round(time.time() - t, 1)
        for k in q:
            manifest(outs[k], {"day": ds, "rows": ns[k], "seconds": sec, "frozen": a.frozen, "sample_rule": SAMPLE.format(a="address")})
        mb = sum(os.path.getsize(p) for p in outs.values()) / 1e6
        print(f"{ds}: " + " ".join(f"{k} {v:,}" for k, v in ns.items()) + f" | {sec}s | {mb:.2f} MB", flush=True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="*"); ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--frozen", required=True); ap.add_argument("--force", action="store_true"); ap.add_argument("--tag", default="")
    ap.add_argument("--src", help="file replacing AWS token_transfers (only with a single --days), e.g. tt_from_logs")
    run(ap.parse_args())
