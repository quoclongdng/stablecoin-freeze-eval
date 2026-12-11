"""G1 — extract data from AWS Open Data (s3://aws-public-blockchain/v1.0/eth, anonymous, 0 USD) by ROW FILTERING:
read remotely only the needed columns and write to disk only matching rows. The raw data is not copied.

    python src/g1_extract.py events    --days 2020-11-04 ...      # logs of USDT/USDC/PYUSD/Tether multisig + txs calling the multisig
    python src/g1_extract.py transfers --days ... --addrs F.parquet  # USDT/USDC/PYUSD transfers with from/to in the address set
    python src/g1_extract.py holders   --days ...                 # (size estimate for option B) aggregate by day-address-token for ALL holders
    --start/--end YYYY-MM-DD replace --days; --tag subfolder name; --force overwrite.
Output: <DATA>/aws/<command>[_tag]/date=YYYY-MM-DD.parquet + .json (rows, seconds, SHA-256). Safe to rerun (days already present are skipped).
"""
import argparse, datetime as dt, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import params as P
from topic0 import k256

TOPICS = [k256(s) for g in ("USDT", "USDC", "PYUSD", "MSIG") for s in P.SIGS[g]]
CONTRACTS = [P.USDT, P.USDC, P.PYUSD, P.TETHER_MSIG]
TOK = "('" + "','".join([P.USDT, P.USDC, P.PYUSD]) + "')"


def con_():
    import duckdb
    c = duckdb.connect()
    c.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-east-2';")
    os.makedirs(f"{P.DATA}/_duckdb_tmp", exist_ok=True)
    c.execute(f"SET threads={os.environ.get('P13_THREADS', '8')}; SET memory_limit='{os.environ.get('P13_MEM', '12GB')}';"
              f" SET temp_directory='{P.DATA}/_duckdb_tmp'; SET preserve_insertion_order=false;")
    for st in ("SET enable_external_file_cache=false", "SET enable_http_metadata_cache=false", "SET http_retries=8"):
        try:
            c.execute(st)
        except Exception:
            pass
    c.execute("CREATE MACRO a20(x) AS CASE WHEN length(x) = 66 THEN '0x' || right(x, 40) ELSE lower(x) END")
    return c


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(c, sql, path, tries=5):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    for k in range(tries):
        try:
            c.execute(f"COPY ({sql}) TO '{tmp}' (FORMAT PARQUET, COMPRESSION ZSTD)"); break
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"  retry {k + 1}: {type(e).__name__}: {str(e)[:120]}", flush=True); time.sleep(30 * (k + 1))
    os.replace(tmp, path)
    return c.execute(f"SELECT COUNT(*) FROM '{path}'").fetchone()[0]


def manifest(path, rec):
    rec.update({"file": os.path.basename(path), "sha256": sha(path), "bytes": os.path.getsize(path),
                "source": P.AWS, "written": dt.datetime.now().isoformat(timespec="seconds")})
    json.dump(rec, open(path + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def days(a):
    if a.days:
        return a.days
    s, e = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    return [(s + dt.timedelta(i)).isoformat() for i in range((e - s).days + 1)]


def run(a):
    c = con_()
    if a.cmd == "transfers":
        c.execute(f"CREATE TABLE s AS SELECT DISTINCT CASE WHEN lower(address) LIKE '0x%' THEN lower(address) ELSE '0x' || lower(address) END address FROM read_parquet('{a.addrs}')")
    sub = a.cmd + (f"_{a.tag}" if a.tag else "")
    for ds in days(a):
        p = f"{P.DATA}/aws/{sub}/date={ds}.parquet"
        if os.path.exists(p) and not a.force:
            continue
        t = time.time()
        lg = f"read_parquet('{P.AWS}/logs/date={ds}/*.parquet')"
        tx = f"read_parquet('{P.AWS}/transactions/date={ds}/*.parquet')"
        tt = f"read_parquet('{P.AWS}/token_transfers/date={ds}/*.parquet')"
        try:
            one(c, a, ds, p, sub, t, lg, tx, tt)
        except Exception as e:
            print(f"{ds}: ERROR {type(e).__name__}: {str(e)[:150]}", flush=True)


def one(c, a, ds, p, sub, t, lg, tx, tt):
        if a.cmd == "events":
            tl = "('" + "','".join(TOPICS) + "')"
            cl = "('" + "','".join(CONTRACTS) + "')"
            sql = f"""SELECT lower(address) address, topics[1] topic0, topics, data, transaction_hash, transaction_index,
                             log_index, block_number, block_timestamp
                      FROM {lg} WHERE lower(address) IN {cl} AND topics[1] IN {tl}"""
            n = write(c, sql, p)
            # transactions calling the multisig wallet (submitTransaction/confirmTransaction): calldata holds the target and the addBlackList call
            p2 = f"{P.DATA}/aws/{sub}_msigtx/date={ds}.parquet"
            sql2 = f"""SELECT hash, from_address, to_address, input, block_number, block_timestamp, receipt_status
                       FROM {tx} WHERE lower(to_address) = '{P.TETHER_MSIG}'"""
            n2 = write(c, sql2, p2)
            sec = round(time.time() - t, 1)
            manifest(p, {"day": ds, "rows": n, "seconds": sec}); manifest(p2, {"day": ds, "rows": n2, "seconds": sec})
            print(f"{ds}: events {n:,} | msig tx {n2:,} | {sec}s", flush=True)
            return
        if a.cmd == "transfers":
            sql = f"""SELECT lower(token_address) token, a20(from_address) src, a20(to_address) dst, value, transaction_hash,
                             log_index, block_number, block_timestamp
                      FROM {tt} WHERE lower(token_address) IN {TOK}
                        AND (a20(from_address) IN (SELECT address FROM s) OR a20(to_address) IN (SELECT address FROM s))"""
        else:  # holders: aggregate by day-address-token for every address with transfers in the 3 tokens
            sql = f"""WITH e AS (
                        SELECT lower(token_address) token, a20(from_address) a, -value v, 1 o, a20(to_address) cp, block_timestamp ts
                          FROM {tt} WHERE lower(token_address) IN {TOK}
                        UNION ALL
                        SELECT lower(token_address), a20(to_address), value, 0, a20(from_address), block_timestamp
                          FROM {tt} WHERE lower(token_address) IN {TOK})
                      SELECT token, a address, DATE '{ds}' AS "day", SUM(v) net, SUM(CASE WHEN v>0 THEN v END) inflow,
                             COUNT(*) FILTER (WHERE o=0) n_in, COUNT(*) FILTER (WHERE o=1) n_out,
                             COUNT(DISTINCT cp) n_cp, MIN(ts) t_min, MAX(ts) t_max
                      FROM e GROUP BY token, a"""
        n = write(c, sql, p)
        sec = round(time.time() - t, 1)
        manifest(p, {"day": ds, "rows": n, "seconds": sec, **({"addrs": a.addrs} if a.addrs else {})})
        print(f"{ds}: {a.cmd} {n:,} | {sec}s | {os.path.getsize(p)/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["events", "transfers", "holders"])
    ap.add_argument("--days", nargs="*"); ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--addrs"); ap.add_argument("--tag", default=""); ap.add_argument("--force", action="store_true")
    run(ap.parse_args())
