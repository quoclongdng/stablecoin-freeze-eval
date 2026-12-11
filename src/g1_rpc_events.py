"""G1 — event table for the whole history via the public RPC eth_getLogs (cross-checked against AWS on every day with an event).
One query per chunk: 4 contracts (USDT, USDC, PYUSD, Tether multisig) × 13 topic0. Chunks of 10,000 blocks; on error/overload the chunk is halved.
    python src/g1_rpc_events.py [--rpc URL] [--start 4634000] [--cut-date 2026-11-22]
Cut block = last block of the cut day (UTC), taken from AWS blocks and then verified by timestamp via RPC.
Output: <DATA>/rpc/events_raw.jsonl (per chunk, resumable) → <DATA>/rpc/events_raw.parquet + .json (SHA-256, cut block).
Etherscan is not used.
"""
import argparse, datetime as dt, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import params as P
from topic0 import k256, rpc
from g1_extract import TOPICS, CONTRACTS, sha

OUT = f"{P.DATA}/rpc"


def cut_block(url, day):
    import duckdb
    c = duckdb.connect(); c.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-east-2';")
    b = c.sql(f"SELECT MAX(number) FROM read_parquet('{P.AWS}/blocks/date={day}/*.parquet')").fetchall()[0][0]
    end = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp()) + 86400
    t0 = int(rpc(url, "eth_getBlockByNumber", [hex(b), False])["result"]["timestamp"], 16)
    t1 = int(rpc(url, "eth_getBlockByNumber", [hex(b + 1), False])["result"]["timestamp"], 16)
    assert t0 < end <= t1, (b, t0, t1, end)
    return int(b), t0


def getlogs(url, lo, hi):
    q = [{"address": CONTRACTS, "topics": [TOPICS], "fromBlock": hex(lo), "toBlock": hex(hi)}]
    for k in range(6):
        try:
            r = rpc(url, "eth_getLogs", q)
        except Exception as e:
            r = {"error": str(e)}
        if "result" in r:
            return r["result"]
        if hi > lo and k >= 1:  # may exceed the log-count limit: halve the range
            m = (lo + hi) // 2
            return getlogs(url, lo, m) + getlogs(url, m + 1, hi)
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"{lo}-{hi}: {r}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rpc", default="https://rpc.mevblocker.io")
    ap.add_argument("--start", type=int, default=4_634_000); ap.add_argument("--cut-date", default="2026-11-22")
    ap.add_argument("--step", type=int, default=10_000); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cb, cts = cut_block(a.rpc, a.cut_date)
    print(f"cut block {cb} ({dt.datetime.fromtimestamp(cts, dt.timezone.utc)})", flush=True)
    jl = f"{OUT}/events_raw.jsonl"
    done = set()
    if os.path.exists(jl):
        for line in open(jl, encoding="utf-8"):
            done.add(json.loads(line)["lo"])
    t = time.time(); n = 0
    with open(jl, "a", encoding="utf-8") as f:
        lo = a.start
        while lo <= cb:
            hi = min(lo + a.step - 1, cb)
            if lo not in done:
                logs = getlogs(a.rpc, lo, hi)
                f.write(json.dumps({"lo": lo, "hi": hi, "logs": logs}) + "\n"); f.flush()
                n += len(logs)
            if (lo - a.start) // a.step % 100 == 0:
                print(f"  {lo:,} / {cb:,} | new logs {n:,} | {time.time() - t:.0f}s", flush=True)
            lo = hi + 1
    # merge into parquet
    import pyarrow as pa, pyarrow.parquet as pq
    rows, seen = [], set()
    for line in open(jl, encoding="utf-8"):
        for x in json.loads(line)["logs"]:
            key = (x["transactionHash"], int(x["logIndex"], 16))
            if key in seen or x.get("removed"):
                continue
            seen.add(key)
            rows.append({"address": x["address"].lower(), "topic0": x["topics"][0], "topics": x["topics"], "data": x["data"],
                         "transaction_hash": x["transactionHash"], "log_index": int(x["logIndex"], 16),
                         "block_number": int(x["blockNumber"], 16), "transaction_index": int(x["transactionIndex"], 16)})
    p = f"{OUT}/events_raw.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p, compression="zstd")
    json.dump({"rows": len(rows), "start_block": a.start, "cut_block": cb, "cut_block_ts": cts, "cut_date_utc": a.cut_date,
               "rpc": a.rpc, "contracts": CONTRACTS, "topics": TOPICS, "sha256": sha(p), "seconds": round(time.time() - t),
               "written": dt.datetime.now().isoformat(timespec="seconds")}, open(p + ".json", "w"), indent=1)
    print(f"xong: {len(rows):,} log → {p}", flush=True)


if __name__ == "__main__":
    main()
