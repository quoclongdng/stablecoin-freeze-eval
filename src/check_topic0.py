"""Cross-check self-computed topic0 against real logs via a public RPC (default rpc.mevblocker.io, at most 10,000 blocks per request).
For types present in the HF dataset (USDT ban/unban/destroy/preban, USDC ban): query exactly the block recorded in HF.
For types absent from HF: scan backwards from the chain head in 10,000-block chunks until a log is found.
    python src/check_topic0.py [--rpc URL] [--max-windows 400]
Writes data/topic0_check.json. Etherscan is not used.
"""
import argparse, json, os, sys, time, duckdb
sys.path.insert(0, os.path.dirname(__file__))
import params as P
from topic0 import k256, rpc

HF = f"{P.DATA}/hf_cryptoalert_f3f0e38"


def getlogs(url, addr, t, lo, hi):
    for k in range(5):
        r = rpc(url, "eth_getLogs", [{"address": addr, "topics": [t], "fromBlock": hex(lo), "toBlock": hex(hi)}])
        if "result" in r:
            return r["result"]
        time.sleep(2 * (k + 1))
    raise RuntimeError(r)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rpc", default="https://rpc.mevblocker.io")
    ap.add_argument("--max-windows", type=int, default=400); a = ap.parse_args()
    c = duckdb.connect()
    ev = f"read_parquet('{HF}/events.parquet')"
    known = {  # (group, signature) -> (contract address, SQL query for one sample block in HF)
        ("USDT", "AddedBlackList(address)"): (P.USDT, f"SELECT block_number FROM {ev} WHERE chain='eth' AND token='USDT' AND type='ban'"),
        ("USDT", "RemovedBlackList(address)"): (P.USDT, f"SELECT block_number FROM {ev} WHERE chain='eth' AND type='unban'"),
        ("USDT", "DestroyedBlackFunds(address,uint256)"): (P.USDT, f"SELECT block_number FROM {ev} WHERE chain='eth' AND type='destroy'"),
        ("USDC", "Blacklisted(address)"): (P.USDC, f"SELECT block_number FROM {ev} WHERE chain='eth' AND token='USDC' AND type='ban'"),
        ("MSIG", "Submission(uint256)"): (P.TETHER_MSIG, f"SELECT block_number FROM {ev} WHERE chain='eth' AND type='preban'"),
    }
    head = int(rpc(a.rpc, "eth_blockNumber", [])["result"], 16)
    out = {"rpc": a.rpc, "head": head, "checks": {}}
    addr = {"USDT": P.USDT, "USDC": P.USDC, "PYUSD": P.PYUSD, "MSIG": P.TETHER_MSIG}
    for g in ["USDT", "USDC", "PYUSD", "MSIG"]:
        for s in P.SIGS[g]:
            t = k256(s); rec = {"topic0": t}
            if (g, s) in known:
                ad, q = known[(g, s)]
                blocks = [int(x[0]) for x in c.sql(q + " ORDER BY block_number DESC LIMIT 3").fetchall()]
                hits = [len(getlogs(a.rpc, ad, t, b, b)) for b in blocks]
                rec.update({"mode": "sample block from HF", "blocks": blocks, "logs_found": hits, "ok": all(h > 0 for h in hits)})
            else:
                hi, n, found = head, 0, None
                while n < a.max_windows and found is None:
                    lo = hi - 9999
                    res = getlogs(a.rpc, addr[g], t, lo, hi)
                    if res:
                        x = res[-1]; found = {"block": int(x["blockNumber"], 16), "tx": x["transactionHash"], "topics": x["topics"]}
                    hi, n = lo - 1, n + 1
                rec.update({"mode": f"backward scan {n} chunks", "found": found, "ok": found is not None})
            out["checks"][f"{g}:{s}"] = rec
            print(f"{g:5} {s:38} {rec['mode']:22} {'OK' if rec['ok'] else 'NOT FOUND'}", flush=True)
    p = os.path.join(os.path.dirname(__file__), "..", "..", "data", "topic0_check.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
