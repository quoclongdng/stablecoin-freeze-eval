"""G1 — decode the RPC event table, join Tether multisig proposals to executions, build set F.
    python src/g1_build.py
Input: <DATA>/rpc/events_raw.parquet. RPC (batch) fetches block timestamps and calldata of Submission txs.
Output (<DATA>/g1/): events.parquet (token, type, address, amount, block, ts, tx), proposals.parquet (txid, action, target,
     t_submit, t_exec, tx), frozen_set.parquet (every address ever frozen on >= 1 token), each file with a .json SHA-256 sidecar.
"""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
import params as P
from topic0 import k256
from g1_extract import sha
import pyarrow as pa, pyarrow.parquet as pq

RPC = "https://rpc.mevblocker.io"
OUT = f"{P.DATA}/g1"
SEL = {k256(s)[:10]: n for s, n in [("addBlackList(address)", "ban"), ("removeBlackList(address)", "unban"),
                                    ("destroyBlackFunds(address)", "destroy")]}
SUBMIT = k256("submitTransaction(address,uint256,bytes)")[:10]
TYPE = {}
for g, names in [("USDT", ["ban", "unban", "destroy"]), ("USDC", ["ban", "unban"]), ("PYUSD", ["ban", "unban", "destroy"]),
                 ("MSIG", ["submission", "confirmation", "execution", "execution_failure", "revocation"])]:
    for s, n in zip(P.SIGS[g], names):
        TYPE[k256(s)] = (g, n)


def batch(calls, size=100):
    out = {}
    for i in range(0, len(calls), size):
        body = json.dumps([{"jsonrpc": "2.0", "id": j, "method": m, "params": p} for j, (m, p) in enumerate(calls[i:i + size])]).encode()
        for k in range(6):
            try:
                req = urllib.request.Request(RPC, body, {"Content-Type": "application/json", "User-Agent": "research-client"})
                res = json.load(urllib.request.urlopen(req, timeout=60))
                if all("result" in r and r["result"] is not None for r in res):
                    break
            except Exception:
                pass
            time.sleep(3 * (k + 1))
        else:
            raise RuntimeError(f"batch {i} failed")
        for r in res:
            out[i + r["id"]] = r["result"]
    return [out[i] for i in range(len(calls))]


def a32(h):
    return "0x" + h[-40:].lower()


def save(rows, name, extra=None):
    p = f"{OUT}/{name}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p, compression="zstd")
    json.dump({"rows": len(rows), "sha256": sha(p), **(extra or {})}, open(p + ".json", "w"), indent=1)
    print(f"{name}: {len(rows):,} rows", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = pq.read_table(f"{P.DATA}/rpc/events_raw.parquet").to_pylist()
    meta = json.load(open(f"{P.DATA}/rpc/events_raw.parquet.json"))
    blocks = sorted({r["block_number"] for r in raw})
    ts = dict(zip(blocks, [int(b["timestamp"], 16) for b in batch([("eth_getBlockByNumber", [hex(b), False]) for b in blocks])]))
    ev = []
    for r in raw:
        g, n = TYPE[r["topic0"]]
        t, d = r["topics"], r["data"][2:]
        rec = {"token": g, "type": n, "address": None, "amount": None, "msig_txid": None, "block_number": r["block_number"],
               "ts": ts[r["block_number"]], "tx": r["transaction_hash"], "log_index": r["log_index"]}
        if g == "MSIG":
            rec["msig_txid"] = int(t[-1], 16) if n != "confirmation" and n != "revocation" else int(t[2], 16)
        elif len(t) > 1:  # indexed address (USDC, PYUSD)
            rec["address"] = a32(t[1])
            if d:
                rec["amount"] = int(d[:64], 16) / 10 ** P.DECIMALS[g]
        else:  # USDT: address (and amount) in data
            rec["address"] = a32(d[:64])
            if n == "destroy":
                rec["amount"] = int(d[64:128], 16) / 10 ** P.DECIMALS[g]
        ev.append(rec)
    save(ev, "events", {"source": "rpc/events_raw.parquet", "cut_block": meta["cut_block"], "cut_date_utc": meta["cut_date_utc"]})
    # proposal: calldata of the Submission tx -> submitTransaction(dest, value, data) -> addBlackList/removeBlackList/destroyBlackFunds(addr)
    subs = [e for e in ev if e["type"] == "submission"]
    txs = batch([("eth_getTransactionByHash", [h]) for h in sorted({e["tx"] for e in subs})])
    inp = {x["hash"]: x for x in txs}
    exe = {}
    for e in ev:
        if e["type"] == "execution":
            exe.setdefault(e["msig_txid"], e)
    nconf = {}
    for e in ev:
        if e["type"] == "confirmation":
            nconf[e["msig_txid"]] = nconf.get(e["msig_txid"], 0) + 1
    props = []
    for e in subs:
        x = inp[e["tx"]]; s = x["input"]
        rec = {"msig_txid": e["msig_txid"], "t_submit": e["ts"], "block_submit": e["block_number"], "tx_submit": e["tx"],
               "proposer": x["from"].lower(), "dest": None, "action": "other", "target": None,
               "t_exec": None, "block_exec": None, "tx_exec": None, "n_confirm": nconf.get(e["msig_txid"], 0)}
        if s[:10] == SUBMIT:
            b = s[10:]
            rec["dest"] = a32(b[:64])
            off = int(b[128:192], 16) * 2; ln = int(b[off:off + 64], 16) * 2; inner = b[off + 64:off + 64 + ln]
            if rec["dest"] == P.USDT and inner[:8] and ("0x" + inner[:8]) in SEL:
                rec["action"] = SEL["0x" + inner[:8]]; rec["target"] = a32(inner[8:72])
        else:
            rec["action"] = "unknown_call"
        if e["msig_txid"] in exe:
            z = exe[e["msig_txid"]]; rec.update({"t_exec": z["ts"], "block_exec": z["block_number"], "tx_exec": z["tx"]})
        props.append(rec)
    save(props, "proposals", {"source": "events.parquet + RPC eth_getTransactionByHash"})
    fz = {}
    for e in ev:
        if e["type"] == "ban":
            k = e["address"]
            if k not in fz or e["ts"] < fz[k]["first_ban_ts"]:
                fz[k] = {"address": k, "first_ban_ts": e["ts"], "first_token": e["token"]}
    save(list(fz.values()), "frozen_set", {"rule": "address with >= 1 ban event (USDT AddedBlackList, USDC Blacklisted, PYUSD FreezeAddress) up to the cut block"})


if __name__ == "__main__":
    main()
