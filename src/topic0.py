"""Compute topic0 = keccak256(signature) and (optionally) cross-check against real logs via a public RPC.

    python src/topic0.py                 # print the topic0 table -> data/topic0.json
    python src/topic0.py --check RPC_URL  # find at least one real log for each topic0 of the corresponding contract
Etherscan is not used.
"""
import argparse, json, os, sys, urllib.request
from Crypto.Hash import keccak
sys.path.insert(0, os.path.dirname(__file__))
import params as P


def k256(s):
    h = keccak.new(digest_bits=256); h.update(s.encode()); return "0x" + h.hexdigest()


def rpc(url, method, prm):
    req = urllib.request.Request(url, json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": prm}).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "research-client"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check"); a = ap.parse_args()
    tab = {g: {s: k256(s) for s in sigs} for g, sigs in P.SIGS.items()}
    out = os.path.join(os.path.dirname(__file__), "..", "..", "data", "topic0.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(tab, open(out, "w"), indent=1)
    for g, d in tab.items():
        for s, t in d.items():
            print(f"{g:6} {t}  {s}")
    if not a.check:
        return
    addr = {"USDT": P.USDT, "USDC": P.USDC, "PYUSD": P.PYUSD, "MSIG": P.TETHER_MSIG}
    head = int(rpc(a.check, "eth_blockNumber", [])["result"], 16)
    print("head", head)
    res = {}
    for g, d in tab.items():
        if g not in addr:
            continue
        for s, t in d.items():
            found = None
            hi = head
            step = 200_000
            while hi > 4_000_000 and found is None:  # scan backwards in chunks until a log is found
                lo = max(hi - step + 1, 0)
                r = rpc(a.check, "eth_getLogs", [{"address": addr[g], "topics": [t], "fromBlock": hex(lo), "toBlock": hex(hi)}])
                if "error" in r:
                    step = max(step // 4, 2000); continue
                if r["result"]:
                    x = r["result"][-1]; found = {"block": int(x["blockNumber"], 16), "tx": x["transactionHash"],
                                                  "n_in_range": len(r["result"]), "data": x["data"][:74], "topics": x["topics"]}
                hi = lo - 1
            res[s] = found
            print(f"{g:6} {s:40} -> {'OK block ' + str(found['block']) if found else 'NOT FOUND'}")
    json.dump({"rpc": a.check, "head": head, "found": res},
              open(os.path.join(os.path.dirname(out), "topic0_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
