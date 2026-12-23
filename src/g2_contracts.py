"""Identify contracts with eth_getCode (latest block) through a public RPC endpoint, for the top of the queue on the dense set.
    python src/g2_contracts.py [--top 150] [--rpc URL] → <DATA>/g2/contracts.parquet
Addresses checked: every positive, and the TOP highest-ranked negatives per day under each rule.
is_contract = has code and the code is not an EIP-7702 delegation designator (0xef0100...)."""
import json, os, sys, time, urllib.request, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import params as P
H = f"{P.DATA}/g2"; OUT = f"{H}/contracts.parquet"
ap = argparse.ArgumentParser(); ap.add_argument("--top", type=int, default=150); ap.add_argument("--rpc", default="https://rpc.mevblocker.io"); a = ap.parse_args()
BA = pd.read_parquet(f"{H}/rules_dense_scores.parquet"); c = BA.usd_raw.values.clip(max=1e6)
od = lambda p: np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))
S = {"floor2": BA.bal_usdt.values, "gbdt51_p": BA.p51.values, "gbdt51_ev": BA.p51.values * c, "gbdt_iso_ev": BA.p_iso.values * c,
     "gbdt_sw_ev": BA.p_sw.values * c, "logreg_p": BA.p_lr.values, "logreg_ev": BA.p_lr.values * c, "logreg_odds_ev": od(BA.p_lr.values) * c,
     "gbdt_sw_odds_ev": od(BA.p_sw.values) * c, "gbdt51_odds_ev": od(BA.p51.values) * c, "gbdt_iso_odds_ev": od(BA.p_iso.values) * c}
need = set(BA.address[BA.y == 1])
neg = BA[BA.y == 0]
for k, s in S.items():
    d = neg[["D", "address"]].copy(); d["s"] = s[neg.index.values]
    need |= set(d.sort_values(["D", "s"], ascending=[True, False]).groupby("D").head(a.top).address)
done = pd.read_parquet(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["address", "code_len", "is_contract", "delegated"])
todo = sorted(need - set(done.address)); print("to check:", len(need), "remaining:", len(todo), flush=True)
rows = []
def call(batch):
    body = json.dumps([{"jsonrpc": "2.0", "id": i, "method": "eth_getCode", "params": [ad, "latest"]} for i, ad in enumerate(batch)]).encode()
    for att in range(6):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(a.rpc, body, {"Content-Type": "application/json", "User-Agent": "research-client/1.0"}), timeout=60))
            r = {x["id"]: x["result"] for x in r}; assert len(r) == len(batch); return [r[i] for i in range(len(batch))]
        except Exception as e:
            time.sleep(2 + 3 * att); err = e
    raise err
for i in range(0, len(todo), 50):
    b = todo[i:i + 50]
    for ad, code in zip(b, call(b)):
        dele = code.startswith("0xef0100"); rows.append(dict(address=ad, code_len=(len(code) - 2) // 2, is_contract=(code != "0x" and not dele), delegated=dele))
    if i % 1000 == 0: print(i, flush=True)
    time.sleep(0.15)
done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_parquet(OUT)
print("checked:", len(done), "contracts:", int(done.is_contract.sum()), "EIP-7702 delegations:", int(done.delegated.sum()))
