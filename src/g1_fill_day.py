"""G1 — build a token_transfers-style table from AWS `logs` Transfer(address,address,uint256) events for the AWS day missing
the token_transfers partition (only 2020-11-01 is missing in the whole period). The construction is checked on a reference day that has both tables.
    python src/g1_fill_day.py --day 2020-11-01 --check 2020-11-02
Writes <DATA>/aws/tt_from_logs/date=….parquet (+ .json); check results in <DATA>/aws/tt_from_logs/check_….json.
Then: python src/g1_pass.py --days 2020-11-01 --frozen … --src <file above>
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import params as P
from g1_extract import con_, write, manifest, TOK
from topic0 import k256

T0 = k256("Transfer(address,address,uint256)")
# uint256 in data (64 hex) → DOUBLE, assembled from 4 chunks of 16 hex
VAL = " + ".join(f"CAST(('0x' || substr(data, {3 + 16 * k}, 16)) AS UBIGINT)::DOUBLE * pow(2, {64 * (3 - k)})" for k in range(4))


def sql(ds):
    return f"""SELECT lower(address) token_address, topics[2] from_address, topics[3] to_address, {VAL} AS value,
                      transaction_hash, log_index, block_number, block_hash, block_timestamp
               FROM read_parquet('{P.AWS}/logs/date={ds}/*.parquet')
               WHERE len(topics) = 3 AND topics[1] = '{T0}' AND length(data) = 66"""


def main(a):
    c = con_()
    out = f"{P.DATA}/aws/tt_from_logs/date={a.day}.parquet"
    n = write(c, sql(a.day), out)
    manifest(out, {"day": a.day, "rows": n, "method": "logs Transfer topic0, 3 topics, data 32 byte", "topic0": T0})
    print(a.day, n, flush=True)
    if a.check:
        ref = f"read_parquet('{P.AWS}/token_transfers/date={a.check}/*.parquet')"
        c.execute(f"CREATE TABLE x AS {sql(a.check)}")
        r = {}
        for nm, src in (("from_logs", "x"), ("token_transfers", ref)):
            r[nm] = c.sql(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE lower(token_address) IN {TOK}), SUM(value) FILTER (WHERE lower(token_address) IN {TOK}) FROM {src}").fetchall()[0]
        r["only_ref_3tok"] = c.sql(f"SELECT COUNT(*) FROM (SELECT transaction_hash, log_index FROM {ref} WHERE lower(token_address) IN {TOK} EXCEPT SELECT transaction_hash, log_index FROM x)").fetchall()[0][0]
        r["only_logs_3tok"] = c.sql(f"SELECT COUNT(*) FROM (SELECT transaction_hash, log_index FROM x WHERE lower(token_address) IN {TOK} EXCEPT SELECT transaction_hash, log_index FROM {ref})").fetchall()[0][0]
        r["value_mismatch_3tok"] = c.sql(f"SELECT COUNT(*) FROM x JOIN {ref} t USING (transaction_hash, log_index) WHERE lower(x.token_address) IN {TOK} AND x.value <> t.value").fetchall()[0][0]
        json.dump({"check_day": a.check, **{k: list(v) if isinstance(v, tuple) else v for k, v in r.items()}},
                  open(f"{P.DATA}/aws/tt_from_logs/check_{a.check}.json", "w"), indent=1, default=str)
        print(r, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--day", required=True); ap.add_argument("--check")
    main(ap.parse_args())
