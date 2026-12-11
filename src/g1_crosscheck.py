"""G1 — cross-check the RPC event table against AWS logs (every day with an event).
    python src/g1_crosscheck.py days      # list days (UTC) with events to <DATA>/g1/event_days.txt
    python src/g1_crosscheck.py compare   # compare each log (tx, log_index, topic0) between RPC and <DATA>/aws/events/
Writes <DATA>/g1/crosscheck.json: log counts per source, matches, mismatches (keyed tx:log_index), number of AWS days scanned.
"""
import datetime as dt, glob, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import params as P
import duckdb

G1 = f"{P.DATA}/g1"


def main(cmd):
    c = duckdb.connect()
    if cmd == "days":
        d = c.sql(f"SELECT DISTINCT strftime(to_timestamp(ts) AT TIME ZONE 'UTC', '%Y-%m-%d') d FROM '{G1}/events.parquet' ORDER BY d").fetchall()
        open(f"{G1}/event_days.txt", "w").write("\n".join(x[0] for x in d) + "\n")
        print(len(d), "days with events"); return
    days = [l.strip() for l in open(f"{G1}/event_days.txt") if l.strip()]
    have = {os.path.basename(p)[5:15] for p in glob.glob(f"{P.DATA}/aws/events/date=*.parquet")}
    done = [d for d in days if d in have]
    if not done:
        print("no AWS days yet"); return
    fl = ",".join(f"'{P.DATA}/aws/events/date={d}.parquet'" for d in done)
    c.execute(f"""CREATE TABLE a AS SELECT lower(transaction_hash) tx, log_index, topic0 FROM read_parquet([{fl}])""")
    c.execute(f"""CREATE TABLE r AS SELECT lower(tx) tx, log_index, e.raw_topic0 topic0 FROM
                  (SELECT ev.*, rw.topic0 raw_topic0 FROM '{G1}/events.parquet' ev
                   JOIN '{P.DATA}/rpc/events_raw.parquet' rw ON ev.tx = rw.transaction_hash AND ev.log_index = rw.log_index) e
                  WHERE strftime(to_timestamp(ts) AT TIME ZONE 'UTC', '%Y-%m-%d') IN ({",".join(f"'{d}'" for d in done)})""")
    n_a = c.sql("SELECT COUNT(*) FROM a").fetchall()[0][0]; n_r = c.sql("SELECT COUNT(*) FROM r").fetchall()[0][0]
    only_r = c.sql("SELECT tx || ':' || log_index FROM r EXCEPT SELECT tx || ':' || log_index FROM a").fetchall()
    only_a = c.sql("SELECT tx || ':' || log_index FROM a EXCEPT SELECT tx || ':' || log_index FROM r").fetchall()
    out = {"days_total": len(days), "days_checked": len(done), "logs_rpc": n_r, "logs_aws": n_a,
           "only_rpc": [x[0] for x in only_r][:200], "only_aws": [x[0] for x in only_a][:200],
           "n_only_rpc": len(only_r), "n_only_aws": len(only_a), "written": dt.datetime.now().isoformat(timespec="seconds")}
    json.dump(out, open(f"{G1}/crosscheck.json", "w"), indent=1)
    print({k: v for k, v in out.items() if not k.startswith("only")})


if __name__ == "__main__":
    main(sys.argv[1])
