# Stablecoin freeze forecasting: value-weighted evaluation (code and aggregate results)

Code and aggregate results for the paper *"Accuracy is not dollars: a time-censored evaluation of stablecoin freeze forecasting on Ethereum"* (Nguyen Quoc Long, under review).

This is the public release repository, migrated from the author's internal development repository. It contains the extraction and evaluation code, the aggregate results (JSON) reported in the paper, event counts, and SHA-256 hashes of every intermediate table.

**What is not released.** Following responsible-disclosure practice, the repository contains no lists of forecast, candidate or sampled addresses, and no per-address scores. Freeze events are public on chain and can be regenerated with the code below; the hashes in `results/SHA256SUMS.txt` let you check that your regenerated tables match ours.

## Data sources (all public, no paid service)

- Ethereum logs and transfers: AWS Public Blockchain Data, `s3://aws-public-blockchain/v1.0/eth` (anonymous access).
- Freeze and blacklist events: public Ethereum JSON-RPC (`eth_getLogs`), cross-checked against the AWS logs on every day with an event.
- OFAC SDN list (public), used only to count overlaps.

Labels come only from on-chain events. Etherscan and commercial labelling services are not used at any step.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
export PAPER13_DATA=/path/to/data  # default: ./data; Windows: $env:PAPER13_DATA="C:\data"
```

Tested with Python 3.11. Random seed: `SEED = 13` in `src/params.py`.

## Pipeline

Run from the repository root. Outputs go to `$PAPER13_DATA`.

| Step | Command | Output |
|---|---|---|
| 0. Event signatures | `python src/topic0.py` (optionally `--check RPC_URL`; `src/check_topic0.py`) | topic0 hashes |
| 1. Freeze events (RPC) | `python src/g1_rpc_events.py --cut-date 2026-11-22` | `rpc/events_raw.parquet` |
| 2. Cross-check with AWS | `python src/g1_extract.py events --start ... --end ...`; `python src/g1_crosscheck.py days`; `python src/g1_crosscheck.py compare` | `g1/crosscheck.json` |
| 3. Event tables | `python src/g1_build.py` | `g1/events.parquet`, `g1/proposals.parquet`, `g1/frozen_set.parquet` |
| 4. Transfers of frozen and sampled addresses | `python src/g1_pass.py --start 2017-11-28 --end 2026-11-22 --frozen $PAPER13_DATA/g1/frozen_set.parquet` (`src/g1_fill_day.py` for days missing in AWS) | `aws/pass/...` |
| 5. Descriptive statistics and checks | `python src/g1_stats_events.py`; `python src/g1_criteria.py`; `python src/g1_validate.py` | `g1/stats_events.json`, `g1/validate.json` |
| 6. Sample and features | `python src/g2_describe.py`; `python src/g2_build.py` | `g2/pairs.parquet`, `g2/build.json` |
| 7. Primary evaluation | `python src/g2_run.py` (`--dump` to save scores) | `g2/results.json` |
| 8. Robustness and exploratory analyses | `python src/g2_robust.py`; `python src/g2_extra.py`; `python src/g2_scope.py`; `python src/g2_ci.py` | `g2/robust.json`, `extra.json`, `scope.json`, `ci_extra.json` |
| 9. Figure 2 | `python src/fig_budget_curve.py` | `figures/Fig2_budget_curve.*` |

The extraction steps read several hundred days of remote data and take many hours; steps 6–9 take minutes once the tables exist.

## Contents

- `src/` — code.
- `results/g1/`, `results/g2/` — aggregate results as reported in the paper.
- `results/SHA256SUMS.txt` — hashes of intermediate tables that are not released.
- `figures/` — Figures 1 and 2.

## Contact

Nguyen Quoc Long, School of Data & Artificial Intelligence (SDA), Duy Tan University, Da Nang, Viet Nam.
E-mail: nguyenquoclong1@dtu.edu.vn (primary), quoclongdng@gmail.com. ORCID: 0009-0004-3407-1728.

## License

MIT (see `LICENSE`).
