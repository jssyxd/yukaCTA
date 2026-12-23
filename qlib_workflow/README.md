# qlib workflow for the yukaCTA crypto CTA loop

This directory is the **qlib backbone** of the multi-round backtest / optimisation loop:
a crypto dataset in qlib's binary format, a signal-ingesting + backtesting + recording
workflow, and a round-diffing tool.

The split of responsibilities (see `docs/04_qlib.md` for the long version):

| Layer | Owner | Why |
|---|---|---|
| dataset (binary, hourly calendar) | qlib | qlib's expression engine, `D.features`, feature reuse across rounds |
| experiment record / round provenance | qlib `Recorder` (mlflow) | one comparable artefact per round, diffable, resumable |
| intraday P&L for a long/flat/short CTA | our engine (`run_workflow.py`) | qlib's account **cannot hold a short position** |
| cross-check on the long-only projection | qlib `SimulatorExecutor` | proves the two engines agree (see `cross_check` in the summary) |

---

## 1. Install (exact recipe that works)

The repo mount does **not** support symlinks and qlib needs `numpy<2`, so the qlib
environment lives outside the repo, on Python 3.11:

```bash
# 1) a dedicated Python (qlib does not install on 3.13)
export UV_CACHE_DIR=/home/da/.cache/uv
uv python install 3.11

# 2) the venv (outside the repo!)
uv venv --python 3.11 /home/da/.cache/venvs/qlib

# 3) qlib itself
UV_CACHE_DIR=/home/da/.cache/uv uv pip install --python /home/da/.cache/venvs/qlib/bin/python \
    "pyqlib==0.9.7"

# 4) parquet support for the dumper.
#    pyarrow >= 17 requires numpy >= 2 (which breaks qlib), so pin an older one:
UV_CACHE_DIR=/home/da/.cache/uv uv pip install --python /home/da/.cache/venvs/qlib/bin/python \
    "pyarrow==16.1.0"

# 5) check
/home/da/.cache/venvs/qlib/bin/python -c "import qlib, pyarrow, numpy; \
    print('qlib', qlib.__version__, '| pyarrow', pyarrow.__version__, '| numpy', numpy.__version__)"
```

Expected output: `qlib 0.9.7 | pyarrow 16.1.0 | numpy 1.26.4`.

Pinned versions of the whole environment: [`requirements.txt`](requirements.txt)
(`uv pip freeze` of the working venv).  Install from it with:

```bash
UV_CACHE_DIR=/home/da/.cache/uv uv pip install --python /home/da/.cache/venvs/qlib/bin/python \
    -r qlib_workflow/requirements.txt
```

Notes / gotchas:

* `uv`'s default cache points at `/mnt/iflow-exec/rdagent-env/uv-cache`, which is **not
  writable** here — always export `UV_CACHE_DIR=/home/da/.cache/uv`.
* Do **not** touch `/home/da/.cache/venvs/yuka` (the project venv): it stays on
  Python 3.13 and qlib does not install there.
* qlib's `Freq.parse` has **no `h` base**, so an hourly bar is `"60min"` (count=60,
  base=`min`).  There is no `"1h"` in qlib.
* `mlflow >= 3` refuses the local-file tracking backend.  `run_workflow.py` sets
  `MLFLOW_ALLOW_FILE_STORE=true` before importing qlib; without it the recorder
  raises `MlflowException`.

---

## 2. Build the qlib dataset

The dumper reads the shared parquet data (`data/<SYMBOL>/1h.parquet`, written by the
data worker) and writes qlib's binary format:

```bash
/home/da/.cache/venvs/qlib/bin/python qlib_workflow/dump_crypto_data.py \
    --data-dir /home/da/桌面/iflow/yukaCTA/data \
    --out ~/.qlib/qlib_data/crypto_1h
```

Output layout (8.8 MB for 3 symbols x 63 660 hourly bars):

```
~/.qlib/qlib_data/crypto_1h/
  calendars/60min.txt          # hourly calendar (bar CLOSE timestamps, UTC)
  calendars/60min_future.txt   # same + 1 sentinel bar  (qlib needs calendar[i+1])
  instruments/all.txt          # "<SYMBOL>\t<start>\t<end>"
  features/<symbol>/{open,high,low,close,volume,vwap,factor,oi,funding}.60min.bin
  manifest.json                # provenance: rows, range, source file per symbol
```

Every `*.bin` is qlib's `<f4 start_index><f4 v0><f4 v1>...` layout; the first float is
the **calendar index** of the instrument's first bar, the rest are one value per
calendar slot (NaN where the instrument has no bar).

`60min_future.txt` is **not optional**: qlib's `TradeCalendarManager.get_step_time()`
reads `calendar[i+1]` to close the last trading step, so without the extra bar the
backtest dies with `IndexError: index N is out of bounds`.

No data yet?  Build a deterministic synthetic dataset instead (same code path):

```bash
/home/da/.cache/venvs/qlib/bin/python qlib_workflow/dump_crypto_data.py \
    --make-fixture --out /tmp/qlib_fixture --fixture-bars 3000
```

---

## 3. Produce a signal

Any model can feed the workflow.  Two producers ship here:

```bash
# (a) the ported yukaCTA model (reads src/yuka/signal_builder.py, writes side/conf)
PY=/home/da/.cache/venvs/qlib/bin/python
$PY qlib_workflow/make_port_signal.py --symbol BTCUSDT --pid-mode marginalize \
    --out qlib_workflow/signals/port_btcusdt_marginalize.csv

# (b) a trivial baseline (flat / buy-and-hold), for plumbing checks
$PY qlib_workflow/make_port_signal.py --symbol BTCUSDT --mode buyhold \
    --out qlib_workflow/signals/buyhold_btcusdt.csv
```

Signal file format (the loader also accepts a wide frame, and parquet):

```
datetime,symbol,side,conf
2019-09-12 01:00:00,BTCUSDT,-1.0,1.59
```

`side` in {-1, 0, +1}; `conf` optional.  The port already applies its `REF(x,1)`
publication lag, so a row at bar `t` is the model's side from bar `t-1` — exactly the
"published on the previous completed bar" convention our harness uses.

---

## 4. Run a round

```bash
/home/da/.cache/venvs/qlib/bin/python qlib_workflow/run_workflow.py \
    --exp-name round0_port_marginalize \
    --signal qlib_workflow/signals/port_btcusdt_marginalize.csv \
    --symbols BTCUSDT \
    --cost-bps 5 --slippage-bps 2 \
    --max-bars 20000 \
    --iteration 0 --n-trials 1
```

What it does:

1. `qlib.init()` on the binary dataset.
2. loads the signal into qlib's native `(instrument, datetime)` MultiIndex format;
3. opens a qlib `Recorder` (mlflow-backed, under `qlib_workflow/records/<exp_id>/<run_id>/`)
   and stores `pred.pkl` (the signal), `label.pkl` (forward return),
   `signal_meta.json`, `summary.json` and the scalar metrics;
4. backtests the signal with **our** intraday engine (long/flat/short, flat fee +
   flat slippage, fill at the next bar's open) **and** with qlib's own
   `SimulatorExecutor` on the long-only projection, and cross-checks the two;
5. writes `qlib_workflow/summaries/<exp_name>.json`.

Useful flags:

| flag | meaning |
|---|---|
| `--exp-name` | experiment / round name (also the summary file name) |
| `--signal` | signal CSV / parquet |
| `--symbols` | comma separated symbol filter |
| `--cost-bps` / `--slippage-bps` | fee and slippage in bps of traded notional, per side |
| `--out` | directory for the summary JSON |
| `--records` | directory for the qlib recorder runs |
| `--qlib-data` | the qlib dataset directory |
| `--position-mode {binary,conf}` | `w = side` or `w = side * conf` |
| `--risk-degree` | fraction of equity deployed (default 0.99) |
| `--max-bars N` | only backtest the last N bars (qlib's native backtest is the slow part) |
| `--skip-qlib-backtest` | skip qlib's native backtest (fast path for big sweeps) |
| `--iteration`, `--n-trials` | bookkeeping for the Credal round record |

---

## 5. Compare rounds

```bash
/home/da/.cache/venvs/qlib/bin/python qlib_workflow/compare_rounds.py \
    qlib_workflow/summaries/round0_port_marginalize.json \
    qlib_workflow/summaries/round1_port_marginalize_conf.json \
    qlib_workflow/summaries/round2_port_marginalize_cost2x.json
```

Prints each metric for every round, the delta against the baseline round (marked
`+`/`-` depending on whether the change is an improvement), the best round per
metric, and the cost-sensitivity table.  `--json` prints the same thing as JSON for
machine consumption; `--fail-on-regression` exits 1 when a round's `net_sharpe` is
below the baseline's.

---

## 6. What is committed / what is not

* Committed: the scripts, `config.yaml`, `requirements.txt`, and the round summary
  JSONs (small, diffable) under `qlib_workflow/summaries/`.
* Not committed: `qlib_workflow/records/` (mlflow runs — many small files) and
  `qlib_workflow/signals/*.csv` (the repo `.gitignore` excludes `*.csv`).
  Regenerate them with the commands above.

## 7. Honest limitations (short version)

* qlib's account **cannot hold a short position** (`qlib/backtest/position.py` raises
  when a sell would push the position below zero).  qlib can therefore only verify
  the long/flat part of the CTA; the short leg needs our engine.
* qlib's `impact_cost` is **not** a flat slippage: it is quadratic in the order's
  share of the bar volume, so it explodes (and can make an order unfundable, i.e.
  clipped to zero) when the order is large relative to the bar's traded volume.
* qlib's `SigAnaRecord` IC is **cross-sectional**; for a single-instrument time-series
  strategy it is undefined.  The summary reports a time-series IC instead and keeps
  qlib's number for reference.
* qlib sizes the position at `risk_degree * equity` **without reserving room for the
  transaction cost**: with `risk_degree = 1.0` every order is clipped to zero
  ("cash cannot cover cost") and nothing is ever traded.
* qlib's native backtest runs at ~230 bars/s, i.e. ~5 min per year of hourly data —
  fine for a handful of rounds, too slow for a large sweep.  Our engine does the same
  job in well under a second.

Full analysis: [`docs/04_qlib.md`](../../docs/04_qlib.md).
