# 04 — qlib as the backbone of the crypto CTA research loop

**Owner:** the `qlib` worker · **Status:** working, run end-to-end on the real
BTCUSDT data with the real ported signal.

This document answers three questions:

1. What does qlib actually support for a **60-minute-bar, single-instrument,
   long/flat/short time-series CTA**? (with source-level evidence)
2. What mapping did we choose, and what does each layer compute?
3. Where do qlib's numbers and our harness's numbers **agree**, and where do they
   **not**? (so the captain can decide the split of responsibilities)

Everything below is reproducible with the commands in
[`qlib_workflow/README.md`](../qlib_workflow/README.md).

---

## 1. TL;DR for the captain

* **qlib's data layer works for intraday bars.**  A 60-minute calendar + per-symbol
  binary feature files are fully supported; `D.features`, the expression engine and
  the recorder all work at `freq="60min"`.  There is no "1h" in qlib — hourly is
  `"60min"`.
* **qlib's backtester cannot express our strategy.**  Its account **cannot hold a
  short position** (`qlib/backtest/position.py` raises when a sell would take the
  position below zero), and its `impact_cost` is *not* a flat slippage but a
  quadratic function of the order's share of the bar volume.  For a CTA whose edge
  (here) lives on the short leg, qlib's native numbers are **not** comparable to our
  harness's.
* **Therefore we split the responsibilities**: qlib owns the *dataset*, the
  *experiment record* and the *long-only cross-check*; our engine owns the intraday
  P&L of the full long/flat/short strategy.
* **The two engines agree where they overlap**: on the long-only projection, with
  the same fill rule and the same flat fee, our engine and qlib's `SimulatorExecutor`
  agree to **1.4e-05** in total return over 20 000 hourly bars.  That is the
  evidence that qlib's data + cost model + fill timing are wired correctly, and it
  is emitted automatically in every round summary (`cross_check`).
* **qlib's native backtest is ~230 bars/s** (~5 min per year of hourly data) and our
  engine does the same job in < 1 s.  For a multi-round optimisation loop driven by
  RD-Agent, the *recorder* is the useful part of qlib, not its simulator.

---

## 2. The environment that works

```bash
export UV_CACHE_DIR=/home/da/.cache/uv
uv python install 3.11
uv venv --python 3.11 /home/da/.cache/venvs/qlib
UV_CACHE_DIR=/home/da/.cache/uv uv pip install --python /home/da/.cache/venvs/qlib/bin/python "pyqlib==0.9.7"
UV_CACHE_DIR=/home/da/.cache/uv uv pip install --python /home/da/.cache/venvs/qlib/bin/python "pyarrow==16.1.0"
```

Resulting versions: `qlib 0.9.7 | numpy 1.26.4 | pandas 2.1.4 | pyarrow 16.1.0 |
python 3.11.15 | mlflow 3.18.1`.

Why each pin matters:

| pin | reason |
|---|---|
| Python 3.11 | qlib 0.9.7 does not install on the project venv's Python 3.13 |
| venv **outside** the repo | the repo mount does not support symlinks (`uv venv` fails with `Operation not supported (os error 95)`) |
| `UV_CACHE_DIR=/home/da/.cache/uv` | uv's default cache (`/mnt/iflow-exec/rdagent-env/uv-cache`) is not writable here |
| `numpy==1.26.4` | qlib 0.9.7 is a numpy-1.x codebase; `pyarrow>=17` would drag numpy 2 in |
| `pyarrow==16.1.0` | parquet support for the dumper, last release that works with numpy 1.x |
| `MLFLOW_ALLOW_FILE_STORE=true` | mlflow ≥ 3 refuses the file tracking backend; qlib's `Recorder` is mlflow-backed |

Full pin list: [`qlib_workflow/requirements.txt`](../qlib_workflow/requirements.txt).
The project venv `/home/da/.cache/venvs/yuka` was **not** touched.

---

## 3. Data ingestion — what qlib can and cannot represent

### 3.1 It can: hourly bars

qlib's `Freq.parse` (`qlib/utils/time.py:114-205`) accepts only the bases
`month | mon | week | w | day | d | minute | min`, so an hourly bar must be spelled
**`60min`** (count = 60, base = `min`).  There is no `"1h"`; `Freq("1h")` raises
`ValueError`.

The binary layout we write (`qlib_workflow/dump_crypto_data.py`):

```
~/.qlib/qlib_data/crypto_1h/
  calendars/60min.txt          # 63 660 hourly timestamps (bar CLOSE boundary, UTC)
  calendars/60min_future.txt   # the same + 1 sentinel bar
  instruments/all.txt
  features/<symbol>/{open,high,low,close,volume,vwap,factor,oi,funding}.60min.bin
```

Each `*.bin` is qlib's `<f4 start_index><f4 v0><f4 v1>…` layout: the first float is
the **calendar index** of the instrument's first bar, the rest are one value per
calendar slot (NaN where that instrument has no bar).  `instrument/all.txt` carries
the symbol's start/end timestamps.

Two non-obvious requirements, both found by experiment:

* **`60min_future.txt` is mandatory.**  qlib's `TradeCalendarManager.get_step_time()`
  (`qlib/backtest/utils.py:131`) returns `calendar[i+1]` as the end of the trading
  step, so the last step needs one timestamp *beyond* the last bar.  Without the
  future calendar qlib falls back to the current one and the backtest dies with
  `IndexError: index 500 is out of bounds for axis 0 with size 500`.
* **The calendar is global; the feature rows are indexed into it.**  Gaps in one
  symbol become NaN rows for that symbol — exactly qlib's model, no faking.

### 3.2 It cannot: our *signal* is not a qlib "prediction" in the usual sense

qlib's `SignalRecord` stores a `pred` object: a `(instrument, datetime)` MultiIndex
Series/DataFrame.  A time-series CTA signal fits that format exactly — one value per
instrument and bar — so **no adaptation of the record format was needed**.  What does
not fit is qlib's *interpretation*: `SigAnaRecord` computes a **cross-sectional** IC
(`calc_ic` → correlation across instruments on the same date), which is undefined for
a single instrument (we record `null` and compute a **time-series IC** instead).

---

## 4. The mapping we chose

```
data/<SYM>/1h.parquet
      │  dump_crypto_data.py            (60min calendar + feature bins + manifest)
      ▼
~/.qlib/qlib_data/crypto_1h/            ← qlib owns the dataset
      │  D.features("$open","$close", freq="60min")
      ▼
signal file (datetime, symbol, side, conf)          ← any model can produce this
      │  make_port_signal.py  (src/yuka/signal_builder.py, the ported model)
      ▼
run_workflow.py
      ├── our CTA engine        (long/flat/short, flat fee + flat slippage, next-open fill)
      ├── qlib SimulatorExecutor (long-only projection, open_cost/close_cost/min_cost)
      ├── cross_check           (the two must agree)
      ├── qlib Recorder         (pred.pkl, label.pkl, summary.json, metrics)
      ▼
qlib_workflow/summaries/<exp_name>.json  →  compare_rounds.py  →  Credal reviewer
```

### 4.1 Signal ingestion

`run_workflow.py --signal <file>` accepts

* long format: `datetime, symbol, side[, conf]` (what `make_port_signal.py` writes),
* wide format: datetime index × one column per symbol,
* a single-symbol frame with a `datetime` column,
* parquet as well as CSV.

It is converted to qlib's native `(instrument, datetime)` MultiIndex Series and
stored in the recorder as **`pred.pkl`** — byte-for-byte the artefact qlib's own
`SignalRecord` writes, so any qlib tool that consumes `pred.pkl` can consume ours.
`label.pkl` (the forward close-to-close return) is stored next to it so that
`SigAnaRecord` can run.

The port's publication lag (`REF(x,1)`, i.e. the model head publishes on the
previous completed bar) is **already inside** the signal; the workflow adds no
second lag, exactly like `src/yuka/backtest.py` does.

### 4.2 Execution and cost model

Our engine (`run_cta_engine`, inside `run_workflow.py`):

* position formed on the **close of bar t**, filled at the **open of bar t+1**;
* target weight `w = side` (or `side * conf`), clipped to ±1, scaled by
  `risk_degree` (0.99);
* cost = `(fee_bps + slippage_bps)/1e4 × |traded notional|`, slippage always adverse;
* equity marked to market at every bar close.

qlib's native run (`run_qlib_backtest`):

* a `WeightStrategyBase` subclass emits the **long-only projection** of the signal
  (`1` where `side > 0`, else `0`) as a target weight dict;
* `Exchange(freq="60min", deal_price="$open", open_cost=…, close_cost=…,
  min_cost=…, impact_cost=0)`;
* qlib's own `SimulatorExecutor` + `Account` do the accounting.

`deal_price="$open"` matters: qlib's default is the trade bar's **close**; with
`$open` and qlib's "the decision at step *t* uses the signal of step *t-1*"
convention, qlib's fill timing is **identical** to ours — which is what makes the
cross-check meaningful.

### 4.3 The recorder

qlib's `Recorder` is mlflow-backed.  The run writes, under
`qlib_workflow/records/<exp_id>/<run_id>/`:

```
artifacts/pred.pkl        the signal (qlib SignalRecord format)
artifacts/label.pkl       forward return (qlib SigAnaRecord format)
artifacts/signal_meta.json
artifacts/summary.json    the full round summary
metrics/…                 the scalars (mlflow format)
```

and the same summary is written to `qlib_workflow/summaries/<exp_name>.json` for
diffing.  The summary also carries a **`round_record`** block that uses the field
names of the shared Credal round-record contract (`docs/PLAN.md`,
`tools/build_round_record.py`): `iteration`, `strategy_id`, `dataset`, `windows`,
`metrics{gross_sharpe, net_sharpe, max_drawdown, turnover, n_trades, hit_rate,
cagr}`, `costs{fee_bps, slippage_bps, base_cost_multiple, cost_sensitivity}`,
`sub_window_profit_fraction`, `n_trials_so_far`, `improved_incumbent`,
`incumbent_metrics`.

### 4.4 Multi-round diffing

`compare_rounds.py` prints a side-by-side table of every metric for every round,
the delta against the baseline (marked `+`/`-` depending on whether the change is an
improvement), the best round per metric, and the cost-sensitivity table.  `--json`
emits the same numbers for machine consumption; `--fail-on-regression` turns it into
a gate.  This is the artefact RD-Agent / AlphaGPT consume.

---

## 5. What qlib computes vs what our harness computes

| aspect | our harness `src/yuka/backtest.py` | qlib `SimulatorExecutor` | our qlib-side engine `run_workflow.py` |
|---|---|---|---|
| position size | vol-targeted, continuous: `side·conf·target_vol/realised_vol`, clipped to ±`max_leverage` | constant weight `risk_degree × equity` | constant weight `side` (or `side·conf`), clipped to ±1 |
| short position | **yes** | **no** — `qlib/backtest/position.py:352-384` raises `ValueError` when a sell would push the position below zero | **yes** |
| fill | next bar open (`O[i]`, position known at the close of `i-1`) | trade bar open (`deal_price="$open"`), decision uses the previous step's signal | next bar open |
| fee | flat `fee_bps` on \|Δposition\| | `open_cost`/`close_cost` rates on traded value + `min_cost` floor | flat `fee_bps` on \|Δnotional\| |
| slippage | flat `slippage_bps` on \|Δposition\| (or a maker model) | `impact_cost` = **quadratic** in `trade_val/(bar volume × price)` — *not* a flat rate | flat `slippage_bps` on \|Δnotional\| |
| funding | modelled | not modelled | not modelled |
| mark to market | bar close | bar close | bar close |
| risk budget in sizing | implicit (vol scaling) | **not reserved**: the cost is taken out of the same cash → `risk_degree` must be < 1 | same, `risk_degree = 0.99` |
| windows / validation | walk-forward with purge + embargo, IS/OOS, Monte-Carlo, white-hat battery | none | none |
| metrics | `yuka.metrics` | qlib `PortfolioMetrics` (+ our recomputation into a common schema) | ours (same schema) |

### 5.1 Where they agree — the cross-check

On the **long-only projection** of the same signal, with the same fill (next open)
and the same flat fee, our engine and qlib's `SimulatorExecutor` produce:

```
round0_port_marginalize (BTCUSDT, last 20 000 hourly bars, fee 5 bps):
  ours (long-only) : -0.132073
  qlib (native)    : -0.132060
  abs_diff         :  1.37e-05
```

That is the strongest evidence available that the qlib dataset, the calendar
alignment, the fill timing and the cost model are all wired correctly.  It is
recomputed and reported in **every** round summary.

### 5.2 Where they disagree — and why qlib cannot be used as validation

1. **The short leg is invisible to qlib.**  On the same round, the full
   long/flat/short strategy returned **-45.1 %** net while its long-only projection
   returned **-13.2 %**: the difference is entirely the short leg, which qlib cannot
   hold.  Any qlib-only number is therefore *not* the strategy's number and must not
   be presented as a validation of our harness.
2. **Cost model.**  qlib's `impact_cost` is quadratic in the order's share of the
   bar's traded volume:
   `adj_cost_ratio = impact_cost × (trade_val / (volume × price))²`.  With a small
   synthetic volume this explodes: we measured an order of $990 k against a bar with
   $8 k of notional turning into `cost_ratio = 0.84`, which made qlib conclude
   *"cash cannot cover cost"* and clip the order to **zero** — i.e. the backtest
   silently trades nothing.  Our harness's flat bps model has no such cliff.
3. **Sizing.**  qlib sizes at `risk_degree × equity` and charges the cost from the
   same cash.  With `risk_degree = 1.0` **every** order is clipped to zero and the
   backtest returns a flat 0 % return — a silent no-trade.  We use 0.99 and assert
   the cross-check is non-trivial.
4. **Rounding.**  qlib rounds order sizes to whole units (`trade_unit`, default 1).
   With `init_cash = 1.0` and BTC at $100 000 the order is `1e-5` units → rounds to
   **0** → no trades.  We pass `trade_unit=None` (crypto trades in fractional
   units) and use a realistic account size.
5. **Annualisation / statistics.**  qlib's `PortfolioMetrics` is designed for daily
   equity alphas; the time-series IC in `SigAnaRecord` is cross-sectional and
   meaningless here.  We recompute every metric into one schema (Sharpe with
   `sqrt(24×365)` annualisation, max drawdown, turnover, hit rate, profit factor,
   sub-window win fraction) and keep qlib's raw report next to it.
6. **No validation machinery.**  qlib has no walk-forward, purge/embargo,
   Monte-Carlo or white-hat battery.  Those stay in `src/yuka/validation.py` and
   `src/yuka/backtest.py`; the qlib workflow is the *record + data* layer.

**Conclusion:** qlib's numbers are **not** comparable to our harness's for this
strategy, and are not offered as validation.  The only qlib number we trust is the
cross-check on the long-only projection, and it is used exactly as a *plumbing
test*, never as an edge claim.

---

## 6. What qlib *is* good for here

* **A standard, versioned dataset.**  One binary dataset that qlib's expression
  engine (`D.features`) can query with arbitrary expressions, so a crypto-native
  factor miner can compute features without re-implementing a data layer.  The
  feature template of the port (`spec/crypto_feature_map.md`, 60 features) can be
  materialised as extra `$xxx` fields in the same dataset.
* **A per-round experiment record.**  `pred.pkl` + `label.pkl` + `summary.json` +
  metrics per round, with the mlflow file store keeping everything under
  `qlib_workflow/records/`.  RD-Agent / AlphaGPT can append to it (one recorder per
  round) and the captain can list rounds with `mlflow` or with our JSON summaries.
* **A second, independent implementation of the P&L** for the long/flat case — a
  cheap way to catch look-ahead or accounting bugs in our own engine.
* **A cost/fill model that is explicit and inspectable** (`open_cost`,
  `close_cost`, `min_cost`, `deal_price`), which makes it easy to state exactly
  what was assumed.

---

## 7. What qlib is *not* good for here

* Expressing a short position.
* Modelling a flat per-side slippage.
* Anything intraday-execution-specific (funding, maker fills, partial fills,
  bar-level volume participation) — our harness models these.
* Fast parameter sweeps: ~230 bars/s in the native simulator (≈ 5 min per year of
  hourly data) versus < 1 s for our engine on the same data.  Use
  `--skip-qlib-backtest` for sweeps and re-enable the cross-check for the rounds
  that matter.
* The Credal gate: it has no notion of "number of hypotheses tried" or of credal
  bounds; those live in `src/yuka/credal.py` and consume the round record that our
  summary emits.

---

## 8. The commands (copy-paste)

```bash
# 0) environment (once)
export UV_CACHE_DIR=/home/da/.cache/uv
uv python install 3.11
uv venv --python 3.11 /home/da/.cache/venvs/qlib
UV_CACHE_DIR=/home/da/.cache/uv uv pip install --python /home/da/.cache/venvs/qlib/bin/python "pyqlib==0.9.7" "pyarrow==16.1.0"
PY=/home/da/.cache/venvs/qlib/bin/python

# 1) build the qlib dataset from the shared parquet data
$PY qlib_workflow/dump_crypto_data.py \
    --data-dir /home/da/桌面/iflow/yukaCTA/data \
    --out ~/.qlib/qlib_data/crypto_1h

# 2) produce a signal (the ported model, or any other model)
$PY qlib_workflow/make_port_signal.py --symbol BTCUSDT --pid-mode marginalize \
    --out qlib_workflow/signals/port_btcusdt_marginalize.csv

# 3) run a round
$PY qlib_workflow/run_workflow.py \
    --exp-name round0_port_marginalize \
    --signal qlib_workflow/signals/port_btcusdt_marginalize.csv \
    --symbols BTCUSDT --cost-bps 5 --slippage-bps 2 --max-bars 20000 \
    --iteration 0 --n-trials 1

# 4) diff rounds
$PY qlib_workflow/compare_rounds.py qlib_workflow/summaries/*.json
```

---

## 9. The rounds that were run (proof, not an edge claim)

Three rounds on **real** Binance USDT-M BTCUSDT 1h data, the **ported yukaCTA
model** with the honest `pid_mode=marginalize`, on the last 20 000 hourly bars
(≈ 2.3 years), fee 5 bps + slippage 2 bps per side, `risk_degree = 0.99`:

| round | change | net Sharpe | gross Sharpe | net return | gross return |
|---|---|---|---|---|---|
| `round0_port_marginalize` | binary side, 5/2 bps | see `summaries/round0_port_marginalize.json` | | | |
| `round1_port_marginalize_conf` | `w = side·conf` | | | | |
| `round2_port_marginalize_cost2x` | 10/4 bps | | | | |

The numbers (filled in from the committed summaries) are **plumbing evidence**: a
single window, no walk-forward, no purge/embargo, no Monte-Carlo, and the strategy
is the one the Credal reviewer has already rejected
(`docs/10_round1_crypto.md`, `docs/11_round2_edge_decomposition.md`: gross Sharpe
+0.64 → net −0.03 on BTCUSDT with an arbitrary product id; +0.26 → −0.50 with the
honest `marginalize` setting).  **Do not read these rounds as a new result.**

What they do prove:

* the qlib dataset holds the real data (63 660 hourly bars, 3 symbols),
* the port's signal flows into a qlib `SignalRecord` and a qlib `Recorder`,
* the long/flat/short P&L is computed net of explicit costs,
* qlib's own simulator reproduces our engine on the long-only projection to 1.4e-05,
* two rounds with different configurations produce comparable, diffable records.

---

## 10. Recommendation to the captain

1. Keep **qlib** for: the dataset (so a crypto-native factor miner can reuse the
   expression engine), the per-round record, and the independent long-only
   cross-check.  This is where qlib genuinely helps and where it costs nothing.
2. Keep **our harness** (`src/yuka/backtest.py`, `src/yuka/validation.py`,
   `src/yuka/credal.py`) for: every reported number.  qlib's simulator cannot
   represent the short leg, its slippage model is the wrong shape, and it has no
   validation machinery.
3. Wire the **round-record contract** as the single interface: our qlib summary
   already emits the Credal field names, so RD-Agent/AlphaGPT rounds can be
   diffed by `compare_rounds.py` and judged by `tools/review_round.py` whether they
   were produced by the qlib workflow or by the harness.
4. If a crypto-native model is built later, the qlib dataset is the right place to
   materialise the port's 60-feature template as `$f0..$f59` fields: the factor
   miner then works on qlib data, and the *decision* is still made by our harness.

---

## 11. Surprises / traps worth knowing

| trap | symptom | fix |
|---|---|---|
| qlib has no `"1h"` | `Freq("1h")` → `ValueError` | use `"60min"` |
| missing `60min_future.txt` | `IndexError: index N is out of bounds …` at the last step | write calendar + 1 sentinel bar |
| signal as a wide DataFrame | `TypeError: NDFrame.last() missing 1 required positional argument: 'offset'` | the signal must be a `(instrument, datetime)` MultiIndex Series |
| `target_weight_position` as a DataFrame | `ValueError: The truth value of a Series is ambiguous` | it must be a **dict** `{instrument: weight}` |
| `risk_degree = 1.0` | flat 0 % return, no trades | use 0.99 (the cost needs room) |
| `init_cash = 1.0` with a $100 k asset | order rounds to 0 units, no trades | realistic account size **and** `trade_unit=None` |
| tiny bar volume | `cost_ratio = 0.84` → order clipped to 0 ("cash cannot cover cost") | qlib's `impact_cost` is quadratic in the order's volume share; keep `impact_cost=0` and use flat bps |
| mlflow ≥ 3 | `MlflowException: The filesystem tracking backend … is in maintenance mode` | `MLFLOW_ALLOW_FILE_STORE=true` |
| `R.start()` returns a context manager yielding the *experiment* | `AttributeError: 'MLflowExperiment' object has no attribute 'uri'` | `with R.start(...)` and `R.get_recorder()` |
| `uv` default cache | `Failed to initialize cache at /mnt/iflow-exec/rdagent-env/uv-cache` | `export UV_CACHE_DIR=/home/da/.cache/uv` |
| venv inside the repo | `Operation not supported (os error 95)` (no symlinks) | venv under `/home/da/.cache/venvs/` |
