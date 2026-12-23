# Wave 3 Data Contract — Bybit Linear Governed Lake

Owner: `lake-audit` (W1). Status: **verified 2026-12-22** against the on-disk
governed lake and side files; contract check exits 0.

Machine-readable companion: `spec/wave3/dataset_manifest.json` (rows, UTC
bounds, sha256 per file). Audit reports live in `reports/wave3/data_contract.json`
and `reports/wave3/bybit_kline_update.json` / `reports/wave3/bybit_aux_update.json`.

## 1. Canonical source

The **only** permitted OHLCV source for Wave 3 training and backtest is the
Bybit USDT-margined linear-perpetual governed lake:

```
/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals/
  <SYM>/1h/<SYM>_1h.parquet
  <SYM>/4h/<SYM>_4h.parquet
  <SYM>/defects.json
```

with `SYM ∈ {BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT}`. Provenance: Bybit V5 public
`/v5/market/kline` (`category=linear`), governance standard
`MATHEMATICAL_INVARIANTS_V2` (lake audit report:
`.../v2_parquet_lake/reports/audit_report_bybit_linear_ohlcv.json`, overall PASS).

Loader: `src/yuka/data.py::load_governed_bars`. Lake directory resolution is
explicit argument > `YUKA_LAKE_DIR` env > `DEFAULT_LAKE_DIR`.

### Forbidden inputs

- Legacy `data/` (Binance futures spot/cross-source cache, `data/MANIFEST.json`
  semantics) is **not** a Wave 3 input. It is reachable only through
  `tools/lookahead_guard.py --source legacy` (Wave 2 compatibility) and via
  `src/yuka/data.py::load_bars`; neither is used by Wave 3 pipelines.
- No other exchange (Binance, OKX, etc.) OHLCV, no spot/index data, no
  cross-exchange fill for gaps. Gaps from Bybit stay gaps.
- Allowed exception: `data/_raw/bybit_<SYM>_funding.parquet` and
  `data/_raw/bybit_<SYM>_oi_1h.parquet` are Bybit V5 side files used for
  funding/OI enrichment only (see §5). `data/_raw/binance_*` is forbidden.

## 2. File schemas

### 2.1 Governed lake parquet (1h and 4h)

Allowed columns (exact order on disk):

| column | dtype | meaning |
|---|---|---|
| `timestamp` | int64 | **bar-open** UTC epoch milliseconds (left-open) |
| `datetime` | object (str) | naive UTC `YYYY-MM-DD HH:MM:SS` of bar open (display only; never parse without UTC localization) |
| `open` | float64 | first trade price in bar |
| `high` | float64 | max price in bar |
| `low` | float64 | min price in bar |
| `close` | float64 | last trade price in bar |
| `volume` | float64 | **base** volume (contract units) — default for yuka volume features |
| `quote_volume` | float64 | quote (USDT) turnover — cross-sectional liquidity / audit features only |

`volume` and `quote_volume` are **not interchangeable** and must never be
substituted for each other. Unknown/extra columns are rejected by the loader
(required set: `timestamp, open, high, low, close, volume`; loader also carries
`quote_volume`).

### 2.2 Loader output (`load_governed_bars`)

Index: tz-aware UTC `DatetimeIndex` named `close_time` (see §3), sorted,
deduplicated, only bars whose close time `<= now(UTC)`.
Columns (exact order):

```
open, high, low, close, volume, quote_volume, oi, funding, funding_count, symbol
```

All numeric price/volume/oi/funding columns are `float64` (NaN allowed);
`funding_count` is `int64` (0 when no settlement in the bar); `symbol` is the
literal symbol string.

## 3. Timestamp and bar-close contract

- On disk `timestamp` is the **bar-open** time in int64 UTC ms. A 1h bar
  `timestamp = T` spans `[T, T + 3,600,000)`; its close time is `T + 3,600,000`.
  A 4h bar spans `[T, T + 14,400,000)`; close is `T + 14,400,000`.
- `load_governed_bars` converts the index to the **bar CLOSE boundary**:
  `close_time = to_datetime(timestamp + timeframe_ms, unit="ms", utc=True)`.
  Every yuka feature/signal/label function therefore operates on a closed-bar
  index: a row stamped `C` is observable only at UTC instant `C`.
- **No same-bar peek**: a bar's features are computed at its close `C`; any
  execution attributed to that signal must take the next bar's open
  (`C` == next bar open in the continuous grid). Signals cannot consume the
  same bar's close for both feature and fill.
- **4h visibility**: a 4h bar opening `T` closes at `C = T + 4h`; its values
  may enter a feature row stamped at `C` at the earliest (execution no earlier
  than the next 1h open, i.e. `C`). They must never be joined to 1h bars that
  close before `C`.
- The still-forming bar is never returned: `df = df[df.index <= now]`.
- Window bounds use tz-aware UTC with half-open intervals `[start, end)`;
  callers must implement the half-open rule (loader `start`/`end` are
  inclusive and therefore are not a substitute for boundary tests).
- Sealed holdout (D0 decision, for dataset freeze checks):
  `[2025-12-20T00:00:00Z, 2026-12-20T00:00:00Z)`. `train.py` must assert
  dataset max timestamp (bar close) `< holdout.start`.

## 4. Grid and 4h roll-up contract

Grid: 1h step = 3,600,000 ms; 4h step = 14,400,000 ms; both aligned to UTC
epoch (1h bars on the hour; 4h bars on 00/04/08/12/16/20 UTC). All four symbols
begin at the same bar open `2021-12-21 20:00:00 UTC`.

Expected rows for a contiguous range:
`expected_grid_rows = (max_ts - min_ts) // step_ms + 1`.
Current observed state (2026-12-22, from `reports/wave3/data_contract.json`):

| symbol | 1h rows | 1h first open UTC | 1h last open UTC | 1h last close UTC | 4h rows | 4h last open UTC |
|---|---|---|---|---|---|---|
| BTCUSDT | 43,843 | 2021-12-21 20:00 | 2026-12-22 14:00 | 2026-12-22 15:00 | 10,960 | 2026-12-22 08:00 |
| ETHUSDT | 43,843 | 2021-12-21 20:00 | 2026-12-22 14:00 | 2026-12-22 15:00 | 10,960 | 2026-12-22 08:00 |
| BNBUSDT | 43,843 | 2021-12-21 20:00 | 2026-12-22 14:00 | 2026-12-22 15:00 | 10,960 | 2026-12-22 08:00 |
| SOLUSDT | 43,843 | 2021-12-21 20:00 | 2026-12-22 14:00 | 2026-12-22 15:00 | 10,960 | 2026-12-22 08:00 |

4h last complete close is `2026-12-22 12:00:00 UTC`. All symbols: monotonic,
0 duplicates, 0 gaps, `rows == expected_grid_rows`, OHLC geometry valid
(`high ≥ max(open,close)`, `low ≤ min(open,close)`, all prices > 0,
`volume ≥ 0`).

**No gap filling / no interpolation.** Gaps are real and preserved. Note: the
current checker treats any gap as a failure (`gaps != 0` → nonzero exit), so
after an exchange outage the contract check will fail until the gap is
explicitly adjudicated and the checker/report updated; do not paper over it
by inserting synthetic bars.

**4h roll-up reconciliation** (1h → native 4h, complete 4h windows only):
- `open = first`, `high = max`, `low = min`, `close = last` must be **exact**
  (0 mismatched fields across all 10,960 overlapping bars per symbol).
- `volume` = sum of 4 constituent 1h base volumes; tolerance **≤ 0.5% relative
  difference** (exchange-side rounding). Observed 2026-12-22 maximum relative
  differences: BTC 0.105%, ETH 0.091%, BNB 0.276%, SOL 0.200%; 0 bars above
  0.5% for all symbols.
- `quote_volume` is not part of the roll-up gate.

## 5. Funding and open-interest side files

Location: `data/_raw/` (resolved by `YUKA_AUX_DIR` > `DEFAULT_AUX_DIR`).

| file | columns | coverage 2026-12-22 | rows |
|---|---|---|---|
| `bybit_<SYM>_funding.parquet` | `funding_ms` (int64, settlement UTC ms), `funding` (float64 rate) | to 2026-12-22 08:00 UTC | BTC 7,389; ETH 6,760; BNB 6,007; SOL 6,367 |
| `bybit_<SYM>_oi_1h.parquet` | `ts_ms` (int64, snapshot UTC ms), `oi` (float64, base units) | to 2026-12-22 15:00 UTC | BTC 55,917; ETH 54,044; BNB 48,028; SOL 48,028 |

Semantics (as implemented in `load_governed_bars`):

- **Funding**: event-driven by actual settlement timestamp, no hard-coded
  schedule. Each settlement is bucketed to the first close boundary at/after
  the event: `bucket_ms = ceil(funding_ms / step_ms) * step_ms` (a 02:00 event
  belongs to the bar closing 02:00 on 1h, or 04:00 on 4h). Multiple events
  inside one bucket are **summed** into `funding`, and `funding_count` records
  the number of events (SOL 4h has 240 bars with count=2). No event is dropped;
  NaN outside coverage.
- Funding intervals are not uniform: BTC/ETH/BNB are 8h; **SOL has 480 × 2h
  intervals** plus 5,886 × 8h. Downstream cost/feature logic must stay
  event-driven (iterate settlement timestamps), never assume 00/08/16.
- **Open interest**: snapshot-indexed 1h series. Loader maps `ts_ms` to
  `ts_ms + 3,600,000` (next close boundary), then uses the last known snapshot
  at or before each bar close, with tolerance less than the bar length (never
  reaching into a later bar). Non-positive OI is rejected to NaN; the update
  tool drops `oi <= 0` rows (1 ETH row dropped; current files have 0
  non-positive rows). NaN outside coverage.
- Coverage gaps are left as NaN; features must handle missing `oi`/`funding`
  via fold-level coverage thresholds (e.g. <80% coverage → excluded or marked
  `untested`), never silent zero fill.

Current funding last UTC is `2026-12-22 08:00:00` for all symbols; OI last UTC
is `2026-12-22 15:00:00` for all symbols.

## 6. Integrity, manifest, and provenance

- `tools/check_data_contract.py` recomputes per symbol: 1h/4h row counts,
  grid expectation, UTC first/last, monotonicity, duplicates, gaps, OHLC
  validity, 4h roll-up (OHLC exact, volume ≤0.5%), funding/OI row counts, last
  UTC, interval histogram, non-positive OI count. Exit 0 required before any
  training/backtest work.
- `spec/wave3/dataset_manifest.json` records per-symbol 1h/4h paths, rows,
  first/last UTC (bar-open and last complete close), sha256, and aux paths,
  rows, last timestamps, sha256. Recompute sha256 after any refresh; a refresh
  changes the dataset version/hash and must be recorded in the round record.
- Raw lake audit report: `.../reports/audit_report_bybit_linear_ohlcv.json`;
  per-symbol defect files `<SYM>/defects.json`.

## 7. Stale-data update procedure

Run from repo root (`/home/da/桌面/iflow/yukaCTA`) with the repo Python
(`/home/da/.local/bin/python`, Python 3.11.14; `python` resolves there).

1. Refresh governed 1h/4h OHLCV (incremental from last stored open; only
   complete bars with `open + step <= now` are appended; writes atomically via
   `.tmp` + `os.replace`; validates monotonicity/duplicates/OHLCV invariants):

   ```
   python tools/update_bybit_klines.py
   # options: --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT
   #          --timeframes 1h 4h
   #          --lake-dir <lake>  --out reports/wave3/bybit_kline_update.json
   ```
   Exit 0 on success; non-zero on missing file, API failure after 4 retries
   (`RuntimeError`), or invariant violation (`ValueError`).

2. Refresh funding / OI side files (incremental from last stored timestamp;
   dedupe, drop non-positive OI, record interval diagnostics):

   ```
   python tools/update_bybit_aux.py
   # options: --symbols ...  --raw-dir data/_raw
   #          --out reports/wave3/bybit_aux_update.json
   ```
   Exit 0 on success; non-zero on API failure or unreadable parquet.

3. Re-run the contract check and confirm exit 0:

   ```
   python tools/check_data_contract.py --out reports/wave3/data_contract.json
   ```

4. Refresh `spec/wave3/dataset_manifest.json` (rows/UTC bounds/sha256) from
   the new files; do not reuse stale hashes.

Never fetch Binance/other-exchange bars to fill Bybit gaps; never backfill
partially-formed 1h/4h bars.

## 8. Verification evidence (2026-12-22)

Commands were run from `/home/da/桌面/iflow/yukaCTA` with `python` =
`/home/da/.local/bin/python` (3.11.14, pandas 2.3.3, numpy 2.4.6).

### 8.1 Contract check

```
$ python tools/check_data_contract.py --out reports/wave3/data_contract.json
... (JSON report printed to stdout, also written to reports/wave3/data_contract.json)
DATA CONTRACT PASS (1h + 4h)
exit code: 0
```

`reports/wave3/data_contract.json`: `failures: []`, `checked_at_utc` updated on
run; all four symbols PASS with 43,843 rows (1h), 10,960 rows (4h), 0 gaps,
0 duplicates, `ohlc_valid: true`, roll-up `ohlc_mismatch_fields: 0`,
`volume_mismatch_over_0.5pct: 0`.

### 8.2 Look-ahead guard (governed source, default)

```
$ python tools/lookahead_guard.py --symbol BTCUSDT --cut 20000 --skip-signal
look-ahead guard — BTCUSDT  (43843 bars, 2021-12-21 21:00:00+00:00 -> 2026-12-22 15:00:00+00:00)

== cut at bar 20000 (bar close 2024-04-03 04:00:00+00:00); comparing 20000 overlapping rows
   features: 64/64 causal
   signal:   (skipped)

VERDICT: CAUSAL — all 64 feature/signal columns are bit-identical up to every cut (1 cut(s)).
exit code: 0
```

(The index bounds printed are bar-close times, consistent with §3.)

### 8.3 Report inconsistencies observed (not modified — outside owned paths)

- `reports/wave3/bybit_kline_update.json` stores `added_first_utc` /
  `added_last_utc` inverted (e.g. first = `2026-12-22 14:00`, last =
  `2026-12-21 19:00`) because Bybit returns newest-first and
  `tools/update_bybit_klines.py` indexes `new_rows[0]` / `new_rows[-1]`
  without sorting. Row counts, ms bounds, and parquet contents are correct
  (20 rows added per symbol for 1h: 2026-12-21 19:00 → 2026-12-22 14:00; 5 rows
  for 4h: 2026-12-21 16:00 → 2026-12-22 08:00).
- `docs/15_plan_wave3.md` §9.4/§10 still quotes 43,823 rows; current actual is
  43,843 (plan §0.1/§3 already say 43,843).
