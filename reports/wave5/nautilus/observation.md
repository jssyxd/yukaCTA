# Wave 5 Nautilus Execution & Reconciliation Observation

Scope: pre-holdout Wave 5 governed Bybit bars only (`data/wave5/governed`,
`data/wave5/aux`). No timestamp at/after `2025-12-20T00:00:00Z`.

## Commands run

```
/home/da/.local/bin/python tools/run_wave5_nautilus_parity.py
/home/da/.local/bin/python src/yuka/test_wave5_nautilus.py
/home/da/.local/bin/python src/yuka/test_nautilus.py
```
All tests passed:
```
PASS test_wave5_timing_visibility_and_holdout_boundary
PASS test_slice_boundary_mark_to_market
PASS test_wave5_nautilus_parity_slices
all 3 Wave 5 Nautilus tests passed
```
Existing Wave 3 suite still passes (7/7).

## Timing, visibility, holdout, slice boundary

- 1h and 4h wrangled frames (BTCUSDT and XRPUSDT): `ts_event_ms` is the
  bar-open grid timestamp, `ts_init_ms - ts_event_ms == step` exactly
  (3,600,000 / 14,400,000 ms), and the frame index equals `ts_init_ms`.
- `visible_frame` at close[k] exposes exactly rows 0..k; `wrangle_frame(now =
  last_close - 1 ms)` drops the last bar, so no future bar is visible.
- Holdout: max bar open `< 1766188800000`; the final 1h bar opens
  `2025-12-19T23:00Z` and closes at the holdout boundary `2025-12-20T00:00Z`.
- Slice-boundary MTM: last bar is retained in both engines (`bars_seen ==
  n_bars`, returns length `== n_bars`, last `ts_init` matches the slice's last
  close). Synthetic test with a held position and a last-bar price jump shows
  both `run_share_ledger` and Nautilus mark equity to the last close, and a
  target change on the last bar does not fill. **No ledger.py bug was found;
  ledger.py was not modified.**

## Parity results (`reports/wave5/nautilus/parity.json`)

Window: `2025-09-01T00:00:00Z` to `2025-10-01T00:00:00Z`, rule momentum
lookback=24, sizing=full, max leverage=1, costs 5.5 bps fee + 2.0 bps slippage
one-way, event-driven Bybit funding.

| symbol | tf | bars | fills | net return | Sharpe | funding cost (USDT) | trades | reconciliation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BTCUSDT | 4h | 180 | 13 | +0.036665 | 1.992 | 105.83 | 13 | PASS (unit + full) |
| BTCUSDT | 1h | 720 | 81 | -0.195527 | -9.606 | 142.83 | 81 | PASS (unit + full) |
| XRPUSDT | 4h | 180 | 21 | -0.121795 | -3.692 | 151.54 | 21 | PASS (unit + full) |
| XRPUSDT | 1h | 720 | 73 | -0.119256 | -3.183 | 121.57 | 73 | PASS (unit + full) |

For every slice: Nautilus vs independent share ledger net-return absolute diff
0.0, Sharpe absolute diff 0.0, turnover relative diff 0.0, trades diff 0,
funding cost abs diff 0.0; unit-tape commission and funding checks passed.
Full fill details and net-return series are in `parity.json` and
`returns/<SYM>_<tf>_returns.csv`.

**Reference disclosure (review P1):** the Wave 5 gate compares Nautilus to the
new independent share ledger (`src/yuka/nautilus/ledger.py`); the pre-existing
legacy fraction engine remains visible in `parity.json` under `legacy_diffs` /
`legacy_violations`. Two 4h slices have legacy `sharpe_abs` slightly above the
0.05 tolerance (BTCUSDT 0.0616, XRPUSDT 0.0557) because the legacy engine
rebalances a continuous fraction while Nautilus holds a base-asset quantity.
Those legacy residuals are intentionally not promoted as a Wave 5 pass, and
must be read alongside the share-ledger parity result. Wave 5 parity is a
2-symbol × 2-timeframe, one-month execution check only.

## Microstructure sample (optional, pre-holdout)

Sampled `2025-09-01 00:00–01:00 UTC` from cryptohftdata
(`bybit/2025-09-01/00/<SYM>_{trades,orderbook}.parquet`), summary in
`reports/wave5/nautilus/microstructure_sample.json`. Key parameters:

| symbol | trades | median spread | median top-10 bid/ask USDT | median depth ≤5 bps bid/ask USDT | orderbook updates | zero-qty/cancel fraction |
|---|---:|---:|---:|---:|---:|---:|
| BTCUSDT | 98,698 | 0.0093 bps | 460k / 854k | 21.27M / 18.45M | 5,972,138 | 22.6% |
| XRPUSDT | 82,657 | 0.362 bps | 794k / 860k | 1.31M / 1.42M | 5,442,902 | 1.1% |

Caveat: Bybit orderbook files are incremental level updates without an
initial snapshot; replaying one hour from an empty book makes spread/top-of-book
reliable but depth-within-bps an approximate lower bound. The observed spreads
are far below the conservative 2.0 bps slippage + 5.5 bps fee baseline, so the
existing cost model remains intentionally conservative rather than optimistic.
