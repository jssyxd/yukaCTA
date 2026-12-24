# Data Contract Reference

## Canonical loading

```python
from yuka.data import load_governed_bars
bars = load_governed_bars("BTCUSDT", "4h")
```

The returned frame is indexed by UTC **bar close**, sorted, unique and contains only completed bars. Required columns: `open, high, low, close, volume`; optional point-in-time columns: `oi, funding, funding_count, symbol`.

## Checks

Before any feature or backtest:

| Check | Failure mode |
|---|---|
| index tz-aware UTC, monotonic, unique | positional shifts silently misalign rows |
| `ts_init_ms - ts_event_ms == timeframe_ms` | bars are attached to wrong close |
| no row with close time in the future | live/forming bar leakage |
| no duplicate or missing timestamp fill | fake continuity |
| holdout excluded physically | selection leakage |
| auxiliary data point-in-time | future funding/OI leakage |

## Timeframe annualisation

`periods_per_year = 365 * 24 * 60 / bar_minutes`

- 1h → 8,760
- 4h → 2,190
- 1d → 365

`yuka.metrics.periods_per_year_for_timeframe()` is the authority. Passing 8,760 to a 4h backtest overstates Sharpe by `sqrt(6) ≈ 2.449`.

## Multi-settlement funding

Funding is an event series, not a fixed 00:00/08:00/16:00 schedule. Bucket all settlement events whose timestamp falls inside the bar; a 4h bar can contain 2 or 4 settlements (SOL 2h). Funding is exchange data and is not scaled by the cost ladder.

## Dataset manifest

Every training artifact contains:

```json
{
  "schema": "yuka.wave4.dataset-manifest/1",
  "parquet_file": "train_val.parquet",
  "sha256": "...",
  "rows": 35016,
  "symbols": ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"],
  "timeframe": "4h",
  "feature_columns": ["f0", "...", "f57"],
  "holdout_start_utc": "2025-12-20T00:00:00Z",
  "holdout_end_utc": "2026-12-20T00:00:00Z",
  "rule_hash": "..."
}
```

The Kaggle kernel validates hash, rows, max timestamp, holdout exclusion and feature whitelist before fitting.
