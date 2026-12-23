# 03 — Crypto market data for the yukaCTA 60-minute-bar model

> Owner: data worker · Deliverables: `tools/fetch_crypto.py`, `src/yuka/data.py`,
> `src/yuka/test_data.py`, `data/` (+ `data/MANIFEST.json`), this report.
>
> Regenerate everything with:
>
> ```bash
> python tools/fetch_crypto.py --stage all      # OHLCV + funding + OI + cross-check series
> python tools/fetch_crypto.py --verify         # integrity checks + divergence report
> ```

## 1. What the feature layer needs, and what we shipped

The TongDaXin formula (`yukaCTA.txt`) works on **closed 60-minute bars** and uses
open interest in the features `local_oi4`, `local_oi16`, `local_volume_oi`,
`prev_oi5` and `partial_oi5`.  The crypto dataset therefore has to provide, per
instrument and per hour:

| column | meaning | source |
|---|---|---|
| `open/high/low/close/volume` | OHLCV of the closed bar | Binance USDT-M futures (primary) |
| `oi` | open interest, base units, snapshot of the **last 5-minute sample inside the hour** | cryptohftdata (long history) + Binance `openInterestHist` (last ~30 days) |
| `funding` | funding rate of the 8h settlement that closed the bar | Binance `fapi/v1/fundingRate` |
| `symbol` | instrument key | — |

**Bar convention** (used by every worker, encoded in `data/MANIFEST.json`):

* the index is the **bar close time** in tz-aware UTC (`open_time + 1h`);
* only **closed** bars are written — the still-forming bar is never in the file;
* **missing bars are not filled** — the index is exactly what the source delivered,
  so a gap in Binance is visible as a gap in the index;
* `oi` is the last 5-minute open-interest sample of the hour, i.e. the snapshot that
  an intraday feature would see at the bar close;
* `funding` is only populated on the three settlement hours per day (00:00, 08:00,
  16:00 UTC) and is `NaN` elsewhere.

## 2. Sources

| source | endpoint | used for | history available |
|---|---|---|---|
| Binance USDT-M futures | `fapi.binance.com/fapi/v1/klines` | **primary** 1h OHLCV | per symbol, from the perpetual's listing date |
| Binance USDT-M futures | `fapi.binance.com/fapi/v1/fundingRate` | funding rate | 2019-09 → now (API restricts each request to a ≤30-day window) |
| Binance USDT-M futures | `fapi.binance.com/futures/data/openInterestHist` | open interest (5m) | **last ~30 days only** (exchange retention) |
| cryptohftdata.com | `api.cryptohftdata.com/v1/download?file=binance_futures/<date>/<hour>/<SYM>_open_interest.parquet` | open interest (5m), long history | **from 2025-06-28** (probed; see §7) |
| Binance spot | `api.binance.com/api/v3/klines` | cross-check series #1 | from listing date |
| Bybit linear | `api.bybit.com/v5/market/kline` | cross-check series #2 (**independent venue**) | from listing date |
| Bybit linear | `api.bybit.com/v5/market/open-interest` | long OI history of a *different* venue (kept separate, never merged into `oi`) | from 2020-08 (BTCUSDT) |
| Bybit linear | `api.bybit.com/v5/market/funding/history` | funding cross-check | from 2020-03 |

### Alpaca could not be used

The brief listed Alpaca (`paper-api.alpaca.markets` / `data.alpaca.markets`) as the
second source.  **Both Alpaca hosts are unreachable from this host** — every request
times out after 15 s with no TCP handshake:

```
$ curl -s -o /dev/null --max-time 15 -w "%{http_code}\n" https://data.alpaca.markets/v2/stocks/bars?symbols=AAPL&limit=1
000
$ curl -s -o /dev/null --max-time 15 -w "%{http_code}\n" https://paper-api.alpaca.markets/v2/account -H "APCA-API-KEY-ID: ..."
000
```

Instead of stalling on Alpaca, the second independent source is **Bybit linear
perpetuals** — a different venue, different matching engine, different liquidity
pool.  It is a *stronger* cross-check than Binance-spot-vs-Binance-futures because it
does not share the exchange's price feed.  Binance spot is kept as a third series.
(OKX, Coinbase and Kraken were also probed and answer; they were not needed.)

### cryptohftdata: no paid tier needed for what we used

The `open_interest` family of `binance_futures` returned files for all seven
instruments with the free key from the resources file.  Probing hour by hour shows
the archive starts **2025-06-28 06:00 UTC** (2025-06-28 00:00–05:00 are 404, 06:00
onwards are present), so OI history is ~17.5 months, not the full 4+ years of the
OHLCV.  No paid tier was required for that window.

## 3. Storage layout and the loader contract

```
data/
  MANIFEST.json                 provenance, sha256, coverage, gap counts
  BTCUSDT/1h.parquet            the dataset other workers consume
  ETHUSDT/1h.parquet
  ...
  crosscheck/                   independent comparison series
    binance_spot_<SYM>_1h.parquet
    bybit_<SYM>_1h.parquet
    bybit_<SYM>_oi_1h.parquet
    bybit_<SYM>_funding.parquet
  _raw/                         resumable download cache (never re-downloaded)
```

`data/` is git-ignored (it is the shared read-only dataset of the project);
`data/MANIFEST.json` is force-added to git.

```python
# src/yuka/data.py
load_bars(symbol, timeframe="1h", start=None, end=None, data_dir=None) -> pd.DataFrame
available_symbols(data_dir=None) -> list[str]
load_panel(symbols, timeframe="1h", start=None, end=None, data_dir=None) -> dict[str, pd.DataFrame]
```

* `data_dir` defaults to `$YUKA_DATA_DIR`, else `/home/da/桌面/iflow/yukaCTA/data`.
* the returned frame has a tz-aware UTC `DatetimeIndex` (bar close time), sorted
  ascending, no duplicates, and exactly the columns
  `open, high, low, close, volume, oi, funding, symbol`
  (`float64` for the numeric columns, `NaN` where the source has no coverage);
* `start`/`end` are **inclusive** bounds on the bar close time and accept both
  tz-aware and naive (assumed UTC) inputs;
* `load_panel` skips symbols that have no cached file instead of raising, so a
  partially populated dataset still loads;
* `load_manifest(data_dir)` returns the provenance JSON.

Self-check: `python src/yuka/test_data.py` (plain asserts, no pytest needed).

## 4. Coverage and gaps

<!--TABLES-->

## 5. Integrity checks

`python tools/fetch_crypto.py --verify` re-reads every cached parquet and checks:

1. index is monotonically increasing and free of duplicates;
2. index is tz-aware UTC;
3. `low <= min(open, close) <= max(open, close) <= high` for every bar;
4. `volume >= 0` for every bar;
5. no bar is dated in the future relative to the check time;
6. gap report: number of missing 1h bars and the longest gap in hours;
7. per-symbol first/last timestamp and row count;
8. cross-source divergence (§6).

The check prints a coverage table and returns a non-zero exit code if any
integrity rule fails.

## 6. Cross-source divergence (the white-box check)

Two independent comparisons are computed against the primary Binance-futures close:

* **Binance spot** — same exchange, different book (perp vs spot);
* **Bybit linear** — different exchange entirely.

For every aligned hour we report the absolute and relative close-price difference
and the Pearson correlation of the two volume series.

<!--DIVERGENCE-->

Interpretation and the two artefacts that show up in the maxima:

* **Zero-volume futures hours.**  On a handful of hours the Binance *futures* bar
  has `volume == 0` (no trades at all in that hour) while the counterpart venue
  keeps a stale close.  Those bars produce a large *apparent* divergence that is a
  data artefact, not a price disagreement.  The `live_*` columns recompute the
  maxima over bars with non-zero futures volume, which is the meaningful number.
* **Listing / delisting boundaries.**  The comparison is restricted to hours that
  all three series actually contain, so the first hours of a listing and the tail
  of the archive are compared only where they overlap.

## 7. Open interest — coverage and caveats

* `oi` is **Binance futures open interest** in base units.
* Long history comes from cryptohftdata (hourly zstd-parquet files, 5-minute
  snapshots, from 2025-06-28 06:00 UTC).  The last ~30 days are additionally covered
  by Binance's own `openInterestHist` (5-minute snapshots), so the two sources
  overlap and the Binance series wins in the overlap (it is the exchange's own
  number).  Where cryptohftdata has no file the Binance series still fills the bar.
* **The feature worker can run with partial OI**: `oi` is `NaN` before the OI
  archive starts.  Features that need OI must therefore mask the warm-up window
  (or the model must be evaluated on the OI-covered sub-sample).  The exact
  per-symbol windows are in `MANIFEST.json` (`oi_start`, `oi_end`, `oi_rows`) and
  in the coverage table above.
* A **longer but different-venue** OI series (Bybit linear, 1h, from 2020-08 for
  BTCUSDT) is stored under `data/crosscheck/bybit_<SYM>_oi_1h.parquet`.  It is
  deliberately **not** merged into the `oi` column: it is a different venue's
  book, and mixing the two would silently change the semantics of
  `local_oi4/16` and `prev_oi5`.  Use it as a proxy series if a longer OI history
  is required, and say so in the model documentation.
* Binance's OI archive only retains ~30 days, so a full re-run after more than a
  month without the cryptohftdata cache would leave a hole between the two
  sources.  The `_raw/` cache prevents this as long as it is kept.

## 8. Funding rate

* Binance `fapi/v1/fundingRate` covers the full history of every perpetual
  (2019-09 → now).  Each request is restricted to a ≤30-day window by the API, so
  the downloader walks backwards in 29-day windows.
* The rate is stamped on the bar that *closes* at the settlement time, i.e. the
  00:00/08:00/16:00 UTC bars; the other 21 hours of the day are `NaN`.
* Bybit's funding history is stored as a cross-check series
  (`data/crosscheck/bybit_<SYM>_funding.parquet`).

## 9. Other caveats for the feature / backtest workers

* **Venue.**  The primary series is Binance USDT-M perpetual.  Prices, funding and
  OI are venue-specific; a strategy validated on this data is a Binance-futures
  strategy.
* **Basis.**  The perp/spot basis is visible in the divergence table; it is not
  removed from the price series.
* **No fill model.**  The dataset carries no bid/ask, no taker fee, no funding
  payment schedule beyond the rate, and no trade-level data.  Slippage and fee
  assumptions belong to the backtest worker.
* **Continuous vs. discontinuous series.**  Missing hours are *not* interpolated.
  Any feature with a look-back window must handle gaps explicitly (the `gaps`
  block in `MANIFEST.json` gives the per-symbol counts).
* **The `oi` column is a snapshot, not an average.**  It is the last 5-minute
  sample of the hour, which is what an intraday bar-close feature would see.
* **Symbol list.**  `SOLUSDT`, `XRPUSDT`, `DOGEUSDT` and `ADAUSDT` have shorter
  Binance futures histories than `BTCUSDT`/`ETHUSDT`; the coverage table gives
  the exact first bar per symbol, which bounds the usable backtest window.

## 10. Refreshing

```bash
# everything (idempotent: cached raw files are never re-downloaded)
python tools/fetch_crypto.py --stage all

# only the long open-interest backfill
python tools/fetch_crypto.py --stage chd --workers 64

# force a re-download of the raw cache
python tools/fetch_crypto.py --stage all --refresh

# integrity checks only
python tools/fetch_crypto.py --verify
```

The downloader backs off exponentially on 5xx, honours `Retry-After` on Binance's
429/418 responses, and never re-requests a cached file.  `--workers` only affects
the cryptohftdata downloads (one hourly file per request).
