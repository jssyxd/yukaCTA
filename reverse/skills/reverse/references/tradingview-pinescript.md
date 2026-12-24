# TradingView Pine Script Capture and Port

## Search and access

1. Search open-source strategies on `tradingview.com/scripts/?script_type=strategies` (or the relevant public listing).
2. Prefer scripts whose page shows an open-source access state and whose terms allow reuse/study. Capture the license shown in the source header (e.g. MPL-2.0) and the page terms.
3. Download the exact Pine source (or the public source endpoint) and save it unchanged. Do not reconstruct from a screenshot when the source is available.
4. If the source endpoint returns 401, the page says `has_access=false`, or the terms require a paid subscription: record the evidence, mark `status=unavailable`, and stop. Do not bypass authentication or paywalls.
5. Find an open substitute and record the substitution confidence and why it fits.

## Folder layout

```text
strategies/tradingview/<slug>/
  <slug>.pine       # exact source
  meta.json         # url, author, license, sha256, fetched_at, access evidence
```

`meta.json` example:

```json
{
  "slug": "bitcoin-momentum-strategy-zenandtheartoftrading",
  "title": "Bitcoin Momentum Strategy",
  "author": "ZenAndTheArtOfTrading",
  "url": "https://www.tradingview.com/script/Tce7SnL7-Bitcoin-Momentum-Strategy/",
  "license": "MPL-2.0",
  "source_sha256": "5b3d33f7...",
  "script_access": "open_no_auth",
  "fetched_at": "2026-12-22T...Z"
}
```

## Porting checklist (repaint / lookahead / HTF)

- [ ] `request.security()` values use only last completed higher-timeframe bars and a declared shift.
- [ ] No use of `close`, `high`, `low` of the still-forming bar.
- [ ] No `barstate.isconfirmed`/realtime branches that produce different historical signals.
- [ ] `security_lower_tf` or intrabar requests are not used unless explicitly modelled and tested.
- [ ] HTF resample boundaries match the source (week start, month start, timezone).
- [ ] `ta.*` warm-up NaN behaviour matches; never zero-fill warm-up.
- [ ] Stops, pending orders, pyramiding and exit order sequencing are represented in `run()` state machine, not hidden in indicators.
- [ ] Chart-only `plot`/`label`/`alert` code is not part of the trading signal.
- [ ] Default parameters equal the source inputs.

## Test requirements

1. **Prefix invariance**: for at least 20 cut points, recompute signals on `bars[:k]` and assert equality with `signals[:k]`.
2. **HTF alignment**: shift future HTF bars and assert no past signal changes.
3. **Execution timing**: assert position taken at bar `t` close is filled at bar `t+1` open (or the source's documented intrabar fill).
4. **Bounds**: position and confidence within declared limits; no NaN leakage into orders.
5. **State-machine**: replay a handcrafted tape and compare pending-order / stop / fill expectations.

## Generalization

A source is one hypothesis, not a full strategy. After porting, test it on other liquid assets, timeframes and regimes. Do not add a symbol ID feature to make a port fit.
