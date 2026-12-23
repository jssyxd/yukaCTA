# Round 2 — what the gross edge actually is

Date: 2026-12-13. Follows `docs/10_round1_crypto.md`. All numbers reproduce from
`data/BTCUSDT/1h.parquet` (63 652 bars) with
`yuka.signal_builder.build_signal(bars, 'spec/yuka_model.json', cfg)` and
`yuka.backtest.run_backtest`.

Round 1 reported gross Sharpe +0.64 / net −0.03 for BTCUSDT and concluded the edge "does not
survive costs". That was correct but incomplete. This round decomposes *where the gross edge
comes from*, and the answer changes the recommendation.

## 1. The product-id choice was doing the work

Round 1 used the default `pid_mode="fixed", pid_value=0` — F56 held at a constant. For crypto
that constant is **arbitrary**: it selects one Chinese commodity's branch (0 = silver AG).
Sweeping it over 14 plausible values:

| pid | 0 | 2 | 5 | 7 | 9 | 12 | 13 | 14 | 17 | 18 | 20 | 21 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gross Sharpe | +0.640 | +0.380 | +0.265 | +0.441 | +0.547 | +0.257 | +0.165 | +0.721 | +0.559 | +0.533 | +0.546 | +0.357 | **+0.891** | +0.648 |

Mean ≈ +0.49, sd ≈ 0.19 across a parameter that carries **no crypto information whatsoever**.
Round 1's +0.640 was not a property of the model; it was a lucky draw from a noise parameter.
A result that moves this much when you change a meaningless input is not an edge.

The honest configuration is `pid_mode="marginalize"` (F56 → NaN, every F56-conditioned subtree
replaced by the mean of its leaves). Under it, BTCUSDT gross falls to **+0.258** and net to
**−0.497**.

## 2. The residual gross edge is mostly market beta, not skill

Decomposing the signal's hourly P&L against the market:

| quantity | round-1 config (fixed pid=0) | marginalize |
|---|---|---|
| backtest gross Sharpe | +0.640 | +0.258 |
| market beta of the signal | **−0.18** | −0.06 |
| annualised alpha (market-neutral) | +0.250 | +0.119 |
| **alpha Sharpe** (de-meaned signal) | **+0.418** | **+0.196** |
| market buy-and-hold Sharpe over the same window | +0.659 | +0.659 |

BTCUSDT drifted **+40 %/yr** over the sample. The signal was net *short* 55 % of the time
(round-1 config), so part of its gross return was a short bias into a rising market — that is
beta, and it is not repeatable.

The de-meaned (market-neutral) alpha Sharpe is the number that matters: **+0.42** for round-1's
configuration, **+0.20** for the honest marginalised one. Against the turnover-matched null
(flipping the sign of random *runs*), alpha Sharpe p = **0.180** (round-1) and **0.312**
(marginalize). Neither is significant.

**Verdict: the round-1 headline was inflated by a meaningless parameter choice plus market
drift. The residual directional skill is not statistically distinguishable from zero.**

## 3. The information coefficient says the same thing

Correlation between the published score and forward returns, real BTCUSDT 1h:

| horizon | t+0 | t+1 | t+2 | t+3 |
|---|---|---|---|---|
| corr | +0.0083 | +0.0070 | +0.0068 | +0.0074 |

Flat, tiny, and identical at every horizon. A model with skill shows a peak at one horizon and
decay at the rest. This is the signature of no predictive content.

## 4. Horizon and cross-symbol checks

Resampling to other bar sizes (marginalize):

| timeframe | n | gross Sharpe | net Sharpe |
|---|---|---|---|
| 1h | 63 652 | +0.258 | −0.497 |
| 4h | 15 914 | +0.595 | **+0.314** |
| 1d | 2 653 | +0.209 | +0.080 |

4h looks better, but its turnover-matched null gives p = **0.073** — better than 1h's, still not
significant, and it is one of several horizons tried, so it is itself subject to selection.

Across symbols (gross / net Sharpe):

| symbol | marginalize | fixed pid=0 |
|---|---|---|
| BTCUSDT | +0.258 / −0.497 | +0.640 / −0.028 |
| ETHUSDT | +0.615 / −0.040 | +0.749 / +0.237 |
| SOLUSDT | +0.724 / +0.268 | +0.716 / +0.282 |

The sign is consistent (positive gross everywhere) but the *magnitude* is unstable and the
marginalize ranking flips between symbols. A real edge does not reorder like that.

## 5. What was checked and found sound

Two independent verifications that the port itself is not the problem:

- **Causality of the feature layer.** Features computed on a truncated series (cut at bar
  20 000 / 40 000 / 55 000) are bit-identical to the same features computed on the full series
  for every bar up to the cut, across all 60 features. No feature at bar *t* depends on any bar
  after *t*. This is a direct, strong anti-look-ahead proof — stronger than the white-hat shift
  tests.
- **Open interest is not the handicap it appeared to be.** The OI column is NaN for 98.9 % of
  the history, but only 4.1 % of internal nodes test an OI feature. Inside the 721-bar window
  where OI exists, the signal with and without OI agrees on **96.5 %** of bars. So the missing OI
  history is a second-order effect, not the main problem. (The forensics report identified F56,
  not OI, as the load-bearing feature: 85.4 % of direction-head leaves and 92.1 % of
  magnitude-head leaves sit behind an F56 gate.)

## 6. Revised conclusion

The port is **correct**; the model does not transfer.

The forensic work (`docs/00_forensics.md`, `spec/model_family_hypotheses.md`) explains why the
answer had to be this way:

- The export is a **distillation student** — a GBDT fitted to imitate an unexported Chinese
  futures teacher's open/close decisions. Its own header says so.
- 85–93 % of its leaf mass sits behind an **F56 product gate**. The model's primary learned
  function was *which Chinese commodity to trade* — inventory, warehouse receipts, delivery
  squeezes. Crypto has no such variable.
- F57 (days to delivery) is a **calendar** feature with no crypto analogue, and F58/F59 encode
  delivery-month seasonality with a 1–3 month phase error.
- The Chinese "trading day" runs 21:00 → 15:00 with night sessions; crypto has no session
  boundary at all, so the daily series (DC0…DC120) — which feed the most-used features
  (F36: 2 056 nodes) — are not the same quantity.

A student model of a Chinese-futures teacher, transplanted to crypto, is expected to have
approximately zero skill. The measurements agree, and the reason is structural rather than
tunable.

## 7. Recommendation

**Do not trade this port.** Instead, use what the forensics work actually established as the
transferable asset:

1. **The feature template.** 32 of the 60 features (F0–F27, F30–F33, F42–F45) are
   market-agnostic ATR-normalised price/volume statistics that port cleanly. They are a
   reasonable starting feature set for a *crypto-native* model.
2. **The measured split-frequency ranking** as a feature-selection prior — a real, quantified
   result about which features matter, obtained from 84 692 split tests.
3. **The tooling**: an exact parser, a TDX-faithful feature port, a causality-proven feature
   layer, a walk-forward/purged/embargoed harness with a cost model, and a Credal reviewer that
   refuses to certify a Sharpe it cannot defend.

Concretely, the next rounds should: (a) train a crypto-native model on the ported feature
template (this is where AlphaGPT factor mining and RD-Agent iteration belong), (b) keep the
marginalize configuration as the baseline, (c) treat every new candidate's Sharpe as a claim to
be deflated, not a result, and (d) use turnover-matched nulls as the default yardstick.

## 8. Open risks carried forward

- The `READY` gate may never fire on the original TDX platform (`BARTYPE`/`BARINTERVAL`
  enumeration is unverifiable from the file). If it does not, the source indicator is inert and
  nothing above matters. This needs a human with the TDX client.
- The export only works on the ~1 696 hard-coded contract codes; it is a snapshot, not a
  maintained indicator.
- The upstream is confirmed to be a **GBDT over quantile-binned features** (leaf-wise growth,
  63 leaves per tree, a shared ≤255-bin equal-frequency grid) — but the specific library is not
  confirmed by a fit-and-diff.
