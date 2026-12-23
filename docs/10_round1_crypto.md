# Round 1 — the ported model on real crypto data

Date: 2026-12-13. Symbol BTCUSDT, Binance USDT-M perpetual, 1h.
Data: `data/BTCUSDT/1h.parquet`, 63 652 bars, 2019-09-08 18:00 UTC → 2026-12-12 21:00 UTC,
zero missing bars. Signal: the ported model itself
(`yuka.signal_builder.build_signal(bars, 'spec/yuka_model.json')`), F56 marginalised,
F57 = `month_end`, F58/F59 = UTC calendar month.

## Headline

| metric | value |
|---|---|
| gross Sharpe | **+0.64** |
| net Sharpe (taker, 5 bps fee + 2 bps slippage) | **−0.03** |
| net Sharpe (maker fills) | **+0.25** |
| gross CAGR | +5.0 % |
| net CAGR | −0.55 % |
| net max drawdown | −31.4 % |
| turnover | 0.0089 notional/bar (≈ 78× per year) |
| IS Sharpe / OOS Sharpe | +0.12 / −0.35 |
| walk-forward (80 windows) | OOS Sharpe −0.36, 45 % of windows profitable |
| Monte Carlo | Sharpe p5/p50/p95 = −0.64 / −0.04 / +0.59, P(Sharpe ≤ 0) = 0.547 |
| cost break-even multiple | 0.96× |

**The edge does not survive costs.** Gross Sharpe +0.64 is real but small; at 78× annual
turnover the 7 bps round trip consumes essentially all of it. The break-even multiple of
0.96× says the strategy is already *past* break-even at 1× costs — it needs *cheaper* costs
(0.96×) or a bigger gross edge to survive.

## The gross edge is weak and not statistically distinguishable from noise

Two independent checks, both run on the real signal:

1. **Information coefficient.** Correlation between the model's published score and forward
   1h returns: **+0.0083**. The correlation is essentially flat across horizons
   (t+0: +0.0083, t+1: +0.0070, t+2: +0.0068, t+3: +0.0074). A model with real skill shows a
   peak at one horizon and decay at the others. A flat, tiny IC is the signature of a model
   whose predictive content did not survive the transfer.

2. **Turnover-matched null.** Flipping the sign of random *runs* of the signal (preserving the
   run-length structure and therefore the turnover) gives a null with gross Sharpe mean 0.081,
   p95 0.872, against the baseline's 0.640 — **empirical p = 0.194**. The gross edge is not
   significant against a null that matches the strategy's own trading pattern.

Combined with the Credal reviewer's verdict machinery (see below), the honest reading is:
*this port does not demonstrate a crypto edge at 1h on the data tested.*

## Why the transfer is weak — structural reasons, not just noise

The forensic read of the formula (`docs/01_parse.md`) explains it:

- **F56 (`PID`, the product id) is load-bearing.** 13 291 condition nodes in 1 303 of the
  1 366 trees (95.4 %) test it. The original model's first job was *deciding which Chinese
  commodity to trade* — inventory, warehouse receipts, delivery squeezes. Marginalising F56
  (the honest product-agnostic choice) replaces that learned specialisation with its own
  expectation, shrinking the ensemble's variance and biasing TSSUM toward the "average product".
- **F57 (`BDAYS−ADAYS`, days to delivery) has no crypto equivalent.** 5 011 condition nodes
  read it. It encoded "how close is this contract to its delivery event" — the model was
  partly a *calendar* model on top of a price model. Substituting a UTC month-end countdown
  preserves the shape (a monotone countdown resetting at a period boundary) and none of the
  economic content.
- **F58/F59 (delivery-month seasonality) carry a phase error** of 1–3 months (30° per month of
  delivery lag) — the trees' learned seasonality clock is applied to the wrong month.
- **Open interest is unavailable for 98.8 % of the history.** `oi` is only populated for the
  last 721 bars (the exchange retains ~30 days). F28, F29, F31, F50, F51 are therefore NaN
  for the whole backtest, and those trees fall to their parsed `null_branch`. The OI features
  are a material part of the original model.
- **Volume units differ** (futures contracts vs. crypto coin volume), so F23–F27, F31, F52, F53
  are venue-specific in scale.

None of these are fixable by tuning. They are reasons to expect a *weak* transfer, and the
measurements agree.

## What is NOT wrong

The port itself is verified, not assumed:

- The formula is parsed exactly: 60 features, 1 366 trees (423 TM + 943 TS), zero unparsed
  constructs. Every tree is evaluated twice — once by walking the original TDX source AST with
  an independent evaluator, once by walking the parsed node grammar — over 12 random feature
  vectors each (16 392 comparisons), with ~15 % of features randomly missing so the NULL paths
  are exercised. All agree. 10/10 parse tests pass.
- The feature port reproduces TDX operator semantics that differ from pandas defaults
  (`MA` over the last N *non-null* values, `STD` with the n−1 divisor, `VALUEWHEN`,
  `BARSLAST`, `INTPART`, NaN-propagating `MAX`/`MIN`). 26/26 feature tests pass, including
  hand-computed values for F0 and F28, the daily-series alignment, the READY gate, and the
  REF semantics.
- The validation harness is real: 20/20 backtest tests pass, including a look-ahead test with
  power (a signal that peeks *is* detected) and hand-computed fee accounting.

## Harness defects found and fixed in this round

Two defects in the harness produced wrong verdicts on real data; both are fixed in the
follow-up commit (see `docs/05_validation.md` for the corrected contract):

1. **`shift_backward` mis-flagged look-ahead.** The model already carries the TDX `REF(x,1)`
   lag, and the harness adds one more bar, so the delivered signal is two bars stale. Shifting
   it one bar "into the future" merely removed the harness's extra conservatism — that is
   correct live-trading timing, not look-ahead. The probe now injects
   `signal_lag_bars + 1` bars of genuine look-ahead. Measured: the true look-ahead injection
   *destroys* the strategy (net Sharpe −0.03 → −0.46), i.e. the feature layer does not peek.

2. **`sign_flip` used an unmatched null.** Flipping signs per bar inflated the null's turnover
   ~20×, so the null paid far more costs than the baseline; the resulting p-value measured the
   cost difference, not directional skill (spurious p = 0.0196). The null is now
   turnover-matched (run-preserving) and the verdict is taken against the gross Sharpe.

## Next steps, in priority order

1. **Get open-interest history.** cryptohftdata has Binance OI back to 2025-06-28; extending
   it over the full test window restores F28/F29/F31/F50/F51 and removes the largest
   data-driven handicap. Highest-value single action.
2. **Re-run the ladder with the OI-complete series** and check whether the gross IC improves.
   If the IC stays at ~0.008 with the OI features alive, the transfer hypothesis is dead and
   the project should pivot to *training a crypto-native model* rather than porting this one.
3. **Test the horizon hypothesis.** The IC is flat across t+0..t+3 on 1h. The original was a
   60-minute-bar model; test 4h and daily bars before concluding the signal itself is inert.
4. **Reduce turnover.** At 78×/yr the strategy is a cost trap. Any variant that holds
   positions longer (the model's own run length is already 44 bars) changes the economics more
   than any parameter tweak.
5. **Only then** run the AlphaGPT factor-mining loop and the RD-Agent strategy-iteration loop,
   using the corrected harness as the fitness function and the Credal reviewer as the gate.
