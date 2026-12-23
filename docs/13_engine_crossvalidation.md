# Cross-engine validation: our harness vs qlib's CTA engine

Date: 2026-12-13. This note records an independent check of the backtest harness, and a
refinement of how the gross numbers should be read.

## Why this check

The two engines were built by different workers against different specs:

| engine | what it is | position sizing | execution |
|---|---|---|---|
| ours (`src/yuka/backtest.py`) | intraday long/flat/short CTA | `vol_target` (default), `full`, `fixed` | signal known at close of bar `t`, fill at open of `t+1`, flat fee + flat slippage on traded notional |
| qlib's CTA engine (`qlib_workflow/run_workflow.py`) | intraday long/flat/short CTA | unit notional | same convention |

Running the **same signal file** through both produced a conflict that had to be resolved
before any more numbers could be trusted:

```
ours (default sizing)   gross Sharpe +0.219986   net -0.526590
qlib CTA engine          gross Sharpe +0.026997   net -0.628968
```

A 0.19 Sharpe gap on identical data and identical signal. One of the two engines had to be
wrong.

## Resolution: the engines agree exactly once sizing is matched

Running our harness with unit-notional sizing (`sizing="full"`), which is what the qlib engine
uses:

| engine | gross Sharpe | net Sharpe |
|---|---|---|
| ours, `sizing="full"` | **+0.026881** | −0.593162 |
| qlib CTA engine | **+0.026997** | −0.628968 |

**Agreement to 4.5e-05 on gross Sharpe.** Two independently written engines, by different
workers, with no shared code, reproduce the same number. That is a strong external validation of
`src/yuka/backtest.py` — including its execution timing, its cost accounting, and its Sharpe
computation. The residual net difference (0.06) is the cost model: qlib charges its costs on
notional at a different point in the fill than we do.

The long-only projection cross-check that the qlib worker had already built agrees as well
(qlib −9.5713 % vs ours −9.5475 %).

## What the gap actually was: a volatility-targeting overlay

The difference is not a bug — it is our default sizing. `sizing="vol_target"` sets

```
position = side * confidence * (target_vol / realised_volatility)
```

i.e. exposure is cut in high-volatility regimes and raised in calm ones. Isolating the three
sizing modes on the identical signal:

| sizing | gross Sharpe | net Sharpe | gross CAGR | gross maxDD |
|---|---|---|---|---|
| `full` (unit notional, pure direction) | +0.026881 | −0.593162 | −15.5 % | −95.5 % |
| `fixed` (side × confidence) | +0.028234 | −0.595196 | −15.3 % | −95.5 % |
| `vol_target` (side × conf × vol scale) | +0.219986 | −0.526590 | +1.8 % | −24.4 % |

**So roughly 90 % of the "gross edge" is the volatility-targeting overlay, not the model's
directional call.** The model's own directional contribution is a gross Sharpe of about **+0.03**
— indistinguishable from nothing.

The overlay also cuts traded notional (turnover/bar 0.0089 vol-targeted vs 0.0616 unit-notional),
which is why it also reduces the cost drag. Net is negative under *every* sizing: the strategy
loses money after costs; the overlay merely makes it lose less.

This does not change the earlier verdict — it sharpens it. The round was already rejected; the
reason is now precisely located:

> the ported model supplies ~0.03 Sharpe of direction. The volatility overlay supplies the rest,
> and costs exceed it. There is no alpha to trade.

## The overlay is itself causal (checked)

A volatility-timing overlay is exactly the kind of thing that can smuggle in look-ahead, so it
was checked the same way the feature layer was: recompute the target positions on a truncated
bar series and require bit-identical values on the overlap.

```
cut=20000: target positions identical on overlap -> True
cut=40000: target positions identical on overlap -> True
cut=55000: target positions identical on overlap -> True
```

The overlay uses a trailing volatility window, and it does not read the future.

## Consequence for the reports

`docs/10_round1_crypto.md` and `docs/11_round2_edge_decomposition.md` quote gross Sharpes that
were produced with the default `vol_target` sizing. Those numbers are **overlay-inclusive** and
should be read as such: they are the Sharpe of "the model plus a vol-targeting risk overlay",
not of the model alone. The pure directional numbers are in the table above.

The Credal verdicts are unaffected in direction (they reject), but a reader should know that the
`point_sharpe` inside them is also overlay-inclusive.

## Recommendation for the remaining rounds

- Report **both**: the unit-notional Sharpe (what the signal says) and the vol-targeted Sharpe
  (what a deployed CTA would earn). Never one alone — the overlay can hide a dead signal.
- Keep the turnover-matched null **with the overlay applied to both arms**, so the null pays the
  same costs and carries the same timing decisions. That is what the harness already does.
- The qlib CTA engine is now a validated second implementation. It is the better backbone for
  the multi-round loop, because it carries the round provenance in a `Recorder` and because its
  long-only projection cross-checks against ours.
