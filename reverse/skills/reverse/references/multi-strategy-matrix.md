# Multi-Strategy / Multi-Asset / Multi-Timeframe Matrix

The matrix is the unit of evidence. One slice is never enough.

## Axes

| Axis | Minimum | Notes |
|---|---|---|
| Strategy family | momentum/trend, mean-reversion, breakout/volatility, regime | add carry/funding or microstructure when data exists |
| Asset | 2 liquid + 1 diversifier | include spot vs perpetual where both exist |
| Timeframe | native + one lower + one higher | align fold duration across timeframes or report per-timeframe power |
| Fold | rolling, purged | at least 4 folds; pool OOS for Credal |
| Cost | 1x + 2x minimum, ladder 0.5x–3x | funding unscaled |
| Regime | up/down/high-vol/low-vol | report from the same OOS set |

## Strategy registry

Each strategy has:

- source record and license;
- causal port and tests;
- native timeframe and parameter defaults;
- strategy family and expected edge decay;
- status (`fetched`, `unavailable`, `ported`, `tested`, `retired`);
- trial id.

Do not let an unavailable or unported strategy appear in a result table as if it ran.

## Rule vs ML

Rule strategies are not retrained but are evaluated on the same rolling fold schedule as ML models. ML strategies retrain each fold; their signals are compared to rule baselines on identical holdout-free test windows and costs.

## Generalization ladder

1. Single asset, native timeframe, 1 fold — smoke only.
2. Multi-fold rolling on same asset/timeframe — stability check.
3. Multi-asset same timeframe — asset overfit check.
4. Multi-timeframe — decay/cost check.
5. Other strategy family/asset class — premise check.
6. Untouched holdout/prospective — only after pooled Credal gives a defensible positive worst case.

## Reporting

Produce:

- `stage_table_<wave>.csv` with one row per slice;
- `pooled/records` and `verdicts.json` per strategy/asset;
- `observation.md` summarizing what happened, including rejected slices;
- a compact final table for the README with costs and verdicts.

Never report only winners; the dispersion across assets and folds is evidence.
