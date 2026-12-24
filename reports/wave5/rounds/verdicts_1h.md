# Wave 5 rolling matrix Credal verdicts (1h)

Pooled OOS over the rolling folds of the `1h` matrix.
S_worst is the worst-case credal lower Sharpe; the verdict is driven by it.
LCB is the 5th percentile of the monthly-cluster bootstrap Sharpe distribution.

| round | point Sharpe | S_worst | S_best | LCB Sharpe | clusters | DSR | adj p | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| w5-1h-bitcoin-momentum-strateg-btcusdt-pooled | -1.660742 | -5.097929 | 0.602721 | -2.7766232260252455 | 35 | 0.0 | 1.0 | reject |
| w5-1h-bitcoin-momentum-strateg-ethusdt-pooled | -0.8619 | -4.332793 | 1.424988 | -2.1165670827328698 | 35 | 6e-06 | 1.0 | reject |
| w5-1h-bitcoin-momentum-strateg-bnbusdt-pooled | -0.893277 | -4.345982 | 1.382825 | -2.1217871712850047 | 35 | 5e-06 | 1.0 | reject |
| w5-1h-bitcoin-momentum-strateg-solusdt-pooled | 0.757136 | -2.643205 | 2.999875 | -0.33863972405135706 | 35 | 0.01739 | 1.0 | reject |
| w5-1h-btc-4h-volume-breakout-m-btcusdt-pooled | 0.914817 | -2.519493 | 3.181106 | -0.46459998590345986 | 35 | 0.028507 | 1.0 | reject |
| w5-1h-btc-4h-volume-breakout-m-ethusdt-pooled | 1.155264 | -2.262953 | 3.412051 | -0.16194686501198352 | 35 | 0.059379 | 1.0 | reject |
| w5-1h-btc-4h-volume-breakout-m-bnbusdt-pooled | 1.162635 | -2.236925 | 3.408195 | -0.22506364648294547 | 35 | 0.061349 | 1.0 | reject |
| w5-1h-btc-4h-volume-breakout-m-solusdt-pooled | 1.655871 | -1.674523 | 3.856792 | 0.5812883407463024 | 35 | 0.213668 | 1.0 | reject |
| w5-1h-btc-mean-reversion-rsi-b-btcusdt-pooled | -1.216989 | -4.652056 | 1.054168 | -2.134415690849571 | 35 | 0.0 | 1.0 | reject |
| w5-1h-btc-mean-reversion-rsi-b-ethusdt-pooled | -1.284832 | -4.714338 | 0.983689 | -2.1511748523489587 | 35 | 0.0 | 1.0 | reject |
| w5-1h-btc-mean-reversion-rsi-b-bnbusdt-pooled | 0.453841 | -3.016745 | 2.75057 | -0.38410873966324677 | 35 | 0.004907 | 1.0 | reject |
| w5-1h-btc-mean-reversion-rsi-b-solusdt-pooled | -0.992502 | -4.4428 | 1.291811 | -1.7295433677565166 | 35 | 2e-06 | 1.0 | reject |
| w5-1h-market-regime-transition-btcusdt-pooled | 1.308209 | -2.108029 | 3.570955 | 0.1219692243511386 | 35 | 0.086733 | 1.0 | reject |
| w5-1h-market-regime-transition-ethusdt-pooled | 1.519854 | -1.905738 | 3.789765 | 0.389737827068399 | 35 | 0.142864 | 1.0 | reject |
| w5-1h-market-regime-transition-bnbusdt-pooled | 0.40864 | -3.04619 | 2.698886 | -0.9262074438649233 | 35 | 0.003935 | 1.0 | reject |
| w5-1h-market-regime-transition-solusdt-pooled | 1.121294 | -2.283274 | 3.379152 | 0.09606094218527407 | 35 | 0.051519 | 1.0 | reject |
| w5-1h-smart-trend-candles-stra-btcusdt-pooled | 0.177517 | -3.30262 | 2.486428 | -0.9731778140423308 | 35 | 0.00138 | 1.0 | reject |
| w5-1h-smart-trend-candles-stra-ethusdt-pooled | 0.370389 | -3.106712 | 2.678206 | -0.906712283036753 | 35 | 0.003211 | 1.0 | reject |
| w5-1h-smart-trend-candles-stra-bnbusdt-pooled | 0.388651 | -3.092577 | 2.700114 | -0.8144955765562 | 35 | 0.003428 | 1.0 | reject |
| w5-1h-smart-trend-candles-stra-solusdt-pooled | 0.810572 | -2.659613 | 3.115593 | -0.3207728390552785 | 35 | 0.017442 | 1.0 | reject |
| w5-1h-stair-reversal-ladder-st-btcusdt-pooled | -0.205745 | -3.69728 | 2.114339 | -1.3914942156905252 | 35 | 0.000195 | 1.0 | reject |
| w5-1h-stair-reversal-ladder-st-ethusdt-pooled | 0.99005 | -2.494935 | 3.306648 | -0.19450331299424517 | 35 | 0.030915 | 1.0 | reject |
| w5-1h-stair-reversal-ladder-st-bnbusdt-pooled | 0.022463 | -3.473522 | 2.34723 | -1.1049778253500404 | 35 | 0.000612 | 1.0 | reject |
| w5-1h-stair-reversal-ladder-st-solusdt-pooled | 0.620999 | -2.866248 | 2.940797 | -0.34180529106909796 | 35 | 0.008345 | 1.0 | reject |
| w5-1h-lgbm-bnbusdt-pooled | 0.453618 | -3.057282 | 2.789985 | -0.7502583388602803 | 35 | 0.004186 | 1.0 | reject |
| w5-1h-lgbm-btcusdt-pooled | 0.573541 | -2.932278 | 2.907348 | -0.7060208827032364 | 35 | 0.006747 | 1.0 | reject |
| w5-1h-lgbm-ethusdt-pooled | -0.476416 | -3.98296 | 1.858684 | -1.7236539934147888 | 35 | 3.9e-05 | 1.0 | reject |
| w5-1h-lgbm-solusdt-pooled | 1.017879 | -2.626388 | 3.445522 | -0.014399854103500443 | 32 | 0.028327 | 1.0 | reject |
