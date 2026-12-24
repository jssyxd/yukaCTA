# Wave 5 rolling matrix Credal verdicts

Pooled OOS over the rolling folds of the 1h and 4h Wave 5 matrices.
S_worst is the worst-case credal lower Sharpe; the verdict is driven by it.
LCB is the 5th percentile of the monthly-cluster bootstrap Sharpe distribution.

| round | point Sharpe | S_worst | S_best | LCB Sharpe | clusters | DSR | adj p | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| w5-1h-bitcoin-momentum-strateg-bnbusdt-pooled | -0.893277 | -4.345982 | 1.382825 | -2.1217871712850047 | 35 | 5e-06 | 1.0 | reject |
| w5-1h-bitcoin-momentum-strateg-btcusdt-pooled | -1.660742 | -5.097929 | 0.602721 | -2.7766232260252455 | 35 | 0.0 | 1.0 | reject |
| w5-1h-bitcoin-momentum-strateg-ethusdt-pooled | -0.8619 | -4.332793 | 1.424988 | -2.1165670827328698 | 35 | 6e-06 | 1.0 | reject |
| w5-1h-bitcoin-momentum-strateg-solusdt-pooled | 0.757136 | -2.643205 | 2.999875 | -0.33863972405135706 | 35 | 0.01739 | 1.0 | reject |
| w5-1h-btc-4h-volume-breakout-m-bnbusdt-pooled | 1.162635 | -2.236925 | 3.408195 | -0.22506364648294547 | 35 | 0.061349 | 1.0 | reject |
| w5-1h-btc-4h-volume-breakout-m-btcusdt-pooled | 0.914817 | -2.519493 | 3.181106 | -0.46459998590345986 | 35 | 0.028507 | 1.0 | reject |
| w5-1h-btc-4h-volume-breakout-m-ethusdt-pooled | 1.155264 | -2.262953 | 3.412051 | -0.16194686501198352 | 35 | 0.059379 | 1.0 | reject |
| w5-1h-btc-4h-volume-breakout-m-solusdt-pooled | 1.655871 | -1.674523 | 3.856792 | 0.5812883407463024 | 35 | 0.213668 | 1.0 | reject |
| w5-1h-btc-mean-reversion-rsi-b-bnbusdt-pooled | 0.453841 | -3.016745 | 2.75057 | -0.38410873966324677 | 35 | 0.004907 | 1.0 | reject |
| w5-1h-btc-mean-reversion-rsi-b-btcusdt-pooled | -1.216989 | -4.652056 | 1.054168 | -2.134415690849571 | 35 | 0.0 | 1.0 | reject |
| w5-1h-btc-mean-reversion-rsi-b-ethusdt-pooled | -1.284832 | -4.714338 | 0.983689 | -2.1511748523489587 | 35 | 0.0 | 1.0 | reject |
| w5-1h-btc-mean-reversion-rsi-b-solusdt-pooled | -0.992502 | -4.4428 | 1.291811 | -1.7295433677565166 | 35 | 2e-06 | 1.0 | reject |
| w5-1h-lgbm-bnbusdt-pooled | 0.453618 | -3.057282 | 2.789985 | -0.7502583388602803 | 35 | 0.004186 | 1.0 | reject |
| w5-1h-lgbm-btcusdt-pooled | 0.573541 | -2.932278 | 2.907348 | -0.7060208827032364 | 35 | 0.006747 | 1.0 | reject |
| w5-1h-lgbm-ethusdt-pooled | -0.476416 | -3.98296 | 1.858684 | -1.7236539934147888 | 35 | 3.9e-05 | 1.0 | reject |
| w5-1h-lgbm-solusdt-pooled | 1.017879 | -2.626388 | 3.445522 | -0.014399854103500443 | 32 | 0.028327 | 1.0 | reject |
| w5-1h-market-regime-transition-bnbusdt-pooled | 0.40864 | -3.04619 | 2.698886 | -0.9262074438649233 | 35 | 0.003935 | 1.0 | reject |
| w5-1h-market-regime-transition-btcusdt-pooled | 1.308209 | -2.108029 | 3.570955 | 0.1219692243511386 | 35 | 0.086733 | 1.0 | reject |
| w5-1h-market-regime-transition-ethusdt-pooled | 1.519854 | -1.905738 | 3.789765 | 0.389737827068399 | 35 | 0.142864 | 1.0 | reject |
| w5-1h-market-regime-transition-solusdt-pooled | 1.121294 | -2.283274 | 3.379152 | 0.09606094218527407 | 35 | 0.051519 | 1.0 | reject |
| w5-1h-smart-trend-candles-stra-bnbusdt-pooled | 0.388651 | -3.092577 | 2.700114 | -0.8144955765562 | 35 | 0.003428 | 1.0 | reject |
| w5-1h-smart-trend-candles-stra-btcusdt-pooled | 0.177517 | -3.30262 | 2.486428 | -0.9731778140423308 | 35 | 0.00138 | 1.0 | reject |
| w5-1h-smart-trend-candles-stra-ethusdt-pooled | 0.370389 | -3.106712 | 2.678206 | -0.906712283036753 | 35 | 0.003211 | 1.0 | reject |
| w5-1h-smart-trend-candles-stra-solusdt-pooled | 0.810572 | -2.659613 | 3.115593 | -0.3207728390552785 | 35 | 0.017442 | 1.0 | reject |
| w5-1h-stair-reversal-ladder-st-bnbusdt-pooled | 0.022463 | -3.473522 | 2.34723 | -1.1049778253500404 | 35 | 0.000612 | 1.0 | reject |
| w5-1h-stair-reversal-ladder-st-btcusdt-pooled | -0.205745 | -3.69728 | 2.114339 | -1.3914942156905252 | 35 | 0.000195 | 1.0 | reject |
| w5-1h-stair-reversal-ladder-st-ethusdt-pooled | 0.99005 | -2.494935 | 3.306648 | -0.19450331299424517 | 35 | 0.030915 | 1.0 | reject |
| w5-1h-stair-reversal-ladder-st-solusdt-pooled | 0.620999 | -2.866248 | 2.940797 | -0.34180529106909796 | 35 | 0.008345 | 1.0 | reject |
| w5-4h-bitcoin-momentum-strateg-bnbusdt-pooled | -0.728583 | -4.575322 | 1.768711 | -1.451693793300526 | 28 | 4.2e-05 | 1.0 | reject |
| w5-4h-bitcoin-momentum-strateg-btcusdt-pooled | 0.436265 | -3.391924 | 2.917873 | -0.835319695325833 | 28 | 0.006238 | 1.0 | reject |
| w5-4h-bitcoin-momentum-strateg-ethusdt-pooled | 0.008533 | -3.842054 | 2.506516 | -1.1014228733866684 | 28 | 0.001234 | 1.0 | reject |
| w5-4h-bitcoin-momentum-strateg-solusdt-pooled | -0.258799 | -4.121644 | 2.250721 | -1.7222839099198601 | 28 | 0.000383 | 1.0 | reject |
| w5-4h-btc-4h-volume-breakout-m-bnbusdt-pooled | 0.067984 | -3.802196 | 2.58734 | -0.9102657970410502 | 28 | 0.001418 | 1.0 | reject |
| w5-4h-btc-4h-volume-breakout-m-btcusdt-pooled | 0.084166 | -3.78414 | 2.598964 | -1.5729049964044621 | 28 | 0.001569 | 1.0 | reject |
| w5-4h-btc-4h-volume-breakout-m-ethusdt-pooled | 0.676486 | -3.148756 | 3.164957 | -0.6583974790127839 | 28 | 0.012887 | 1.0 | reject |
| w5-4h-btc-4h-volume-breakout-m-solusdt-pooled | 0.683633 | -3.15737 | 3.185596 | -0.6290617129034609 | 28 | 0.012755 | 1.0 | reject |
| w5-4h-btc-mean-reversion-rsi-b-bnbusdt-pooled | 0.786474 | -3.143575 | 3.35114 | -0.19468504915515122 | 28 | 0.01609 | 1.0 | reject |
| w5-4h-btc-mean-reversion-rsi-b-btcusdt-pooled | 0.317246 | -3.569719 | 2.850731 | -1.3262590818862667 | 28 | 0.003537 | 1.0 | reject |
| w5-4h-btc-mean-reversion-rsi-b-ethusdt-pooled | 0.171822 | -3.727673 | 2.715028 | -1.0743346799097253 | 28 | 0.002014 | 1.0 | reject |
| w5-4h-btc-mean-reversion-rsi-b-solusdt-pooled | -0.136063 | -4.03304 | 2.408507 | -0.8963206514435732 | 28 | 0.000556 | 1.0 | reject |
| w5-4h-lgbm-bnbusdt-pooled | -0.513431 | -4.46464 | 2.083681 | -1.4562395396168324 | 28 | 7.9e-05 | 1.0 | reject |
| w5-4h-lgbm-btcusdt-pooled | -0.993717 | -4.96132 | 1.615333 | -2.3270676368627354 | 28 | 6e-06 | 1.0 | reject |
| w5-4h-lgbm-ethusdt-pooled | -1.613326 | -5.54751 | 0.974882 | -2.6990943177595947 | 28 | 0.0 | 1.0 | reject |
| w5-4h-lgbm-solusdt-pooled | 0.078381 | -4.40865 | 3.031566 | -1.3679899407505074 | 22 | 0.001025 | 1.0 | reject |
| w5-4h-market-regime-transition-bnbusdt-pooled | 0.233927 | -3.703667 | 2.809345 | -0.5494819261891094 | 28 | 0.002346 | 1.0 | reject |
| w5-4h-market-regime-transition-btcusdt-pooled | 1.168517 | -2.80594 | 3.765164 | -0.6669251102759497 | 28 | 0.044104 | 1.0 | reject |
| w5-4h-market-regime-transition-ethusdt-pooled | 1.389353 | -2.384669 | 3.856431 | -0.23268976986186385 | 28 | 0.087491 | 1.0 | reject |
| w5-4h-market-regime-transition-solusdt-pooled | 1.050492 | -2.848616 | 3.602109 | -0.16992356531322764 | 28 | 0.033447 | 1.0 | reject |
| w5-4h-smart-trend-candles-stra-bnbusdt-pooled | 0.598826 | -3.331269 | 3.174711 | -0.1572850259725733 | 28 | 0.008167 | 1.0 | reject |
| w5-4h-smart-trend-candles-stra-btcusdt-pooled | 0.594874 | -3.320465 | 3.158463 | -0.8831374428173132 | 28 | 0.008297 | 1.0 | reject |
| w5-4h-smart-trend-candles-stra-ethusdt-pooled | -0.123522 | -4.046675 | 2.446511 | -1.1657613267783553 | 28 | 0.00053 | 1.0 | reject |
| w5-4h-smart-trend-candles-stra-solusdt-pooled | 1.690839 | -2.156796 | 4.213931 | 0.31646902472028277 | 28 | 0.150681 | 1.0 | reject |
| w5-4h-stair-reversal-ladder-st-bnbusdt-pooled | -0.490163 | -4.407795 | 2.082523 | -1.6871224265433025 | 28 | 9e-05 | 1.0 | reject |
| w5-4h-stair-reversal-ladder-st-btcusdt-pooled | 0.723877 | -3.213467 | 3.307055 | -0.7919002487423382 | 28 | 0.01196 | 1.0 | reject |
| w5-4h-stair-reversal-ladder-st-ethusdt-pooled | 0.075978 | -3.861357 | 2.660388 | -1.239482218773007 | 28 | 0.001145 | 1.0 | reject |
| w5-4h-stair-reversal-ladder-st-solusdt-pooled | 1.627935 | -2.255798 | 4.179537 | -0.23379010340604742 | 28 | 0.127038 | 1.0 | reject |

## Evidence-ranked follow-ups

Candidates whose monthly-cluster bootstrap 95% LCB is above zero
(the only ones the OOS evidence does not exclude):

| round | point Sharpe | LCB Sharpe | clusters | S_worst | verdict |
|---|---:|---:|---:|---:|---|
| w5-1h-btc-4h-volume-breakout-m-solusdt-pooled | 1.655871 | 0.5812883407463024 | 35 | -1.674523 | reject |
| w5-1h-market-regime-transition-btcusdt-pooled | 1.308209 | 0.1219692243511386 | 35 | -2.108029 | reject |
| w5-1h-market-regime-transition-ethusdt-pooled | 1.519854 | 0.389737827068399 | 35 | -1.905738 | reject |
| w5-1h-market-regime-transition-solusdt-pooled | 1.121294 | 0.09606094218527407 | 35 | -2.283274 | reject |
| w5-4h-smart-trend-candles-stra-solusdt-pooled | 1.690839 | 0.31646902472028277 | 28 | -2.156796 | reject |

All of them are still `reject`: the Credal worst-case lower bound stays negative under the per-record running N_eff (466-1,100) and remains negative at the global 1,106-trial ledger count.

Prune: candidates whose pooled net Sharpe and worst-case bounds are negative
(the edge is not a cost problem), and the 4h LightGBM student model as a
signal (full 9-fold pooled OOS is negative; SOLUSDT ML pooled records are
censored after compounding-account blowups). The per-table `gross` column in
the observation is a fold-0 reference, not pooled gross.
