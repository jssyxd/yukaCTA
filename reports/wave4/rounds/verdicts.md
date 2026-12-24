# Wave D rolling 4h Credal verdicts

Pooled OOS across 6 rolling folds (720d train, 45d val, 120d purged test each).
S_worst is the worst-case credal lower Sharpe; verdict is driven by it.

| round | point Sharpe | S_worst | S_best | cost break-even | DSR | adj p | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| w4d-4h-bitcoin-momentum-strateg-btcusdt-pooled | 0.248267 | -3.063921 | 2.393907 | 1.444058 | 0.003733 | 1.0 | reject |
| w4d-4h-bitcoin-momentum-strateg-ethusdt-pooled | 0.681013 | -2.620002 | 2.819415 | 2.63055 | 0.019609 | 1.0 | reject |
| w4d-4h-bitcoin-momentum-strateg-bnbusdt-pooled | 0.233897 | -3.091709 | 2.388229 | 1.544916 | 0.003499 | 1.0 | reject |
| w4d-4h-bitcoin-momentum-strateg-solusdt-pooled | -0.345573 | -3.671345 | 1.808867 | None | 0.000223 | 1.0 | reject |
| w4d-4h-btc-4h-volume-breakout-m-btcusdt-pooled | -0.062706 | -3.392447 | 2.094305 | 0.706674 | 0.000925 | 1.0 | reject |
| w4d-4h-btc-4h-volume-breakout-m-ethusdt-pooled | 0.528563 | -2.737666 | 2.64443 | None | 0.011615 | 1.0 | reject |
| w4d-4h-btc-4h-volume-breakout-m-bnbusdt-pooled | 1.991003 | -1.141329 | 4.020132 | None | 0.477334 | 1.0 | reject |
| w4d-4h-btc-4h-volume-breakout-m-solusdt-pooled | 0.897509 | -2.371174 | 3.014967 | None | 0.040663 | 1.0 | reject |
| w4d-4h-btc-mean-reversion-rsi-b-btcusdt-pooled | -0.5046 | -3.817231 | 1.641327 | None | 9.3e-05 | 1.0 | reject |
| w4d-4h-btc-mean-reversion-rsi-b-ethusdt-pooled | -0.873895 | -4.165333 | 1.258303 | None | 1e-05 | 1.0 | reject |
| w4d-4h-btc-mean-reversion-rsi-b-bnbusdt-pooled | -0.242931 | -3.555161 | 1.902736 | None | 0.000379 | 1.0 | reject |
| w4d-4h-btc-mean-reversion-rsi-b-solusdt-pooled | 0.308234 | -3.030073 | 2.470794 | None | 0.004741 | 1.0 | reject |
| w4d-4h-market-regime-transition-btcusdt-pooled | 0.537992 | -2.809414 | 2.706446 | None | 0.011459 | 1.0 | reject |
| w4d-4h-market-regime-transition-ethusdt-pooled | 0.797603 | -2.573645 | 2.981502 | None | 0.0274 | 1.0 | reject |
| w4d-4h-market-regime-transition-bnbusdt-pooled | 0.485382 | -2.840618 | 2.639969 | None | 0.009543 | 1.0 | reject |
| w4d-4h-market-regime-transition-solusdt-pooled | 0.235474 | -3.073832 | 2.379247 | None | 0.00354 | 1.0 | reject |
| w4d-4h-smart-trend-candles-stra-btcusdt-pooled | 1.008103 | -2.290153 | 3.144718 | None | 0.055028 | 1.0 | reject |
| w4d-4h-smart-trend-candles-stra-ethusdt-pooled | 0.645593 | -2.67462 | 2.796432 | None | 0.017117 | 1.0 | reject |
| w4d-4h-smart-trend-candles-stra-bnbusdt-pooled | 1.52378 | -1.778782 | 3.663184 | None | 0.191994 | 1.0 | reject |
| w4d-4h-smart-trend-candles-stra-solusdt-pooled | 1.318418 | -1.958977 | 3.441519 | None | 0.12576 | 1.0 | reject |
| w4d-4h-stair-reversal-ladder-st-btcusdt-pooled | 1.506697 | -1.798158 | 3.647587 | None | 0.185071 | 1.0 | reject |
| w4d-4h-stair-reversal-ladder-st-ethusdt-pooled | 0.33564 | -2.99724 | 2.494684 | None | 0.005308 | 1.0 | reject |
| w4d-4h-stair-reversal-ladder-st-bnbusdt-pooled | 0.949617 | -2.392015 | 3.114331 | None | 0.044734 | 1.0 | reject |
| w4d-4h-stair-reversal-ladder-st-solusdt-pooled | 1.045572 | -2.249935 | 3.180406 | None | 0.061336 | 1.0 | reject |
| w4d-4h-lgbm-bnbusdt-pooled | 0.371395 | -2.958998 | 2.528828 | 2.844842 | 0.00613 | 1.0 | reject |
| w4d-4h-lgbm-btcusdt-pooled | -0.750898 | -4.083966 | 1.408268 | None | 2.3e-05 | 1.0 | reject |
| w4d-4h-lgbm-ethusdt-pooled | -0.580088 | -3.902304 | 1.572048 | None | 6.1e-05 | 1.0 | reject |
| w4d-4h-lgbm-solusdt-pooled | -0.453629 | -4.092133 | 1.903399 | None | 0.000154 | 1.0 | reject |
