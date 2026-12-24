# Wave 6 nine-asset ML Credal verdicts (1h)

Pooled OOS over the reused Wave 5 rolling folds of the `1h` nine-asset dataset.
S_worst is the worst-case credal lower Sharpe; the verdict is driven by it.
LCB is the 5th percentile of the monthly-cluster bootstrap Sharpe distribution.

| round | point Sharpe | S_worst | S_best | LCB Sharpe | clusters | DSR | adj p | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| w6-1h-lgbm-btcusdt-pooled | 0.149484 | -3.467254 | 2.594688 | -1.001290318426569 | 35 | 0.000634 | 1.0 | reject |
| w6-1h-lgbm-ethusdt-pooled | 0.144996 | -3.46907 | 2.588821 | -0.6502357506077042 | 35 | 0.000616 | 1.0 | reject |
| w6-1h-lgbm-bnbusdt-pooled | 0.686329 | -2.936962 | 3.136816 | -0.2762730736858623 | 35 | 0.006676 | 1.0 | reject |
| w6-1h-lgbm-solusdt-pooled | 1.274969 | -2.49398 | 3.824405 | 0.28706303991228826 | 32 | 0.04281 | 1.0 | reject |
| w6-1h-lgbm-xrpusdt-pooled | 0.218837 | -3.402174 | 2.668621 | -0.47194577200753896 | 35 | 0.000865 | 1.0 | reject |
| w6-1h-lgbm-dogeusdt-pooled | 0.244258 | -3.374621 | 2.693013 | -0.5359514564502732 | 35 | 0.000971 | 1.0 | reject |
| w6-1h-lgbm-adausdt-pooled | -0.01836 | -3.642992 | 2.4347 | -0.7557385919354135 | 35 | 0.00026 | 1.0 | reject |
| w6-1h-lgbm-linkusdt-pooled | 0.920483 | -2.864642 | 3.482587 | -0.18493495488061837 | 32 | 0.013628 | 1.0 | reject |
| w6-1h-lgbm-avaxusdt-pooled | 1.00307 | -2.785568 | 3.567975 | 0.10454011266351243 | 32 | 0.017895 | 1.0 | reject |
