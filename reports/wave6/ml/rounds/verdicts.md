# Wave 6 nine-asset ML Credal verdicts (1h + 4h)

Pooled OOS over the reused Wave 5 rolling folds of the nine-asset dataset.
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
| w6-4h-lgbm-btcusdt-pooled | -1.204683 | -5.392919 | 1.62324 | -2.4232494465365324 | 28 | 1e-06 | 1.0 | reject |
| w6-4h-lgbm-ethusdt-pooled | -0.802741 | -4.962588 | 2.006415 | -1.8647256399499483 | 28 | 5e-06 | 1.0 | reject |
| w6-4h-lgbm-bnbusdt-pooled | -0.583176 | -4.740194 | 2.224468 | -1.5852925376144515 | 28 | 1.8e-05 | 1.0 | reject |
| w6-4h-lgbm-solusdt-pooled | -0.22726 | -4.955069 | 2.966346 | -1.9004833847177882 | 22 | 0.000122 | 1.0 | reject |
| w6-4h-lgbm-xrpusdt-pooled | 0.292365 | -3.845154 | 3.087625 | -0.9559144383530506 | 28 | 0.001081 | 1.0 | reject |
| w6-4h-lgbm-dogeusdt-pooled | -0.465959 | -4.636161 | 2.351773 | -1.5549999258791847 | 28 | 3.3e-05 | 1.0 | reject |
| w6-4h-lgbm-adausdt-pooled | -1.017128 | -5.421658 | 1.959347 | -2.2715321025462236 | 25 | 2e-06 | 1.0 | reject |
| w6-4h-lgbm-linkusdt-pooled | -0.659387 | -5.084085 | 2.331128 | -1.6771337613995587 | 25 | 1.4e-05 | 1.0 | reject |
| w6-4h-lgbm-avaxusdt-pooled | -1.138396 | -5.483383 | 1.798645 | -2.3039493434073646 | 25 | 1e-06 | 1.0 | reject |
