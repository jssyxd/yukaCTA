# Wave 6 nine-asset ML Credal verdicts (4h)

Pooled OOS over the reused Wave 5 rolling folds of the `4h` nine-asset dataset.
S_worst is the worst-case credal lower Sharpe; the verdict is driven by it.
LCB is the 5th percentile of the monthly-cluster bootstrap Sharpe distribution.

| round | point Sharpe | S_worst | S_best | LCB Sharpe | clusters | DSR | adj p | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| w6-4h-lgbm-btcusdt-pooled | -1.204683 | -5.392919 | 1.62324 | -2.4232494465365324 | 28 | 1e-06 | 1.0 | reject |
| w6-4h-lgbm-ethusdt-pooled | -0.802741 | -4.962588 | 2.006415 | -1.8647256399499483 | 28 | 5e-06 | 1.0 | reject |
| w6-4h-lgbm-bnbusdt-pooled | -0.583176 | -4.740194 | 2.224468 | -1.5852925376144515 | 28 | 1.8e-05 | 1.0 | reject |
| w6-4h-lgbm-solusdt-pooled | -0.22726 | -4.955069 | 2.966346 | -1.9004833847177882 | 22 | 0.000122 | 1.0 | reject |
| w6-4h-lgbm-xrpusdt-pooled | 0.292365 | -3.845154 | 3.087625 | -0.9559144383530506 | 28 | 0.001081 | 1.0 | reject |
| w6-4h-lgbm-dogeusdt-pooled | -0.465959 | -4.636161 | 2.351773 | -1.5549999258791847 | 28 | 3.3e-05 | 1.0 | reject |
| w6-4h-lgbm-adausdt-pooled | -1.017128 | -5.421658 | 1.959347 | -2.2715321025462236 | 25 | 2e-06 | 1.0 | reject |
| w6-4h-lgbm-linkusdt-pooled | -0.659387 | -5.084085 | 2.331128 | -1.6771337613995587 | 25 | 1.4e-05 | 1.0 | reject |
| w6-4h-lgbm-avaxusdt-pooled | -1.138396 | -5.483383 | 1.798645 | -2.3039493434073646 | 25 | 1e-06 | 1.0 | reject |
