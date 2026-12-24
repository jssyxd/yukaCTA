# Playbook: Rolling Retrain and Rolling Backtest

1. Build dataset + rolling folds:
   ```bash
   python tools/build_wave4_dataset.py
   ```
2. Validate the fold artifact: 6 folds, train 1620 / val 270 / test 720 / gap 49 bars, no holdout row.
3. If LightGBM must run on Kaggle:
   ```bash
   env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/wave4_4h/dataset -t -r zip
   env -u KAGGLE_API_TOKEN kaggle kernels push -p kaggle/wave4_4h/kernel
   env -u KAGGLE_API_TOKEN kaggle kernels output opclown1/yukacta-wave4-4h-train -p reports/wave4/kaggle
   ```
4. Run matrix:
   ```bash
   python tools/run_wave4_rolling.py
   ```
5. Inspect:
   - per-fold `nautilus_net_sharpe`, `reconciled`, `n_trades`;
   - pooled Credal verdict, `S_worst`, `adjusted_p`, `cost break-even`;
   - per-fold stability and regime transfer.
6. If a fold fails, fix the root cause; do not drop the fold.
7. Write `observation.md` and update the append-only trial ledger.
