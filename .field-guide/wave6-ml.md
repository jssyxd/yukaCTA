# Field guide — Wave 6: nine-asset pre-holdout Kaggle LightGBM + Nautilus (2026-12-24)

Worker `w6-ml`. Durable learnings; append-only, dated.

- **The Wave 5 fold geometry is reusable verbatim only if the dataset window
  starts at `folds[0].train_start_ts`.** `data/wave5/governed` has 21 extra 1h
  bars (6 extra 4h bars) before `2021-12-21T21:00:00Z`; including them shifts
  every bar index by 21 and silently re-dates every fold. `tools/build_wave6_9asset_dataset.py`
  cuts to the fold window, takes the nine-symbol timestamp intersection and
  **hard-fails unless the intersection length equals the fold artifact's
  `n_bars_pre_holdout`** (35,019 / 8,754). Keep that assertion; it is the only
  thing that keeps a "reused fold" honest.
- **The bar that closes exactly at the holdout start is in the governed lake.**
  `load_governed_bars` returns a bar with close `2025-12-20T00:00:00Z`; every
  pre-holdout cut must use `index < holdout_start`, not `<=`.
- **A bigger Kaggle dataset did not need a bigger kernel.** 315,171 rows (1h,
  nine symbols) uploaded as a 70 MB parquet, and the kernel finished in minutes:
  12 folds x ~38,880 training rows. Kernel runtime was dominated by upload, not
  by LightGBM.
- **Kaggle dataset creation is asynchronous.** `kaggle datasets files
  <new-dataset>` returns `403 Forbidden` for a minute or two after
  `datasets create` even though the files are already listed in the create
  output. Retry instead of concluding the upload failed.
- **The ML-direct signal is a buy-and-hold in about 44 % of blocks.** 47 of 108
  (1h) and 38 of 81 (4h) symbol-fold prediction blocks have one prediction sign
  for the whole test window, and 37/105 / 27/76 ok slices have
  `signal_change_rate == 0`. Pooled Sharpes for this student must be read as
  "passive exposure to the asset", and `n_trades` (median 5 on 1h, 2.5 on 4h)
  must be quoted next to them.
- **A one-sided ML signal plus a fixed-quantity Nautilus position blows the
  account up.** On 8 of 189 Wave 6 slices `compute_metrics` raised
  `equity must stay positive (compounding account)`: AVAX 1h fold_04 is short
  the whole window while the price runs 8.895 -> 24.105, the adapter never
  rebalances its base quantity, and net equity goes negative. The legacy
  reference engine on the same window ends at -68.5 % because it rebalances to
  a fraction of equity every bar. `tools/run_wave4_rolling.py` already labels
  this class of failure `blowup`; Wave 6's runner does the same so it is not
  confused with a plumbing error. The adapter is outside the runner's ownership
  and was left untouched.
- **`tools/run_wave5_matrix.py` cannot be reused for a new ledger.** `ROUND_ID`
  and `LEDGER` are module constants (same note as Wave 5b), so `tools/run_wave6_ml.py`
  is a standalone ML-only runner that copies the Credal record builder and the
  share-ledger cost ladder instead of importing them.
- **The Credal prior must be counted from every ledger on disk**, not from the
  previous wave's round record: 348 + 36 + 28 + 644 + 50 + 690 = **1,796** trial
  rows before Wave 6. A fresh ledger with a stale prior flatters the deflation.
- **Nine assets, all `reject`.** 18 pooled records, every `adjusted_p = 1.0`.
  Two 1h pools clear a positive monthly-cluster LCB Sharpe (SOL +0.287,
  AVAX +0.105) and still fail Credal; every 4h LCB is below -0.95. Widening the
  training set from four to nine assets changed no verdict.
