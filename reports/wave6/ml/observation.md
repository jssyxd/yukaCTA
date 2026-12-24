# Wave 6 — nine-asset pre-holdout Kaggle LightGBM + Nautilus rolling backtest

Worker `w6-ml`, 2026-12-24. Everything here is **pre-holdout only**; the sealed
holdout `2025-12-20T00:00:00Z` was never read, and no promotion is claimed.

## What closed the Wave 5 gap

Wave 5 trained the Kaggle LightGBM student on four assets (BTC/ETH/BNB/SOL).
Wave 6 trains the same frozen feature/label schema on all **nine** governed
assets and replays every symbol x fold test window through Nautilus.

| item | 1h | 4h |
|---|---:|---:|
| symbols | 9 | 9 |
| bars per symbol (common intersection) | 35,019 | 8,754 |
| dataset rows | 315,171 | 78,786 |
| folds (reused from `reports/wave5/folds_<tf>.json`) | 12 | 9 |
| fold test windows ending before holdout | 12/12 | 9/9 |
| last test end (UTC) | 2025-12-19T18:00:00Z | 2025-12-19T08:00:00Z |
| Kaggle kernel status | COMPLETE (v1) | COMPLETE (v1) |
| backtest slices (symbol x fold) | 108 | 81 |
| slices ok / reconciled | 105 / 105 | 76 / 76 |
| slices `blowup` (account equity <= 0) | 3 | 5 |
| pooled round records + Credal verdicts | 9 | 9 |

Kaggle artefacts: dataset `opclown1/yukacta-wave6-9assets-{1h,4h}-trainval`,
kernel `opclown1/yukacta-wave6-9assets-{1h,4h}-train`, label `ret_h24`,
D1 sample weight (half-life 180 d, floor 0.25, anchored at `val_start`).
`reports/wave6/ml/kaggle/run_summary.json` carries the per-fold metrics.

## Data alignment (no symbol dropped)

`tools/build_wave6_9asset_dataset.py` cuts every symbol's governed bars to
`[folds[0].train_start_ts, holdout_start)` and takes the **common intersection
of bar timestamps across the nine symbols**. All nine symbols have identical
pre-holdout indexes, so the intersection dropped **0 bars** for every symbol
(`reports/wave6/ml/data_alignment_{1h,4h}.json`).

The window starts at the Wave 5 fold-0 training start
(`2021-12-21T21:00:00Z` on 1h, `2021-12-22T00:00:00Z` on 4h), **not** at the
governed lake's first bar (`2021-12-21T00:00:00Z` close, i.e. 21 extra 1h bars
and 6 extra 4h bars per symbol). Those leading bars sit outside every fold
block, so excluding them keeps the Wave 5 fold geometry bar-for-bar identical:
the intersection length equals the fold artifact's `n_bars_pre_holdout`
(35,019 / 8,754) and the builder hard-fails if it ever does not. The window
ends at the last close strictly before the holdout
(`2025-12-19T23:00:00Z` on 1h, `2025-12-19T20:00:00Z` on 4h); the bar that
closes exactly at the holdout start is excluded, as in Wave 5.

Source: `data/wave5/governed` + `data/wave5/aux` (funding / OI side files).

## Results

Pooled per symbol, Nautilus net Sharpe, monthly-cluster bootstrap 95% LCB,
Credal review with `n_trials = 1,796 prior + 207 Wave 6 rows`. Full table:
`reports/wave6/ml/rounds/verdicts.md`; per-slice table:
`reports/wave6/ml/stage_table.csv`.

* **All 18 pooled records are `reject`** with `adjusted_p = 1.0`. Nothing is
  promotable.
* 1h pooled point Sharpes are mildly positive (BTC +0.149, ETH +0.145,
  BNB +0.686, SOL +1.275, XRP +0.219, DOGE +0.244, ADA -0.018, LINK +0.920,
  AVAX +1.003) but only two LCB Sharpes clear zero (SOL +0.287, AVAX +0.105),
  and both still fail Credal.
* 4h pooled point Sharpes are negative for 8 of 9 symbols (XRP +0.292) with
  every LCB Sharpe below -0.95.
* Versus the Wave 5 four-asset model on the same folds (pooled point Sharpe):
  1h BTC 0.574 -> 0.149, ETH -0.476 -> 0.145, BNB 0.454 -> 0.686,
  SOL 1.018 -> 1.275; 4h BTC -0.994 -> -1.205, ETH -1.613 -> -0.803,
  BNB -0.513 -> -0.583, SOL 0.078 -> -0.227. Widening the training set to
  nine assets did not turn the student positive at 4h and did not change any
  verdict.

## Errors and caveats (all visible in the artefacts)

1. **8 slices blow up** (`status: blowup`, error `equity must stay positive
   (compounding account)`): 1h `fold_04` for SOL/LINK/AVAX, 4h `fold_03` for
   SOL/ADA/LINK/AVAX, and 4h `fold_01` for SOL. They are rows in
   `stage_table.csv`, never dropped folds, and they are counted in
   `run_meta.json` (`n_errors`, `n_blowups`).
   Diagnosis (AVAXUSDT / 1h / fold_04, reproduced locally): the model is short
   for the whole window while AVAX runs 8.895 -> 24.105 (+171 %). The Nautilus
   adapter holds a **fixed base quantity** that never rebalances, so the loss
   exceeds equity and net equity goes negative, which `compute_metrics` refuses
   to compound. The legacy reference engine on the same window ends at -68.5 %
   with minimum equity 0.278 because it rebalances to a fraction of equity each
   bar. So these are real economic blowups of a one-sided signal plus an engine
   divergence, not a plumbing failure. The adapter lives outside this worker's
   ownership and was not modified.
2. **The ML-direct signal degenerates to buy-and-hold in ~44 % of blocks.**
   47 of 108 (1h) and 38 of 81 (4h) symbol-fold prediction blocks have a single
   prediction sign, and 37/105 (1h) and 27/76 (4h) ok slices have
   `signal_change_rate == 0`. Median trades per slice are 5 (1h) and 2.5 (4h).
   Read the pooled Sharpes as "mostly passive exposure to the asset", not as an
   active strategy.
3. **Cost ladder is nearly flat** because turnover is tiny (1h median
   `avg_turnover` far below the 4-asset rule strategies); the ladder columns
   `cost_0.5 … cost_3` and `cost_gross` are in the stage table.
4. **`n_trials` prior is 1,796**, counted from every existing ledger
   (`w2-btc` 348, `wave3_4h` 36, `wave4_4h` 28, `wave5_matrix` 644,
   `wave5_rdagent` 50, `wave5b_matrix` 690). Wave 5 ledgers were not modified;
   Wave 6 wrote the new `spec/trials/wave6_ml.jsonl` (207 trial rows: 189
   slices + 18 pooled).
5. The 4h pooled record for SOL/ADA/LINK/AVAX covers 8 or 7 of 9 folds because
   of the blowups above; the pool is built only from folds that reconciled.
6. Wave 6 bars come from `data/wave5/governed`, while the Wave 5 four-asset ML
   run used the default external lake. The 4h/1h comparison against Wave 5
   above therefore mixes a model change with a data-source change.

## Commands (exact)

```bash
/home/da/.venv/bin/python tools/build_wave6_9asset_dataset.py --timeframe 4h
/home/da/.venv/bin/python tools/build_wave6_9asset_dataset.py --timeframe 1h
/home/da/.venv/bin/python kaggle/wave6_9assets/1h/kernel/train.py --dry-run \
  --dataset-dir kaggle/wave6_9assets/1h/dataset --output-dir /tmp/wave6_dry_1h
/home/da/.venv/bin/python kaggle/wave6_9assets/4h/kernel/train.py --dry-run \
  --dataset-dir kaggle/wave6_9assets/4h/dataset --output-dir /tmp/wave6_dry_4h
env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/wave6_9assets/4h/dataset
env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/wave6_9assets/1h/dataset
env -u KAGGLE_API_TOKEN kaggle kernels push -p kaggle/wave6_9assets/4h/kernel
env -u KAGGLE_API_TOKEN kaggle kernels push -p kaggle/wave6_9assets/1h/kernel
env -u KAGGLE_API_TOKEN kaggle kernels status opclown1/yukacta-wave6-9assets-{1h,4h}-train
env -u KAGGLE_API_TOKEN kaggle kernels output opclown1/yukacta-wave6-9assets-{1h,4h}-train \
  -p reports/wave6/ml/kaggle/{1h,4h}
# smoke test (one symbol, one fold, no ledger writes)
/home/da/.venv/bin/python tools/run_wave6_ml.py --timeframe 1h --symbols BTCUSDT \
  --limit-folds 1 --no-ledger --out-dir /tmp/wave6_smoke/1h --records-dir /tmp/wave6_smoke/rounds
/home/da/.venv/bin/python tools/run_wave6_ml.py --timeframe 4h --symbols AVAXUSDT \
  --limit-folds 2 --no-ledger --out-dir /tmp/wave6_smoke/4h --records-dir /tmp/wave6_smoke/rounds
# full runs
/home/da/.venv/bin/python tools/run_wave6_ml.py --timeframe 4h   # log: reports/wave6/ml/run_4h.log
/home/da/.venv/bin/python tools/run_wave6_ml.py --timeframe 1h   # log: reports/wave6/ml/run_1h.log
/home/da/.venv/bin/python tools/run_wave6_ml.py --merge-outputs
```

Kaggle CLI transcript: `reports/wave6/ml/kaggle/kaggle_cli.log`.
Secret scan: `python tools/check_no_secrets.py` -> `SECRET SCAN PASS: 977
candidate files, 0 findings` (fresh scan after Wave 6; 924 was the earlier
count during this worker's run).

## Independent review corrections (2026-12-24)

- **N_eff undercount (P1):** Wave 6 priority and ML ran concurrently; each
  used prior=1,796 without the other. After both waves the global ledger has
  **4,343** trial rows (1,796 prior + 2,340 priority + 207 ML), not 2,003 /
  1,886. The reported DSR/S_worst are therefore mildly optimistic on search
  size; all 18 pooled ML records remain `reject` at adjusted p=1.0. Compute
  the prior dynamically over all `spec/trials/*.jsonl` before future promotion
  review.
- **Pooled ML excludes blowup folds (P1):** the 8 blowup slices are visible
  as `status=blowup` rows and are excluded from pooled Sharpe/LCB (survivor
  bias). The pooled summary CSV predates this note and did not initially carry
  `n_folds_ok`/`n_blowups` columns; the observation caveats list the affected
  symbols/folds. A future rerun should add those columns to the CSV.
- **Signal degeneracy:** a large fraction of sign blocks are one-sided
  (buy-and-hold-like); do not read pooled point Sharpe as an active alpha.
- **Not promoted:** no record passed Credal; the held-out period remains
  sealed.
