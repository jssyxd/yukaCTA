# Wave 3 Kaggle templates

Templates only. No dataset or kernel has been created or uploaded from this
directory. The owner is `opclown1` (verified by W1 preflight), not the legacy
`kaggle.json` username.

## Files

- `trainval_dataset/dataset-metadata.json`: private dataset metadata for the
  physical train/val artifact (sealed holdout excluded; holdout parquet is
  never placed in this directory).
- `kernel/kernel-metadata.json`: private script kernel metadata with
  `enable_internet: false` and `code_file: train.py`.
- `kernel/train.py`: self-contained kernel entry point. It verifies dataset
  hash/schema/holdout boundary and fold gaps before fitting. `--dry-run`
  validates and exits before any LightGBM fit.

## Local dry run (no network, no upload, no fit)

```bash
python tools/kaggle_run.py --dry-run
```

## Smoke-test commands (documented, NOT RUN in W2)

Always strip the stale environment token so `~/.kaggle/access_token` is used:

```bash
env -u KAGGLE_API_TOKEN kaggle datasets list --mine --page-size 200
env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/trainval_dataset -t -r zip
env -u KAGGLE_API_TOKEN kaggle kernels push -p kaggle/kernel
env -u KAGGLE_API_TOKEN kaggle kernels status opclown1/yukacta-wave3-train
env -u KAGGLE_API_TOKEN kaggle kernels logs opclown1/yukacta-wave3-train
env -u KAGGLE_API_TOKEN kaggle kernels output opclown1/yukacta-wave3-train -p /tmp/yukacta_kaggle_out
```

Subsequent dataset refreshes use `kaggle datasets version -p
kaggle/trainval_dataset -t -r zip -m "<change note>"`. Never place tokens in
metadata, kernel code, or the repo.
