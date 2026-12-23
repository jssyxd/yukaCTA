"""Build the RD-Agent *factor data folder* from our crypto dataset.

RD-Agent's qlib factor scenario expects a folder that contains

* ``daily_pv.h5`` — a pandas DataFrame with a ``(datetime, instrument)``
  MultiIndex and ``$``-prefixed columns (this is qlib's ``D.features`` layout),
* ``README.md``  — free text that is shown to the LLM as the data description.

The stock RD-Agent code generates that folder *inside a qlib docker container*
(``rdagent/scenarios/qlib/experiment/utils.py::generate_data_folder_from_qlib``),
which needs the qlib binary dataset and a multi-GB image.  We replace that with
a local builder that uses **our** dataset and **our** ported feature template:

* raw bars → ``$open $high $low $close $volume $factor``
* the ported 60 features ``F0..F59`` → ``$F0..$F59`` (pre-computed, TDX-faithful)

so that a factor proposed by the LLM can be written directly as pandas code
over these columns, and can combine the ported feature prior with new
expressions on the same 60-minute bars.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import ensure_repo_on_path

ensure_repo_on_path()


def load_bars_and_features(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load bars and compute the ported F0..F59 feature template."""
    from yuka.data import load_governed_bars
    from yuka.features import compute_features

    bars = load_governed_bars(
        cfg["symbol"],
        cfg.get("timeframe", "1h"),
        start=cfg.get("start"),
        end=cfg.get("end"),
        lake_dir=cfg.get("lake_dir"),
        aux_dir=cfg.get("aux_dir"),
    )
    feats = compute_features(bars, cfg.get("feature_cfg"))
    return bars, feats


def build_factor_frame(bars: pd.DataFrame, feats: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Assemble the qlib-shaped ``daily_pv`` frame."""
    df = pd.DataFrame(index=bars.index)
    for col in ("open", "high", "low", "close", "volume"):
        df[f"${col}"] = bars[col].to_numpy()
    # qlib's "$factor" is the adjustment factor; for crypto there is none, so we
    # expose the raw close under that name as well (qlib's convention: the
    # *adjusted* close).
    df["$factor"] = bars["close"].to_numpy()

    feature_cols = []
    for i in range(60):
        key = f"f{i}"
        if key not in feats.columns:
            continue
        df[f"$F{i}"] = pd.to_numeric(feats[key], errors="coerce").to_numpy()
        feature_cols.append(f"$F{i}")

    # HDF5 cannot store a tz-aware MultiIndex level (pandas raises
    # "Saving a MultiIndex with an extension dtype is not supported"), and
    # qlib's own `daily_pv_all.h5` uses naive timestamps.  We store naive UTC
    # and re-attach the timezone when the values are read back.
    naive = pd.DatetimeIndex(bars.index)
    if naive.tz is not None:
        naive = naive.tz_convert("UTC").tz_localize(None)
    df.index = pd.MultiIndex.from_arrays(
        [naive, [symbol] * len(bars.index)], names=["datetime", "instrument"]
    )
    df.attrs["feature_columns"] = feature_cols
    return df


README_TEMPLATE = """# Factor source data (yukaCTA crypto port)

`daily_pv.h5` holds the **{symbol}** {timeframe} bars (UTC, bar-close timestamps)
plus the **ported yukaCTA feature template**.

* index: `(datetime, instrument)` MultiIndex — same shape as qlib's `D.features`
* columns:
  * `$open $high $low $close $volume $factor` — raw {timeframe} bars
    (`$factor` is the raw close; crypto has no adjustment factor)
  * `$F0 .. $F59` — the **ported yukaCTA features**, already computed on the
    same {timeframe} bars with TDX-faithful semantics (`src/yuka/features.py`).
    They are the *feature prior* of this project: a new factor is expected to
    combine them with new expressions on the same bars.

## How to write a factor

Read the frame, compute the factor, and write it back to `result.h5`
(a pandas DataFrame with the same `(datetime, instrument)` MultiIndex and a
single column named after the factor):

```python
import pandas as pd
from yuka_rdagent.factor_io import save_result

df = pd.read_hdf("daily_pv.h5")
df = df.reset_index().sort_values("datetime").set_index(["datetime", "instrument"])

# example: 12-bar mean-reversion of the ported momentum feature F7
factor = -df["$F7"].rolling(12).mean()
save_result(factor.to_frame("my_factor_meanrev_F7_12"))
```

The datetimes in `daily_pv.h5` are **naive UTC** (pandas cannot store a
tz-aware MultiIndex in HDF5).  `yuka_rdagent.factor_io.save_result` converts
and writes `result.h5` for you -- prefer it over a bare `to_hdf` call.  The
`yuka_rdagent` package is importable in this environment.

## Feature semantics (short)

`$F0..$F6` ATR-normalised momentum (1/2/4/8/16/32/64 bars), `$F7..$F9`
mean reversion (4/16/64), `$F10..$F12` channel position (4/16/64), `$F13`
fast/slow trend, `$F14` acceleration, `$F15..$F27` volatility/oscillator
family, `$F28..$F55` daily-close-derived vol-normalised momentum, efficiency
ratios, open-interest and volume ratios, `$F56` product id (**no crypto
equivalent — kept NaN / marginalised**), `$F57` days-to-delivery analogue
(UTC month end), `$F58/$F59` month-of-year seasonality (sin/cos).

Full table: `spec/crypto_feature_map.md` in the yukaCTA repository.
"""


def write_factor_data_folder(cfg: dict[str, Any]) -> dict[str, Any]:
    """Create the data folder(s) RD-Agent expects.  Returns a summary dict."""
    bars, feats = load_bars_and_features(cfg)
    symbol = cfg["symbol"]
    frame = build_factor_frame(bars, feats, symbol)

    folders = [Path(cfg["factor_data_folder"]), Path(cfg["factor_data_folder_debug"])]
    written = []
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "daily_pv.h5"
        frame.to_hdf(target, key="data", mode="w")
        (folder / "README.md").write_text(
            README_TEMPLATE.format(symbol=symbol, timeframe=cfg.get("timeframe", "1h")),
            encoding="utf-8",
        )
        # RD-Agent's data-folder description only understands .h5 and .md;
        # any stray file makes `get_data_folder_intro()` raise.
        for stale in folder.iterdir():
            if stale.name not in ("daily_pv.h5", "README.md"):
                stale.unlink()
        written.append(str(target))

    summary = {
        "symbol": symbol,
        "timeframe": cfg.get("timeframe", "1h"),
        "n_bars": int(len(frame)),
        "start": str(frame.index.get_level_values("datetime").min()),
        "end": str(frame.index.get_level_values("datetime").max()),
        "columns": list(frame.columns),
        "files": written,
    }
    manifest = Path(cfg["factor_data_folder"]) / "build_summary.json"
    manifest.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


if __name__ == "__main__":  # pragma: no cover - manual helper
    from .config import load_config

    cfg = load_config()
    print(json.dumps(write_factor_data_folder(cfg), indent=1)[:2000])
