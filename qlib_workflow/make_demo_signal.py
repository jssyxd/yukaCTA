#!/usr/bin/env python3
"""Generate reproducible round signals (demo / smoke-test signal source).

The real signal comes from the yukaCTA port (``src/yuka/signal.py``); this script
exists so that the qlib workflow can be exercised end-to-end, and so that two
"optimisation rounds" can be diffed, before that port exists.

It reads prices from the qlib binary dataset and applies a simple time-series
rule:

    side_t = sign( trailing_return(t, lookback) )  if |trailing_return| > threshold
             0                                     otherwise

Usage
-----
    /home/da/.cache/venvs/qlib/bin/python qlib_workflow/make_demo_signal.py \
        --qlib-data ~/.qlib/qlib_data/crypto_1h \
        --symbol BTCUSDT --lookback 24 --threshold 0.002 \
        --out qlib_workflow/signals/round0.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FREQ = "60min"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qlib-data", default=os.path.expanduser("~/.qlib/qlib_data/crypto_1h"))
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--lookback", type=int, default=24)
    ap.add_argument("--threshold", type=float, default=0.002)
    ap.add_argument("--flip", action="store_true", help="invert the rule (a deliberately bad round)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the confidence")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import qlib
    from qlib.data import D

    qlib.init(provider_uri=str(Path(args.qlib_data).expanduser()), region="us",
               expression_cache=None, dataset_cache=None)

    px = D.features([args.symbol], ["$close"], freq=FREQ).reset_index()
    px["datetime"] = pd.to_datetime(px["datetime"])
    close = px.set_index("datetime")["$close"].astype(float).sort_index()
    ret = close.pct_change(args.lookback)
    side = np.where(ret.abs() > args.threshold, np.sign(ret), 0.0)
    if args.flip:
        side = -side
    conf = np.clip(ret.abs() / max(args.threshold * 4, 1e-12), 0.0, 1.0) * args.scale

    out = pd.DataFrame(
        {
            "datetime": close.index,
            "symbol": args.symbol,
            "side": side,
            "conf": conf,
        }
    ).reset_index(drop=True)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    print(f"[make_demo_signal] {len(out)} rows -> {p}  (side!=0: {int((out['side'] != 0).sum())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
