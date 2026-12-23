#!/usr/bin/env python3
"""Produce a qlib signal file from the ported yukaCTA model (or from any other model).

The port lives in ``src/yuka/signal_builder.py`` (owned by the ``features`` worker).
This adapter only *reads* it and writes a signal file in the format
``qlib_workflow/run_workflow.py`` expects::

    datetime,symbol,side,conf

``side`` is the published side in {-1, 0, +1} (the port already applies the
``REF(x, 1)`` publication lag, i.e. the side published on bar ``t`` is the
model's side from bar ``t-1``), ``conf`` is the confidence in (0, 1].

It can also emit a *baseline* signal (buy-and-hold / flat) so that the qlib
workflow can be exercised without the port.

Usage
-----
    /home/da/.cache/venvs/qlib/bin/python qlib_workflow/make_port_signal.py \
        --symbol BTCUSDT --pid-mode marginalize \
        --out qlib_workflow/signals/port_btcusdt_marginalize.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def load_bars(data_dir: Path, symbol: str) -> pd.DataFrame:
    """Read the cached bars, dropping the bar that has not closed yet.

    The parquet on disk can carry one still-forming bar (its close time is in
    the future).  It must not reach a signal: the model would be trading on a
    price the market has not printed yet.  ``src/yuka/data.py`` enforces the
    same rule; this copy exists only because the qlib environment pins
    numpy<2 and cannot import the project venv.
    """
    path = data_dir / symbol / "1h.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{path}: expected a DatetimeIndex")
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    # the index is the bar CLOSE time; a close time in the future has not happened yet
    now = pd.Timestamp.utcnow().tz_localize(None)
    df = df[df.index <= now]
    cols = [c for c in ("open", "high", "low", "close", "volume", "oi", "funding") if c in df.columns]
    return df[cols]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--data-dir", default="/home/da/桌面/iflow/yukaCTA/data")
    ap.add_argument("--spec", default=str(REPO / "spec" / "yuka_model.json"))
    ap.add_argument("--pid-mode", default="marginalize", choices=("fixed", "marginalize"))
    ap.add_argument("--pid-value", type=int, default=0)
    ap.add_argument("--mode", default="port", choices=("port", "flat", "buyhold"),
                    help="port: the yukaCTA port; flat: always 0; buyhold: always +1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    bars = load_bars(Path(args.data_dir), args.symbol)
    print(f"[make_port_signal] {args.symbol}: {len(bars)} bars {bars.index[0]} .. {bars.index[-1]}")

    if args.mode == "port":
        sys.path.insert(0, str(REPO / "src"))
        from yuka.signal_builder import build_signal  # noqa: E402

        cfg = {"pid_mode": args.pid_mode}
        if args.pid_mode == "fixed":
            cfg["pid_value"] = args.pid_value
        sig = build_signal(bars, args.spec, cfg)
        side = sig["side"].astype(float)
        conf = sig["conf"].astype(float)
    elif args.mode == "flat":
        side = pd.Series(0.0, index=bars.index)
        conf = pd.Series(0.0, index=bars.index)
    else:
        side = pd.Series(1.0, index=bars.index)
        conf = pd.Series(1.0, index=bars.index)

    out = pd.DataFrame(
        {
            "datetime": side.index,
            "symbol": args.symbol,
            "side": side.to_numpy(),
            "conf": conf.to_numpy(),
        }
    ).reset_index(drop=True)
    out = out[out["side"] != 0.0]
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    nz = int((out["side"] != 0).sum())
    print(f"[make_port_signal] wrote {len(out)} rows ({nz} non-zero sides) -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
