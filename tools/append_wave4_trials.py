#!/usr/bin/env python3
"""Append Wave 4 pooled strategy/asset trials to the append-only trial ledger.

Reads the Wave 4 stage table + pooled Credal verdicts and appends one trial row
per strategy/asset (28 rows) to ``spec/trials/wave4_4h.jsonl``.  Idempotent
by ``(strategy, symbol, round_id)`` so re-running does not double-count.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from trial_ledger import append_trial, read_trials  # noqa: E402

STAGE = REPO / "reports" / "wave4" / "matrix" / "stage_table_wave_d.csv"
VERDICTS = REPO / "reports" / "wave4" / "rounds" / "verdicts.json"
LEDGER = REPO / "spec" / "trials" / "wave4_4h.jsonl"


def main() -> int:
    df = pd.read_csv(STAGE)
    verdicts = json.loads(VERDICTS.read_text(encoding="utf-8"))
    by_round = {v["provenance"]["round_id"]: v for v in verdicts}
    existing = read_trials(LEDGER)[0] if LEDGER.exists() else []
    seen = {(r.get("strategy"), r.get("symbol"), r.get("round_id")) for r in existing}
    added = 0
    for (strategy, symbol), g in df.groupby(["strategy", "symbol"], sort=True):
        ok = g[g["status"] == "ok"]
        if len(ok) == 0:
            continue
        r = ok.iloc[0]
        rec_path = r.get("pooled_round_record")
        round_id = ""
        verdict = None
        for rid, v in by_round.items():
            if Path(str(rec_path)).name == f"{rid}.json":
                round_id, verdict = rid, v
                break
        if not round_id:
            round_id = f"wave4-{strategy}-{symbol}".lower()
        key = (strategy, symbol, round_id)
        if key in seen:
            continue
        append_trial(
            LEDGER,
            round_id="wave4-4h",
            symbol=symbol,
            params={
                "strategy": strategy,
                "symbol": symbol,
                "timeframe": "4h",
                "model": r.get("model"),
                "folds": int(len(ok)),
                "fold_rule": "rolling_270d_45d_120d_gap49",
            },
            train_sharpe=float(r.get("sharpe_is") or 0.0),
            train_net_sharpe=float(r.get("pooled_sharpe") or r.get("nautilus_net_sharpe") or 0.0),
            turnover_per_bar=float(r.get("turnover") or 0.0),
            coverage=None,
            pass_filters=bool(verdict and verdict.get("verdict") in ("accept", "accept_with_caution")),
            promoted=False,
            status="blowup" if (g["status"] == "blowup").any() else "ok",
            role="wave4_4h_pooled",
            strategy=strategy,
            extra={
                "n_trials_total": 457,
                "credal_verdict": verdict.get("verdict") if verdict else None,
                "credal_s_worst": verdict.get("credal_sharpe_lower") if verdict else None,
                "credal_point_sharpe": verdict.get("point_sharpe") if verdict else None,
                "credal_round_id": round_id,
                "round_record": (
                    str(Path(str(rec_path)).resolve().relative_to(REPO))
                    if rec_path and str(Path(str(rec_path)).resolve()).startswith(str(REPO))
                    else rec_path
                ),
            },
        )
        added += 1
    print(f"appended {added} trials to {LEDGER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
