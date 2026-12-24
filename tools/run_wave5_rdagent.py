#!/usr/bin/env python3
"""Wave-5 RD-Agent rolling factor mining on pre-holdout Bybit governed data.

For every symbol it

1. derives a per-run scenario config from ``rdagent/config/scenario.json``
   (per-symbol factor data folder, explicit ``holdout_start``),
2. runs ``rdagent/run_loop.sh`` for N iterations into
   ``reports/wave5/rdagent/<stamp>-<symbol>/``,
3. appends **every** attempted factor expression to
   ``spec/trials/wave5_rdagent.jsonl`` (append-only, with running
   ``n_trials`` accounting),
4. hands every round record to the project Credal reviewer
   (``tools/review_round.py``) and writes ``reports/wave5/rdagent/verdicts.json``
   plus ``reports/wave5/rdagent/observation.md``.

Nothing at or after the sealed holdout start is ever read: the scenario's
``end`` is asserted to be strictly before ``holdout_start`` and the bridge
re-checks the loaded bars before every evaluation.

Usage::

    python tools/run_wave5_rdagent.py --symbols BTCUSDT,ETHUSDT --iterations 2
    python tools/run_wave5_rdagent.py --postprocess-only   # re-derive artifacts
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

BASE_CONFIG = REPO / "rdagent" / "config" / "scenario.json"
OUT_ROOT = REPO / "reports" / "wave5" / "rdagent"
LEDGER = REPO / "spec" / "trials" / "wave5_rdagent.jsonl"
HOLDOUT_START = "2025-12-20T00:00:00Z"


# --------------------------------------------------------------------------
# scenario
# --------------------------------------------------------------------------
def build_scenario(symbol: str, run_dir: Path, stamp: str, iterations: int) -> Path:
    cfg = copy.deepcopy(json.loads(BASE_CONFIG.read_text(encoding="utf-8")))
    cfg["symbol"] = symbol
    cfg["holdout_start"] = HOLDOUT_START
    cfg["loop"]["n_iterations"] = iterations
    root = Path("/home/da/.cache/rdagent/wave5") / stamp / symbol
    cfg["factor_data_folder"] = str(root / "factor_data")
    cfg["factor_data_folder_debug"] = str(root / "factor_data_debug")

    if cfg["end"] >= HOLDOUT_START:
        raise SystemExit(f"scenario end {cfg['end']} is not before the holdout {HOLDOUT_START}")
    for key in ("train_end", "valid_end", "test_end"):
        if str(cfg.get(key, "")) >= "2025-12-20":
            raise SystemExit(f"scenario {key}={cfg[key]} reaches into the holdout")

    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "scenario.json"
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
_SECRET_RE = re.compile(r"(?<![A-Za-z0-9])(sk-[A-Za-z0-9_-]{4})[A-Za-z0-9_-]+")


def redact(text: str) -> str:
    """Mask API keys: RD-Agent logs its litellm settings object verbatim."""
    return _SECRET_RE.sub(r"\1***REDACTED***", text)


def run_symbol(symbol: str, scenario: Path, run_dir: Path, iterations: int) -> dict[str, Any]:
    cmd = [
        "bash",
        str(REPO / "rdagent" / "run_loop.sh"),
        "--config",
        str(scenario),
        "--iterations",
        str(iterations),
        "--run-dir",
        str(run_dir),
        "--symbol",
        symbol,
    ]
    started = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    (run_dir / "runner_stdout.log").write_text(redact(proc.stdout or ""), encoding="utf-8")
    (run_dir / "runner_stderr.log").write_text(redact(proc.stderr or ""), encoding="utf-8")
    return {
        "symbol": symbol,
        "run_dir": str(run_dir.relative_to(REPO)),
        "returncode": proc.returncode,
        "seconds": round(time.time() - started, 1),
        "command": " ".join(cmd),
    }


# --------------------------------------------------------------------------
# artifacts
# --------------------------------------------------------------------------
def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def collect_run(run_dir: Path) -> dict[str, Any]:
    records = []
    for path in sorted(run_dir.glob("iteration_*.json")):
        rec = _load(path)
        if isinstance(rec, dict):
            rec["_path"] = str(path.relative_to(REPO))
            records.append(rec)
    ctxs = []
    ctx_dir = run_dir / "_ctx"
    if ctx_dir.exists():
        for path in sorted(ctx_dir.glob("eval_*.json")):
            payload = _load(path)
            if isinstance(payload, dict):
                payload["_path"] = str(path.relative_to(REPO))
                ctxs.append(payload)
    state = _load(run_dir / "state.json")
    # backfill the factor code next to the record (older runs predate
    # loop.write_round_code)
    for rec in records:
        codes = rec.get("implemented_code") or {}
        if not codes:
            continue
        dest = run_dir / "workspaces" / f"iteration_{int(rec.get('iteration', 0)):03d}"
        dest.mkdir(parents=True, exist_ok=True)
        for name, code in codes.items():
            if isinstance(code, str):
                (dest / Path(str(name)).name).write_text(code, encoding="utf-8")
    return {"run_dir": run_dir, "records": records, "ctxs": ctxs, "state": state}


def _ledger_rows() -> list[dict[str, Any]]:
    if not LEDGER.exists():
        return []
    rows = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _existing_trials() -> int:
    return sum(1 for r in _ledger_rows() if r.get("record_type", "trial") == "trial")


def _recorded_sources() -> set[str]:
    return {str(r.get("source")) for r in _ledger_rows() if r.get("source")}


def _trial_rows(
    run: dict[str, Any], symbol: str, stamp: str, start_index: int, seen: set[str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    index = start_index
    for ctx in run["ctxs"]:
        if ctx.get("kind") != "factor" or f"rd-agent:{ctx['_path']}" in seen:
            continue
        tasks = ctx.get("tasks") or []
        by_name = {str(t.get("factor_name")): t for t in tasks}
        rec = ctx.get("record") or {}
        for ev in ctx.get("evaluations") or []:
            label = str(ev.get("label"))
            task = by_name.get(label)
            if task is None and len(tasks) == 1:
                task = tasks[0]
            metrics = ev.get("metrics") or {}
            perf = (ev.get("record") or {}).get("performance") or {}
            index += 1
            rows.append(
                {
                    "record_type": "trial",
                    "trial_id": f"w5-rdagent-{index:04d}",
                    "ts": ctx.get("created_at"),
                    "round_id": f"w5-rdagent-{stamp}-{symbol.lower()}",
                    "symbol": symbol,
                    "source": f"rd-agent:{ctx['_path']}",
                    "factor_label": label,
                    "factor_name": (task or {}).get("factor_name"),
                    "formula": (task or {}).get("factor_formulation"),
                    "description": (task or {}).get("factor_description"),
                    "hypothesis": (ctx.get("hypothesis") or {}).get("hypothesis"),
                    "window": {
                        "is": (ev.get("record") or {}).get("is_period"),
                        "oos": (ev.get("record") or {}).get("oos_period"),
                        "holdout_start": HOLDOUT_START,
                    },
                    "train_sharpe": perf.get("sharpe_is_annual"),
                    "train_net_sharpe": perf.get("sharpe_is_annual"),
                    "oos_net_sharpe": perf.get("sharpe_oos_annual"),
                    "gross_sharpe": perf.get("gross_sharpe_annual"),
                    "turnover_per_bar": perf.get("turnover_per_bar"),
                    "ic": metrics.get("IC"),
                    "ic_rank": metrics.get("IC_rank"),
                    "ic_oos": metrics.get("IC_oos"),
                    "cost_sensitivity": perf.get("cost_sensitivity"),
                    "selected_in_round": label == str(rec.get("label")),
                    "promoted": False,
                    "pass_filters": False,
                    "n_trials": index,
                }
            )
    return rows


def append_trials(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# --------------------------------------------------------------------------
# credal
# --------------------------------------------------------------------------
def review(records: list[dict[str, Any]], out_json: Path, out_md: Path) -> int:
    if not records:
        return 0
    cmd = [sys.executable, str(REPO / "tools" / "review_round.py")]
    for rec in records:
        cmd += ["--input", str(REPO / rec["_path"])]
    cmd += ["--out", str(out_json), "--report", str(out_md)]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if proc.returncode not in (0, 3, 4):
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
    return proc.returncode


# --------------------------------------------------------------------------
# observation
# --------------------------------------------------------------------------
def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def write_observation(
    path: Path,
    runs: list[dict[str, Any]],
    verdicts: dict[str, Any] | None,
    trials: list[dict[str, Any]],
    blockers: list[str],
) -> None:
    lines: list[str] = []
    lines.append("# Wave 5 — RD-Agent factor mining on pre-holdout Bybit 1h")
    lines.append("")
    lines.append(f"Holdout sealed at `{HOLDOUT_START}`; every scenario window ends at or before "
                 "`2025-12-19T23:00:00Z`, and the bridge re-asserts the last bar timestamp "
                 "before each evaluation.")
    lines.append("")
    if blockers:
        lines.append("## Blockers")
        lines.append("")
        for b in blockers:
            lines.append(f"- {b}")
        lines.append("")

    lines.append("## Runs")
    lines.append("")
    lines.append("| run | symbol | rc | iterations | records |")
    lines.append("|---|---|---|---|---|")
    for run in runs:
        meta = run["meta"]
        lines.append(
            f"| `{meta['run_dir']}` | {meta['symbol']} | {meta['returncode']} | "
            f"{meta.get('iterations', '?')} | {len(run['records'])} |"
        )
    lines.append("")

    lines.append("## Incumbent at round 0 (the ported yukaCTA model, same harness)")
    lines.append("")
    lines.append("| run | label | OOS net Sharpe | gross Sharpe | turnover/bar |")
    lines.append("|---|---|---|---|---|")
    for run in runs:
        base = (run.get("state") or {}).get("baseline") or {}
        metrics = base.get("metrics") or {}
        if not metrics:
            continue
        lines.append(
            f"| `{run['meta']['run_dir']}` | {base.get('label')} | "
            f"{_fmt(metrics.get('1h.net.sharpe'))} | {_fmt(metrics.get('1h.gross.sharpe'))} | "
            f"{_fmt(metrics.get('1h.turnover_per_bar'), 4)} |"
        )
    lines.append("")

    lines.append("## Round records")
    lines.append("")
    lines.append(
        "| round | symbol | IC | IS net Sharpe | OOS net Sharpe | turnover/bar | "
        "incumbent round | beats incumbent | record |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        for rec in run["records"]:
            perf = rec.get("performance", {})
            metrics = rec.get("metrics", {})
            inc = rec.get("incumbent_iteration")
            lines.append(
                f"| {rec.get('round_id')} | {','.join(rec.get('data', {}).get('symbols', []))} | "
                f"{_fmt(metrics.get('IC'), 4)} | {_fmt(perf.get('sharpe_is_annual'))} | "
                f"{_fmt(perf.get('sharpe_oos_annual'))} | {_fmt(perf.get('turnover_per_bar'), 4)} | "
                f"{'none' if inc is None else inc} | "
                f"{rec.get('improved_incumbent')} | `{rec['_path']}` |"
            )
    lines.append("")

    unseeded = [
        run["meta"]["run_dir"] for run in runs if not (run.get("state") or {}).get("baseline")
    ]
    if unseeded:
        lines.append("## Notes")
        lines.append("")
        lines.append(
            "Runs without a round-0 incumbent in `state.json` predate the "
            "`seed_incumbent` fix in `rdagent/src/yuka_rdagent/loop.py`; their "
            "round-1 `improved_incumbent` is vacuously true (there was no "
            "incumbent to beat). They are kept for visibility: "
            + ", ".join(f"`{d}`" for d in unseeded)
            + "."
        )
        lines.append("")

    lines.append("## Cost sensitivity (OOS net Sharpe at multiples of the 5bp fee + 2bp slippage)")
    lines.append("")
    lines.append("| round | 0.5x | 1x | 1.5x | 2x | 3x |")
    lines.append("|---|---|---|---|---|---|")
    for run in runs:
        for rec in run["records"]:
            ladder = rec.get("performance", {}).get("cost_sensitivity", []) or []
            cells = {str(c.get("cost_multiple")): c.get("net_sharpe") for c in ladder}
            lines.append(
                "| " + rec.get("round_id", "?") + " | "
                + " | ".join(_fmt(cells.get(k)) for k in ("0.5", "1.0", "1.5", "2.0", "3.0"))
                + " |"
            )
    lines.append("")

    lines.append("## Credal verdicts")
    lines.append("")
    if verdicts:
        items = verdicts.get("verdicts") if isinstance(verdicts, dict) else [verdicts]
        lines.append("| record | verdict | point Sharpe | credal lower | blocking |")
        lines.append("|---|---|---|---|---|")
        for v in items or []:
            prov = v.get("provenance", {})
            lines.append(
                f"| `{prov.get('record_path')}` | **{v.get('verdict')}** | "
                f"{_fmt(v.get('point_sharpe'))} | {_fmt(v.get('credal_sharpe_lower'))} | "
                f"{len(v.get('blocking_reasons') or [])} |"
            )
    else:
        lines.append("_no round record reached the reviewer_")
    lines.append("")

    lines.append("## Trials")
    lines.append("")
    ledger = [r for r in _ledger_rows() if r.get("record_type", "trial") == "trial"]
    lines.append(f"Appended {len(trials)} trial rows in this invocation to "
                 f"`{LEDGER.relative_to(REPO)}` (ledger now holds {len(ledger)} trial rows).")
    lines.append("")
    if ledger:
        lines.append("| trial | symbol | factor | formula | IS Sharpe | OOS Sharpe | selected |")
        lines.append("|---|---|---|---|---|---|---|")
        for t in ledger:
            lines.append(
                f"| {t['trial_id']} | {t['symbol']} | {t['factor_label']} | "
                f"`{str(t.get('formula'))[:90]}` | {_fmt(t.get('train_net_sharpe'))} | "
                f"{_fmt(t.get('oos_net_sharpe'))} | {t.get('selected_in_round')} |"
            )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT")
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--postprocess-only", action="store_true")
    ap.add_argument("--run-dirs", default="", help="comma separated run dirs for --postprocess-only")
    args = ap.parse_args(argv)

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    metas: list[dict[str, Any]] = []
    run_dirs: list[Path] = []
    blockers: list[str] = []

    if args.postprocess_only:
        run_dirs = [Path(p).resolve() for p in args.run_dirs.split(",") if p.strip()]
        for d in run_dirs:
            metas.append({"symbol": "?", "run_dir": str(d.relative_to(REPO)), "returncode": 0})
    else:
        for symbol in symbols:
            run_dir = OUT_ROOT / f"{args.stamp}-{symbol.lower()}"
            scenario = build_scenario(symbol, run_dir, args.stamp, args.iterations)
            meta = run_symbol(symbol, scenario, run_dir, args.iterations)
            meta["iterations"] = args.iterations
            metas.append(meta)
            run_dirs.append(run_dir)
            if meta["returncode"] != 0:
                blockers.append(
                    f"{symbol}: run_loop.sh exited {meta['returncode']} "
                    f"(see `{meta['run_dir']}/driver.log`, `runner_stderr.log`)"
                )

    runs = []
    for meta, run_dir in zip(metas, run_dirs):
        collected = collect_run(run_dir)
        collected["meta"] = meta
        if meta["symbol"] == "?" and collected["records"]:
            symbols = collected["records"][0].get("data", {}).get("symbols") or []
            meta["symbol"] = symbols[0] if symbols else "?"
        meta.setdefault("iterations", len(collected["records"]))
        runs.append(collected)
        if not collected["records"]:
            blockers.append(f"{meta['run_dir']}: no iteration record was written")

    trials: list[dict[str, Any]] = []
    index = _existing_trials()
    seen = _recorded_sources()
    for run in runs:
        symbol = run["meta"]["symbol"]
        if symbol == "?":
            symbol = (run["records"][0].get("data", {}).get("symbols") or ["?"])[0] if run["records"] else "?"
        rows = _trial_rows(run, symbol, args.stamp, index, seen)
        index += len(rows)
        trials.extend(rows)
    append_trials(trials)

    all_records = [rec for run in runs for rec in run["records"]]
    verdicts_path = OUT_ROOT / "verdicts.json"
    report_path = OUT_ROOT / "verdicts.md"
    rc = review(all_records, verdicts_path, report_path)
    verdicts = _load(verdicts_path)

    write_observation(OUT_ROOT / "observation.md", runs, verdicts, trials, blockers)

    print(json.dumps(
        {
            "runs": metas,
            "records": len(all_records),
            "trials_appended": len(trials),
            "review_rc": rc,
            "verdicts": str(verdicts_path.relative_to(REPO)),
            "observation": str((OUT_ROOT / 'observation.md').relative_to(REPO)),
            "blockers": blockers,
        },
        indent=1,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
