"""Governed-lake dataset assembly with physical holdout exclusion.

Every timestamp is interpreted as a UTC **bar close** on a half-open interval
``[start, end)``.  The sealed holdout ``[holdout_start, holdout_end)`` is
excluded physically from the train/val artifact and stored in a separate
holdout artifact.  A row's membership is decided by its timestamp, never by
row position, and a legacy ``data/`` provenance is rejected outright.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from yuka.data import (
    DEFAULT_DATA_DIR,
    GOVERNED_COLUMNS,
    load_governed_bars,
)

from .rule import REPO, SelectionRule, load_rule

DEFAULT_MANIFEST_PATH = REPO / "spec" / "wave3" / "dataset_manifest.json"
EXPECTED_SOURCE = "bybit_v5_linear_governed_lake"
EXPECTED_EXCHANGE = "Bybit"
EXPECTED_CATEGORY = "linear"
ALLOWED_LAKE_COLUMNS = [
    "timestamp",
    "datetime",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
]
DATASET_SCHEMA_VERSION = "yuka.wave3.dataset/1"


def _to_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("timestamp cannot be NaT")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _ensure_utc_index(obj: pd.DataFrame | pd.Series) -> None:
    if not isinstance(obj.index, pd.DatetimeIndex):
        raise ValueError("expected a DatetimeIndex indexed by UTC bar close")
    if obj.index.tz is None:
        raise ValueError("bar-close index must be timezone-aware UTC")
    if obj.index.tz_convert("UTC") is None:
        raise ValueError("invalid timezone")
    if obj.index.hasnans:
        raise ValueError("bar-close index contains NaT")


def holdout_bounds(rule: SelectionRule | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    rule = rule or load_rule()
    return (
        pd.Timestamp(rule.holdout_start_utc),
        pd.Timestamp(rule.holdout_end_utc),
    )


def history_bounds(rule: SelectionRule | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    rule = rule or load_rule()
    return (
        pd.Timestamp(rule.history_start_utc),
        pd.Timestamp(rule.holdout_start_utc),
    )


def filter_half_open(df: pd.DataFrame, start, end) -> pd.DataFrame:
    """Rows with ``start <= timestamp < end`` (UTC bar close)."""
    _ensure_utc_index(df)
    lo = _to_utc(start)
    hi = _to_utc(end)
    if not lo < hi:
        raise ValueError(f"invalid half-open interval [{lo}, {hi})")
    idx = df.index.tz_convert("UTC")
    return df.loc[(idx >= lo) & (idx < hi)]


def assert_before_holdout(df: pd.DataFrame, rule: SelectionRule | None = None) -> None:
    """Timestamp assertion: every row close timestamp must be < holdout_start."""
    _ensure_utc_index(df)
    if len(df) == 0:
        return
    holdout_start, _ = holdout_bounds(rule)
    idx = df.index.tz_convert("UTC")
    max_ts = idx.max()
    if max_ts >= holdout_start:
        bad = int((idx >= holdout_start).sum())
        raise ValueError(
            f"holdout leakage: max timestamp {max_ts} >= holdout_start "
            f"{holdout_start} ({bad} row(s))"
        )


def assert_no_holdout(df: pd.DataFrame, rule: SelectionRule | None = None) -> None:
    """Raise if any row timestamp falls inside the half-open holdout."""
    _ensure_utc_index(df)
    if len(df) == 0:
        return
    start, end = holdout_bounds(rule)
    idx = df.index.tz_convert("UTC")
    mask = (idx >= start) & (idx < end)
    if bool(mask.any()):
        raise ValueError(
            f"{int(mask.sum())} row(s) fall inside the sealed holdout "
            f"[{start}, {end})"
        )


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    if not p.exists():
        raise FileNotFoundError(f"dataset manifest not found: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("dataset manifest must be a JSON object")
    validate_manifest_provenance(data)
    return data


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def reject_legacy_path(path: str | Path, *, kind: str = "ohlcv") -> Path:
    """Reject legacy ``data/`` OHLCV (Binance) provenance.

    The only allowed paths under the repo's ``data/`` tree are Bybit funding /
    OI side files in ``data/_raw/bybit_*`` with ``kind="aux"``.
    """
    p = Path(path)
    legacy_root = Path(DEFAULT_DATA_DIR)
    resolved = p.resolve()
    lowered = resolved.name.lower()
    if "binance" in lowered or "okx" in lowered:
        raise ValueError(f"non-Bybit provenance is forbidden: {p}")
    if _is_within(resolved, legacy_root):
        allowed_aux = kind == "aux" and (
            resolved == legacy_root.resolve() / "_raw"
            or (
                resolved.parent.name == "_raw"
                and resolved.name.startswith("bybit_")
            )
        )
        if not allowed_aux:
            raise ValueError(f"legacy data/ provenance is forbidden: {p}")
    return p


def validate_manifest_provenance(manifest: Mapping[str, Any]) -> None:
    if manifest.get("source") != EXPECTED_SOURCE:
        raise ValueError(
            f"unsupported dataset source {manifest.get('source')!r}; "
            f"expected {EXPECTED_SOURCE!r}"
        )
    if manifest.get("exchange") != EXPECTED_EXCHANGE:
        raise ValueError("manifest exchange must be Bybit")
    if manifest.get("category") != EXPECTED_CATEGORY:
        raise ValueError("manifest category must be linear")
    lake_dir = manifest.get("lake_dir")
    if not lake_dir:
        raise ValueError("manifest missing lake_dir")
    reject_legacy_path(Path(lake_dir), kind="ohlcv")
    if "holdout_utc" not in manifest:
        raise ValueError("manifest missing holdout_utc")


def _check_parquet_columns(path: Path) -> None:
    try:
        import pyarrow.parquet as pq

        columns = list(pq.read_schema(path).names)
    except Exception:  # pragma: no cover - pyarrow is installed in this repo
        columns = list(pd.read_parquet(path, columns=[]).columns)
    if columns != ALLOWED_LAKE_COLUMNS:
        raise ValueError(
            f"{path}: governed-lake columns must be exactly {ALLOWED_LAKE_COLUMNS}, "
            f"got {columns}"
        )


def _verify_manifest_entry(
    manifest: Mapping[str, Any],
    symbol: str,
    timeframe: str,
    *,
    lake_dir_override: str | Path | None = None,
    verify_hash: bool = True,
) -> Path:
    validate_manifest_provenance(manifest)
    symbols = manifest.get("symbols")
    if not isinstance(symbols, Mapping) or symbol not in symbols:
        raise ValueError(f"symbol {symbol} missing from dataset manifest")
    sym_entry = symbols[symbol]
    if timeframe not in sym_entry:
        raise ValueError(f"timeframe {timeframe} missing for {symbol} in manifest")
    entry = sym_entry[timeframe]
    if lake_dir_override is not None:
        lake_root = Path(lake_dir_override)
        reject_legacy_path(lake_root, kind="ohlcv")
        path = lake_root / symbol / timeframe / f"{symbol}_{timeframe}.parquet"
    else:
        lake_root = Path(manifest["lake_dir"])
        reject_legacy_path(lake_root, kind="ohlcv")
        path = Path(entry.get("path") or (lake_root / symbol / timeframe / f"{symbol}_{timeframe}.parquet"))
    reject_legacy_path(path, kind="ohlcv")
    if not path.exists():
        raise FileNotFoundError(f"governed lake file not found: {path}")
    _check_parquet_columns(path)
    if verify_hash:
        expected_sha = entry.get("sha256")
        if not expected_sha:
            raise ValueError(f"manifest entry for {symbol}/{timeframe} lacks sha256")
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"sha256 mismatch for {path}: manifest {expected_sha}, actual {actual_sha}"
            )
    if "rows" in entry:
        ts = pd.read_parquet(path, columns=["timestamp"])["timestamp"]
        if len(ts) != int(entry["rows"]):
            raise ValueError(
                f"row count mismatch for {symbol}/{timeframe}: "
                f"manifest {entry['rows']}, actual {len(ts)}"
            )
        if len(ts):
            first_open = pd.to_datetime(int(ts.min()), unit="ms", utc=True)
            last_open = pd.to_datetime(int(ts.max()), unit="ms", utc=True)
            for key, actual in (
                ("first_open_utc", first_open),
                ("last_open_utc", last_open),
            ):
                if key in entry:
                    expected = pd.Timestamp(entry[key])
                    if expected.tzinfo is None:
                        expected = expected.tz_localize("UTC")
                    if actual != expected.tz_convert("UTC"):
                        raise ValueError(
                            f"{key} mismatch for {symbol}/{timeframe}: "
                            f"manifest {expected}, actual {actual}"
                        )
    return path


def verify_manifest(
    manifest: Mapping[str, Any] | None = None,
    *,
    manifest_path: str | Path | None = None,
    symbols: Sequence[str] | None = None,
    timeframes: Sequence[str] = ("1h",),
    lake_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    verify_aux: bool = True,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Verify manifest provenance, file hashes, row counts and UTC bounds."""
    manifest = (
        load_manifest(manifest_path)
        if manifest is None
        else dict(manifest)
    )
    validate_manifest_provenance(manifest)
    root = Path(repo_root) if repo_root is not None else REPO
    chosen_symbols = list(symbols) if symbols is not None else list(manifest["symbols"].keys())
    checked: dict[str, Any] = {}

    for sym in chosen_symbols:
        checked[sym] = {}
        for tf in timeframes:
            path = _verify_manifest_entry(
                manifest,
                sym,
                tf,
                lake_dir_override=lake_dir,
                verify_hash=verify_hash,
            )
            checked[sym][tf] = {"path": str(path), "sha256": sha256_file(path)}

    if verify_aux:
        for sym in chosen_symbols:
            aux = manifest["symbols"][sym].get("aux")
            if not isinstance(aux, Mapping):
                raise ValueError(f"manifest missing aux block for {sym}")
            for kind, entry in aux.items():
                if not isinstance(entry, Mapping) or "path" not in entry:
                    raise ValueError(f"invalid aux entry {sym}/{kind}")
                raw_path = Path(entry["path"])
                path = raw_path if raw_path.is_absolute() else root / raw_path
                reject_legacy_path(path, kind="aux")
                if not path.exists():
                    raise FileNotFoundError(f"aux file not found: {path}")
                if entry.get("sha256") and verify_hash:
                    actual = sha256_file(path)
                    if actual != entry["sha256"]:
                        raise ValueError(
                            f"sha256 mismatch for aux {path}: "
                            f"manifest {entry['sha256']}, actual {actual}"
                        )
                if "rows" in entry:
                    rows = len(pd.read_parquet(path, columns=[]))
                    if rows != int(entry["rows"]):
                        raise ValueError(
                            f"aux row count mismatch for {sym}/{kind}: "
                            f"manifest {entry['rows']}, actual {rows}"
                        )

    return {
        "source": manifest["source"],
        "symbols": chosen_symbols,
        "checked": checked,
        "manifest_hash": canonical_manifest_hash(manifest),
    }


def canonical_manifest_hash(manifest: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(manifest), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verify_loaded_frame(df: pd.DataFrame, symbol: str) -> None:
    if list(df.columns) != list(GOVERNED_COLUMNS):
        raise ValueError(
            f"governed frame columns must be {GOVERNED_COLUMNS}, got {list(df.columns)}"
        )
    _ensure_utc_index(df)
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("governed frame index must be sorted and unique")
    if not (df["symbol"] == symbol).all():
        raise ValueError("governed frame symbol column mismatch")


def load_verified_governed_bars(
    symbol: str,
    timeframe: str = "1h",
    *,
    lake_dir: str | Path | None = None,
    aux_dir: str | Path | None = None,
    manifest: Mapping[str, Any] | None = None,
    manifest_path: str | Path | None = None,
    verify_hash: bool = True,
    repo_root: str | Path | None = None,
) -> pd.DataFrame:
    """Load one symbol through the governed loader after manifest verification."""
    manifest = load_manifest(manifest_path) if manifest is None else dict(manifest)
    root = Path(repo_root) if repo_root is not None else REPO
    path = _verify_manifest_entry(
        manifest,
        symbol,
        timeframe,
        lake_dir_override=lake_dir,
        verify_hash=verify_hash,
    )
    lake_root = Path(lake_dir) if lake_dir is not None else path.parents[2]
    reject_legacy_path(lake_root, kind="ohlcv")

    if aux_dir is None:
        raw_aux = Path(manifest.get("aux_dir", "data/_raw"))
        aux_root = raw_aux if raw_aux.is_absolute() else root / raw_aux
        reject_legacy_path(aux_root, kind="aux")
    else:
        aux_root = Path(aux_dir)

    df = load_governed_bars(
        symbol,
        timeframe=timeframe,
        lake_dir=str(lake_root),
        aux_dir=str(aux_root),
    )
    _verify_loaded_frame(df, symbol)
    return df


def load_history_bars(
    symbol: str,
    *,
    rule: SelectionRule | None = None,
    timeframe: str = "1h",
    **kwargs: Any,
) -> pd.DataFrame:
    """Governed bars strictly inside ``[history_start, holdout_start)``."""
    df = load_verified_governed_bars(symbol, timeframe, **kwargs)
    lo, hi = history_bounds(rule)
    out = filter_half_open(df, lo, hi)
    assert_no_holdout(out, rule)
    assert_before_holdout(out, rule)
    return out


def load_holdout_bars(
    symbol: str,
    *,
    rule: SelectionRule | None = None,
    timeframe: str = "1h",
    **kwargs: Any,
) -> pd.DataFrame:
    """Governed bars strictly inside ``[holdout_start, holdout_end)``."""
    df = load_verified_governed_bars(symbol, timeframe, **kwargs)
    lo, hi = holdout_bounds(rule)
    out = filter_half_open(df, lo, hi)
    if len(out):
        idx = out.index.tz_convert("UTC")
        if not ((idx >= lo).all() and (idx < hi).all()):
            raise ValueError("holdout artifact contains out-of-range timestamps")
    return out


def frames_to_long(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-symbol bar frames into a deterministic long parquet frame."""
    parts: list[pd.DataFrame] = []
    for symbol in sorted(frames):
        df = frames[symbol].copy()
        _ensure_utc_index(df)
        df.index = df.index.tz_convert("UTC")
        if "symbol" not in df.columns:
            df["symbol"] = symbol
        df = df.reset_index()
        if df.columns[0] != "close_time":
            df = df.rename(columns={df.columns[0]: "close_time"})
        df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
        df["symbol"] = df["symbol"].astype(str)
        parts.append(df)
    if not parts:
        raise ValueError("no frames to concatenate")
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["close_time", "symbol"], kind="mergesort").reset_index(drop=True)
    return out


def _frame_bounds(df: pd.DataFrame) -> tuple[str, str]:
    ts = pd.to_datetime(df["close_time"], utc=True)
    if len(ts) == 0:
        raise ValueError("dataset frame is empty")
    return (
        ts.min().isoformat().replace("+00:00", "Z"),
        ts.max().isoformat().replace("+00:00", "Z"),
    )


def write_dataset_artifact(
    frame: pd.DataFrame,
    parquet_path: str | Path,
    meta_path: str | Path,
    *,
    kind: str,
    symbols: Sequence[str] | None = None,
    rule: SelectionRule | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a parquet artifact plus SHA-256 metadata; assert holdout rules.

    ``kind="history"``: every close timestamp must be < holdout_start.
    ``kind="holdout"``: every close timestamp must be inside the half-open
    holdout interval and the artifact is stored separately.
    """
    if kind not in {"history", "holdout"}:
        raise ValueError("kind must be 'history' or 'holdout'")
    if "close_time" not in frame.columns:
        raise ValueError("dataset frame must contain 'close_time'")
    rule = rule or load_rule()
    ts = pd.to_datetime(frame["close_time"], utc=True)
    if ts.isna().any():
        raise ValueError("close_time contains NaT")
    holdout_start, holdout_end = holdout_bounds(rule)
    if kind == "history":
        if len(ts) and ts.max() >= holdout_start:
            raise ValueError(
                f"history artifact contains holdout row: max {ts.max()} >= {holdout_start}"
            )
    else:
        if len(ts) and not ((ts >= holdout_start).all() and (ts < holdout_end).all()):
            raise ValueError(
                f"holdout artifact must lie in [{holdout_start}, {holdout_end})"
            )

    out_p = Path(parquet_path)
    meta_p = Path(meta_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_p, index=False)
    sha = sha256_file(out_p)
    min_ts, max_ts = _frame_bounds(frame)
    meta: dict[str, Any] = {
        "schema": DATASET_SCHEMA_VERSION,
        "kind": kind,
        "rule_hash": rule.hash,
        "holdout_start_utc": rule.holdout_start_utc.isoformat().replace("+00:00", "Z"),
        "holdout_end_utc": rule.holdout_end_utc.isoformat().replace("+00:00", "Z"),
        "history_start_utc": rule.history_start_utc.isoformat().replace("+00:00", "Z"),
        "symbols": sorted({str(s) for s in (symbols or frame.get("symbol", []))}),
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "min_close_utc": min_ts,
        "max_close_utc": max_ts,
        "parquet_file": out_p.name,
        "sha256": sha,
    }
    if extra:
        meta.update(dict(extra))
    with open(meta_p, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return meta


def verify_dataset_artifact(
    parquet_path: str | Path,
    meta_path: str | Path,
    *,
    kind: str | None = None,
    rule: SelectionRule | None = None,
) -> dict[str, Any]:
    """Recompute SHA-256/rows/bounds and verify physical holdout isolation."""
    p = Path(parquet_path)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    if data_schema := meta.get("schema"):
        if data_schema != DATASET_SCHEMA_VERSION:
            raise ValueError(f"unsupported dataset schema {data_schema!r}")
    else:
        raise ValueError("dataset metadata missing schema")
    if kind is not None and meta.get("kind") != kind:
        raise ValueError(f"artifact kind {meta.get('kind')!r} != {kind!r}")
    if not p.exists():
        raise FileNotFoundError(p)
    actual_sha = sha256_file(p)
    if actual_sha != meta.get("sha256"):
        raise ValueError(
            f"artifact sha256 mismatch: meta {meta.get('sha256')}, actual {actual_sha}"
        )
    frame = pd.read_parquet(p)
    if len(frame) != int(meta.get("rows", -1)):
        raise ValueError(f"artifact rows mismatch: meta {meta.get('rows')}, actual {len(frame)}")
    if "close_time" not in frame.columns:
        raise ValueError("artifact missing close_time column")
    ts = pd.to_datetime(frame["close_time"], utc=True)
    min_ts, max_ts = _frame_bounds(frame)
    if min_ts != meta.get("min_close_utc") or max_ts != meta.get("max_close_utc"):
        raise ValueError("artifact timestamp bounds mismatch metadata")

    r = rule or load_rule()
    holdout_start, holdout_end = holdout_bounds(r)
    if meta.get("rule_hash") != r.hash:
        raise ValueError("artifact rule_hash does not match the frozen selection rule")
    if meta["kind"] == "history":
        if len(ts) and ts.max() >= holdout_start:
            raise ValueError("history artifact crosses into the sealed holdout")
        if ts.isna().any():
            raise ValueError("history artifact has invalid timestamps")
    elif meta["kind"] == "holdout":
        if len(ts) and not ((ts >= holdout_start).all() and (ts < holdout_end).all()):
            raise ValueError("holdout artifact lies outside the sealed holdout")
    else:
        raise ValueError(f"unknown artifact kind {meta['kind']!r}")
    return meta


def build_history_dataset(
    symbols: Sequence[str],
    *,
    parquet_path: str | Path,
    meta_path: str | Path,
    rule: SelectionRule | None = None,
    timeframe: str = "1h",
    lake_dir: str | Path | None = None,
    aux_dir: str | Path | None = None,
    manifest: Mapping[str, Any] | None = None,
    manifest_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Build the physical train/val dataset (holdout rows excluded)."""
    rule = rule or load_rule()
    frames = {
        sym: load_history_bars(
            sym,
            rule=rule,
            timeframe=timeframe,
            lake_dir=lake_dir,
            aux_dir=aux_dir,
            manifest=manifest,
            manifest_path=manifest_path,
            verify_hash=verify_hash,
            repo_root=repo_root,
        )
        for sym in symbols
    }
    long = frames_to_long(frames)
    return write_dataset_artifact(
        long,
        parquet_path,
        meta_path,
        kind="history",
        symbols=symbols,
        rule=rule,
    )


def build_holdout_dataset(
    symbols: Sequence[str],
    *,
    parquet_path: str | Path,
    meta_path: str | Path,
    rule: SelectionRule | None = None,
    timeframe: str = "1h",
    lake_dir: str | Path | None = None,
    aux_dir: str | Path | None = None,
    manifest: Mapping[str, Any] | None = None,
    manifest_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Build the separate sealed-holdout artifact (never uploaded with trainval)."""
    rule = rule or load_rule()
    frames = {
        sym: load_holdout_bars(
            sym,
            rule=rule,
            timeframe=timeframe,
            lake_dir=lake_dir,
            aux_dir=aux_dir,
            manifest=manifest,
            manifest_path=manifest_path,
            verify_hash=verify_hash,
            repo_root=repo_root,
        )
        for sym in symbols
    }
    long = frames_to_long(frames)
    return write_dataset_artifact(
        long,
        parquet_path,
        meta_path,
        kind="holdout",
        symbols=symbols,
        rule=rule,
    )


__all__ = [
    "ALLOWED_LAKE_COLUMNS",
    "DATASET_SCHEMA_VERSION",
    "DEFAULT_MANIFEST_PATH",
    "EXPECTED_CATEGORY",
    "EXPECTED_EXCHANGE",
    "EXPECTED_SOURCE",
    "assert_before_holdout",
    "assert_no_holdout",
    "build_history_dataset",
    "build_holdout_dataset",
    "canonical_manifest_hash",
    "filter_half_open",
    "frames_to_long",
    "history_bounds",
    "holdout_bounds",
    "load_history_bars",
    "load_holdout_bars",
    "load_manifest",
    "load_verified_governed_bars",
    "reject_legacy_path",
    "sha256_file",
    "validate_manifest_provenance",
    "verify_dataset_artifact",
    "verify_manifest",
    "write_dataset_artifact",
]
