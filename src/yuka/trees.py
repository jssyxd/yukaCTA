"""Vectorised evaluator for the parsed yukaCTA tree ensemble.

The ensemble is produced by the ``tdx-parse`` worker into
``spec/yuka_model.json``.  The schema is documented in
``docs/02_features.md``; the short version is::

    spec = {
      "features": [{"id": "F0", "name": "momentum_1", "expr": "..."}, ...],
      "head":    {"raw": "RSIDE*RCONF", ...},
      "meta":    {"n_trees": 1366, "n_ts": 943, "n_tm": 423, ...},
      "trees":   [{"id": "TS0", "node": <node>}, ...],
    }

A ``<node>`` is one of::

    {"type": "leaf",   "value": <float>}
    {"type": "cond",   "feature": "F36", "op": "<=", "threshold": <float>,
     "null_branch": "left"|"right", "left": <node>, "right": <node>}
    {"type": "in_set", "feature": "F56", "values": [<float>, ...],
     "null_branch": "left"|"right", "left": <node>, "right": <node>}

Semantics (exactly the TDX source)::

    IFELSE(IFELSE(ISNULL(F36), 1, F36 <= 1.3864404642412975), LEFT, RIGHT)

* ``left``  is the *then* branch (condition true), ``right`` the *else* branch.
* ``null_branch`` says which branch is taken when the feature is NULL:
  ``"left"`` corresponds to the ``ISNULL(...) -> 1`` default (condition
  treated as true), ``"right"`` to the ``-> 0`` default.
* ``in_set`` is the source's set-membership test
  ``((((F56=7)+((F56=13)+(F56=14))))>0)``.

Public API::

    evaluate_trees(spec: dict, features: pd.DataFrame) -> pd.DataFrame
        -> columns ``tssum`` and ``tmsum`` (float64), index = features.index

``cfg`` is an optional extension (keyword) accepting ``{"pid_mode": ...}``;
with ``pid_mode="marginalize"`` every F56-conditioned subtree is collapsed to
the mean of its leaf values, which makes the ensemble product-agnostic.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "evaluate_trees",
    "load_spec",
    "clear_spec_cache",
    "compile_spec",
    "TreeEnsemble",
]

# --------------------------------------------------------------------------
# operator table
# --------------------------------------------------------------------------

_OPS = {
    "<=": np.less_equal,
    "<": np.less,
    ">=": np.greater_equal,
    ">": np.greater,
    "=": np.equal,
    "<>": np.not_equal,
}

# compiled node kinds
_LEAF = 0
_COND = 1
_IN_SET = 2

_NFEAT = 60  # F0..F59


def _feature_array(features: pd.DataFrame, idx: int, n: int) -> np.ndarray:
    """Return the values of ``F{idx}`` as a float64 array (NaN when absent)."""
    col = features.get(f"f{idx}")
    if col is None:
        return np.full(n, np.nan, dtype=np.float64)
    arr = np.asarray(col.to_numpy(dtype=np.float64, copy=True))
    if arr.size != n:
        raise ValueError(f"feature column f{idx} has length {arr.size}, expected {n}")
    return arr


# --------------------------------------------------------------------------
# compilation
# --------------------------------------------------------------------------


def _leaf_values(node: dict) -> list[float]:
    """All leaf values contained in the subtree rooted at ``node``."""
    if not isinstance(node, dict):
        raise TypeError(f"unexpected node type: {type(node)!r}")
    if node.get("type") == "leaf":
        return [float(node["value"])]
    out: list[float] = []
    for side in ("left", "right"):
        child = node.get(side)
        if child is None:
            continue
        out.extend(_leaf_values(child))
    return out


def _compile(node: dict, marginalize_f56: bool) -> tuple:
    """Compile a spec node into a compact tuple tree.

    Tuple layout::

        (_LEAF, value)
        (_COND, feature_index, op_name, threshold, null_is_left, left, right)
        (_IN_SET, feature_index, values_array, null_is_left, left, right)
    """
    if not isinstance(node, dict):
        raise TypeError(f"unexpected node type: {type(node)!r}")
    ntype = node.get("type")
    if ntype == "leaf":
        return (_LEAF, float(node["value"]))
    if ntype not in ("cond", "in_set"):
        raise ValueError(f"unknown node type {ntype!r}")

    feature = str(node["feature"]).upper()
    if not feature.startswith("F"):
        raise ValueError(f"unexpected feature id {feature!r}")
    fidx = int(feature[1:])
    if not 0 <= fidx < _NFEAT:
        raise ValueError(f"feature id out of range: {feature!r}")

    null_is_left = str(node.get("null_branch", "right")).lower() == "left"

    left = _compile(node["left"], marginalize_f56)
    right = _compile(node["right"], marginalize_f56)

    # ---- PID marginalisation ------------------------------------------
    # The Chinese-futures product id has no crypto counterpart.  With
    # ``pid_mode="marginalize"`` every subtree that is *conditioned on F56
    # membership* is replaced by the (unweighted) mean of its leaf values, so
    # the tree output no longer depends on the product at all.
    if marginalize_f56 and fidx == 56:
        leaves = _leaf_values(node)
        mean = float(np.mean(leaves)) if leaves else 0.0
        return (_LEAF, mean)

    if ntype == "cond":
        op = str(node["op"])
        if op not in _OPS:
            raise ValueError(f"unknown comparison operator {op!r}")
        return (_COND, fidx, op, float(node["threshold"]), null_is_left, left, right)

    values = np.asarray([float(v) for v in node["values"]], dtype=np.float64)
    return (_IN_SET, fidx, _make_matcher(values), null_is_left, left, right)


def _make_matcher(values: np.ndarray):
    """Build a fast membership matcher for an ``in_set`` node.

    The source's membership tests are always over the small integer product
    ids (0..25), so a lookup table is much cheaper than ``np.isin``.  For
    anything else we fall back to ``np.isin``.
    """
    ints = values == np.floor(values)
    if ints.all() and values.size and values.min() >= 0 and values.max() <= 4095:
        lut = np.zeros(int(values.max()) + 1, dtype=bool)
        lut[values.astype(np.int64)] = True
        return ("lut", lut)
    return ("isin", values)


class TreeEnsemble:
    """A compiled forest of trees, ready to be evaluated over a time axis."""

    def __init__(self, spec: dict, marginalize_f56: bool = False):
        trees = spec.get("trees")
        if not trees:
            raise ValueError("spec has no 'trees' entry")
        self.ts_ids: list[str] = []
        self.tm_ids: list[str] = []
        self.roots: list[tuple] = []
        self.ts_roots: list[tuple] = []
        self.tm_roots: list[tuple] = []
        for tree in trees:
            tid = str(tree.get("id", ""))
            node = tree.get("node", tree.get("root"))
            if node is None:
                raise ValueError(f"tree {tid!r} has no node")
            root = _compile(node, marginalize_f56)
            self.roots.append(root)
            if tid.upper().startswith("TS"):
                self.ts_ids.append(tid)
                self.ts_roots.append(root)
            elif tid.upper().startswith("TM"):
                self.tm_ids.append(tid)
                self.tm_roots.append(root)
            else:
                raise ValueError(f"tree id {tid!r} is neither TS* nor TM*")

    # -- evaluation ------------------------------------------------------
    @staticmethod
    def _eval_into(node: tuple, feats: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        kind = node[0]
        if kind == _LEAF:
            out[idx] = node[1]
            return
        if kind == _COND:
            _, fidx, op, thr, null_is_left, left, right = node
            vals = feats[fidx][idx]
            hit = _OPS[op](vals, thr)  # NaN comparisons are False
            nulls = np.isnan(vals)
            if nulls.any():
                hit[nulls] = null_is_left
        else:  # _IN_SET
            _, fidx, matcher, null_is_left, left, right = node
            vals = feats[fidx][idx]
            kind, table = matcher
            if kind == "lut":
                codes = np.where(np.isnan(vals), -1.0, vals).astype(np.int64)
                np.clip(codes, 0, table.size - 1, out=codes)
                # exactness guard: 7.5 must NOT match the set {7}
                hit = table[codes] & (vals == codes) & (codes < table.size)
            else:
                hit = np.isin(vals, table)
            nulls = np.isnan(vals)
            if nulls.any():
                hit[nulls] = null_is_left
        sel = hit
        TreeEnsemble._eval_into(left, feats, idx[sel], out)
        TreeEnsemble._eval_into(right, feats, idx[~sel], out)

    def evaluate(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate every tree; returns ``(tssum, tmsum)`` float64 arrays."""
        n = len(features.index)
        feats = np.empty((_NFEAT, n), dtype=np.float64)
        for i in range(_NFEAT):
            feats[i] = _feature_array(features, i, n)

        ts_vals = np.empty((len(self.ts_roots), n), dtype=np.float64)
        tm_vals = np.empty((len(self.tm_roots), n), dtype=np.float64)
        out = np.empty(n, dtype=np.float64)
        for k, root in enumerate(self.ts_roots):
            out[:] = np.nan
            self._eval_into(root, feats, np.arange(n, dtype=np.int64), out)
            ts_vals[k] = out
        for k, root in enumerate(self.tm_roots):
            out[:] = np.nan
            self._eval_into(root, feats, np.arange(n, dtype=np.int64), out)
            tm_vals[k] = out

        # TDX sums the trees in a binary-tree order; pairwise summation is at
        # least as accurate and differs only in the last ulp.
        tssum = ts_vals.sum(axis=0, dtype=np.float64) if ts_vals.size else np.full(n, np.nan)
        tmsum = tm_vals.sum(axis=0, dtype=np.float64) if tm_vals.size else np.full(n, np.nan)
        return tssum, tmsum


def compile_spec(spec: dict, marginalize_f56: bool = False) -> TreeEnsemble:
    """Compile a spec dict into a :class:`TreeEnsemble`."""
    return TreeEnsemble(spec, marginalize_f56=marginalize_f56)


# --------------------------------------------------------------------------
# spec loading (cached)
# --------------------------------------------------------------------------

_SPEC_CACHE: dict[tuple, dict] = {}


def load_spec(path: str) -> dict:
    """Load (and cache) a spec JSON file.

    The cache key includes the file size and mtime, so a regenerated spec is
    picked up automatically.
    """
    key_path = os.path.abspath(path)
    try:
        st = os.stat(key_path)
        key = (key_path, st.st_size, int(st.st_mtime))
    except OSError:
        key = (key_path, -1, -1)
    cached = _SPEC_CACHE.get(key)
    if cached is not None:
        return cached
    with open(key_path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    _SPEC_CACHE[key] = spec
    return spec


def clear_spec_cache() -> None:
    """Drop the in-process spec cache."""
    _SPEC_CACHE.clear()


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


def evaluate_trees(
    spec: dict,
    features: pd.DataFrame,
    cfg: dict | None = None,
) -> pd.DataFrame:
    """Evaluate the parsed tree ensemble over a feature frame.

    Parameters
    ----------
    spec:
        The parsed model spec (see the module docstring for the schema).
    features:
        Frame with columns ``f0..f59`` (float64, NaN allowed).  The index is
        carried over to the result.
    cfg:
        Optional extension.  ``{"pid_mode": "marginalize"}`` collapses every
        F56-conditioned subtree to the mean of its leaf values.

    Returns
    -------
    pandas.DataFrame
        Columns ``tssum`` and ``tmsum`` (float64), aligned to
        ``features.index``.
    """
    cfg = dict(cfg or {})
    pid_mode = str(cfg.get("pid_mode", "fixed")).lower()
    marginalize = pid_mode == "marginalize"
    ensemble = TreeEnsemble(spec, marginalize_f56=marginalize)
    tssum, tmsum = ensemble.evaluate(features)
    out = pd.DataFrame(
        {"tssum": np.asarray(tssum, dtype=np.float64), "tmsum": np.asarray(tmsum, dtype=np.float64)},
        index=features.index,
    )
    return out
