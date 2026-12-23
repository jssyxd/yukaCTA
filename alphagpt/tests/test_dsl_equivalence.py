"""Equivalence test: the numpy DSL mirror vs. the patched upstream StackVM.

Run with::

    python -m pytest alphagpt/tests/test_dsl_equivalence.py -q
    # or, without pytest:
    python alphagpt/tests/test_dsl_equivalence.py

The test has three parts:

1. **Mirror vs patched vendor** -- ``alphagpt/dsl.py::evaluate_numpy`` and the
   patched ``model_core/vm.py`` must agree bit for bit on random expressions.
2. **Mirror vs upstream torch** -- when torch is installed, the *unpatched*
   upstream ``model_core/vm.py`` (torch backend) is loaded from a separate
   checkout and must agree with the numpy port within float32 tolerance.
   This is the check that makes patch 0002 trustworthy.
3. **Round trip** -- ``render(parse(s)) == s`` for canonical expressions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for p in (str(REPO),):
    if p not in sys.path:
        sys.path.insert(0, p)

from alphagpt import dsl  # noqa: E402

os.environ.setdefault("ALPHAGPT_FEATURE_NAMES", ",".join(dsl.FEATURE_NAMES))

EXPRESSIONS = [
    "f0",
    "f13",
    "ADD(f0, f1)",
    "SUB(f20, f21)",
    "MUL(f0, f3)",
    "DIV(f0, f3)",
    "NEG(f0)",
    "ABS(f4)",
    "SIGN(f4)",
    "ADD(DELAY1(f0), NEG(f3))",
    "MUL(SIGN(f13), SUB(f20, f21))",
    "DECAY(f4)",
    "MAX3(f4)",
    "GATE(SIGN(f0), f1, f2)",
    "ADD(DECAY(MAX3(f4)), GATE(SIGN(f1), f2, f3))",
]


def _features(seed: int = 0, n_series: int = 1, n_time: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_series, len(dsl.FEATURE_NAMES), n_time))
    # inject NaNs and a large scale so the sanitising paths are exercised
    base[0, 0, ::37] = np.nan
    base[0, 1, 5] = 1e18
    return base


def test_round_trip() -> None:
    for expr in EXPRESSIONS:
        toks = dsl.parse(expr)
        assert dsl.render(toks) == expr, expr
    print("ok  round trip")


def test_mirror_vs_patched_vendor() -> None:
    vm = dsl.vendor_stack_vm()
    assert vm is not None, "patched vendor StackVM not importable"
    feats = _features()
    for expr in EXPRESSIONS:
        toks = dsl.parse(expr)
        a = vm.execute(toks, feats)
        b = dsl.evaluate_numpy(toks, feats)
        assert (a is None) == (b is None), expr
        if a is None:
            continue
        assert a.shape == b.shape, (expr, a.shape, b.shape)
        # raw feature columns are NOT sanitised by the VM (only operator
        # outputs are), so NaNs must survive in both backends.
        assert np.allclose(a, b, rtol=0, atol=0, equal_nan=True), (
            expr,
            float(np.nanmax(np.abs(a - b))),
        )
    print("ok  numpy mirror == patched vendor StackVM (exact)")


def test_invalid_expressions() -> None:
    feats = _features()
    for bad in ("ADD(f0)", "ADD(f0, f1, f2)", "NEG(f0, f1)", "FOO(f0)", "ADD(f0"):
        try:
            dsl.parse(bad)
        except dsl.DslError:
            continue
        raise AssertionError(f"{bad!r} should not parse")
    vm = dsl.vendor_stack_vm()
    assert vm is not None
    # a token stream that does not reduce to one expression must give None
    assert vm.execute([0, 1], feats) is None
    assert vm.execute([0, 0], feats) is None
    print("ok  invalid expressions rejected by both backends")


def _upstream_torch_stack_vm():
    """Load the *unpatched* upstream (torch) StackVM, if a checkout exists.

    Set ``ALPHAGPT_UPSTREAM_TORCH`` to the path of a fresh upstream clone
    (the torch backend is the original ``model_core/vm.py``).
    """
    root = os.environ.get("ALPHAGPT_UPSTREAM_TORCH")
    if not root or not (Path(root) / "model_core" / "vm.py").exists():
        return None
    import importlib
    import shutil
    import tempfile

    import torch  # noqa: F401  (fail fast with a clear message)

    # copy the upstream tree into a private package so it does not clash
    # with the patched `model_core` already importable from this repository
    tmp = tempfile.mkdtemp(prefix="alphagpt_upstream_")
    pkg = Path(tmp) / "upstream_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(Path(root) / "model_core", pkg / "model_core")
    sys.path.insert(0, tmp)
    vm_mod = importlib.import_module("upstream_pkg.model_core.vm")
    vocab_mod = importlib.import_module("upstream_pkg.model_core.vocab")
    return vm_mod.StackVM(), vocab_mod.FORMULA_VOCAB


def _upstream_expressions(feat_names):
    """Build expressions over an arbitrary feature vocabulary."""
    a, b, c = feat_names[0], feat_names[1], feat_names[2]
    return [
        a,
        b,
        f"ADD({a}, {b})",
        f"SUB({a}, {b})",
        f"MUL({a}, {b})",
        f"DIV({a}, {b})",
        f"NEG({a})",
        f"ABS({a})",
        f"SIGN({a})",
        f"ADD(DELAY1({a}), NEG({b}))",
        f"MUL(SIGN({a}), SUB({b}, {c}))",
        f"DECAY({a})",
        f"MAX3({a})",
        f"GATE(SIGN({a}), {b}, {c})",
        f"ADD(DECAY(MAX3({a})), GATE(SIGN({b}), {c}, {a}))",
    ]


def test_mirror_vs_upstream_torch() -> None:
    upstream = _upstream_torch_stack_vm()
    if upstream is None:
        print("--  upstream torch StackVM not available "
              "(set ALPHAGPT_UPSTREAM_TORCH=<clone>); skipping")
        return
    vm, vocab = upstream
    up_features = list(vocab.feature_names)
    n_feat = len(up_features)
    ops = list(vocab.operator_names)
    assert ops == list(dsl.OP_NAMES), (
        "the upstream operator list changed -- the numpy port would need "
        "to be revisited"
    )
    # one panel of 60-minute bars for the upstream's 6 meme features
    rng = np.random.default_rng(7)
    feats = rng.normal(size=(1, n_feat, 200)).astype(np.float32)
    feats[0, 0, ::37] = np.nan
    worst = 0.0
    n_checked = 0
    for expr in _upstream_expressions(up_features):
        toks = dsl.parse(expr, up_features)
        # dsl.parse(expr, up_features) already yields the upstream token ids:
        # features 0..n_feat-1 and operators n_feat+op_index, with the same
        # operator order as the upstream OPS_CONFIG.
        up_toks = list(toks)
        a = vm.execute(up_toks, torch_tensor(feats))
        b = dsl.evaluate_numpy(toks, feats.astype(np.float64))
        assert (a is None) == (b is None), expr
        if a is None:
            continue
        a_np = np.asarray(a.detach().cpu().numpy(), dtype=np.float64)
        worst = max(worst, float(np.max(np.abs(a_np - b))))
        n_checked += 1
    assert n_checked >= 12, f"only {n_checked} expressions compared"
    assert worst < 1e-3, f"numpy port differs from upstream torch by {worst}"
    print(f"ok  numpy port == upstream torch StackVM "
          f"({n_checked} expressions, max abs diff {worst:.3e})")


def torch_tensor(np_arr: np.ndarray):
    import torch

    return torch.tensor(np_arr, dtype=torch.float32)


def main() -> int:
    test_round_trip()
    test_mirror_vs_patched_vendor()
    test_invalid_expressions()
    test_mirror_vs_upstream_torch()
    print("all DSL equivalence checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
