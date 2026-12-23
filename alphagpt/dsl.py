"""AlphaGPT expression DSL — text bridge, token codec and a numpy evaluator.

Why this module exists
----------------------
AlphaGPT (`alphagpt/vendor/AlphaGPT`) expresses a factor as a stream of
integer tokens that its ``model_core/vm.py`` executes on a stack:

* a token ``< feature_count`` pushes ``feat_tensor[:, token, :]`` (one
  feature column) onto the stack;
* a token ``>= feature_count`` is an operator; it pops ``arity`` operands
  and pushes the result.

The stack discipline makes the token stream **postfix / RPN**: operands are
pushed before the operator that consumes them.  The upstream policy network
samples raw token streams and learns the postfix structure by reinforcement
learning, which is not a practical way to steer a factor search with an LLM.

So we keep AlphaGPT's *execution semantics* untouched and add the two things
an LLM-driven loop needs:

1. a readable **prefix syntax** (``ADD(DELAY1(f0), NEG(f3))``) with a
   lossless parser and renderer — :func:`parse` / :func:`render`;
2. a **numpy evaluator** that reproduces ``model_core/vm.py`` bit-for-bit
   (``evaluate_numpy``) so the mining loop does not hard-depend on a 1.3 GB
   torch install.  When torch *is* available we use the upstream
   ``StackVM`` directly and cross-check the two in
   ``alphagpt/tests/test_dsl_equivalence.py``.

The operator set, arities and semantics below are copied from
``vendor/AlphaGPT/model_core/ops.py`` (commit d851f22).  If upstream changes
them, the equivalence test fails loudly rather than silently diverging.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "OP_NAMES",
    "OP_ARITY",
    "FEATURE_NAMES",
    "MAX_FORMULA_LEN",
    "parse",
    "render",
    "evaluate",
    "evaluate_numpy",
    "vendor_stack_vm",
    "tokenize_prefix",
    "vendor_feature_names",
    "enable_vendor_features",
    "describe_op",
]

ALPHAGPT_DIR = Path(__file__).resolve().parent
VENDOR_DIR = ALPHAGPT_DIR / "vendor" / "AlphaGPT"

#: Operator names and arities — mirrors ``model_core/ops.py`` ``OPS_CONFIG``.
OP_NAMES: tuple[str, ...] = (
    "ADD",
    "SUB",
    "MUL",
    "DIV",
    "NEG",
    "ABS",
    "SIGN",
    "GATE",
    "JUMP",
    "DECAY",
    "DELAY1",
    "MAX3",
)
OP_ARITY: dict[str, int] = {
    "ADD": 2,
    "SUB": 2,
    "MUL": 2,
    "DIV": 2,
    "NEG": 1,
    "ABS": 1,
    "SIGN": 1,
    "GATE": 3,
    "JUMP": 1,
    "DECAY": 1,
    "DELAY1": 1,
    "MAX3": 1,
}

#: Maximum number of nodes in one expression (AlphaGPT's
#: ``ModelConfig.MAX_FORMULA_LEN`` is 12 *tokens*; we allow 12 nodes, i.e. a
#: postfix stream of at most 12 tokens as well, because every node emits
#: exactly one token).
MAX_FORMULA_LEN = 12

#: Base feature set.  Decision (ii) from the brief: we inject the *ported*
#: yukaCTA feature layer (F0..F59) as AlphaGPT's base feature set instead of
#: letting it evaluate raw OHLCV columns.  See ``docs/07_alphagpt.md``.
FEATURE_NAMES: tuple[str, ...] = tuple(f"f{i}" for i in range(60))

#: Human readable one-liners, used to build the LLM prompt.
_OP_DOCS: dict[str, str] = {
    "ADD": "elementwise x + y",
    "SUB": "elementwise x - y",
    "MUL": "elementwise x * y",
    "DIV": "elementwise x / (y + 1e-6)",
    "NEG": "negation",
    "ABS": "absolute value",
    "SIGN": "sign in {-1, 0, +1}",
    "GATE": "GATE(cond, x, y): x where cond > 0, else y",
    "JUMP": "JUMP(x): relu(zscore of x over time - 3); spikes only",
    "DECAY": "DECAY(x): x + 0.8*lag(x,1) + 0.6*lag(x,2)",
    "DELAY1": "value of x one bar ago (lag 1)",
    "MAX3": "max(x, lag(x,1), lag(x,2))",
}


def describe_op(name: str) -> str:
    """One-line human description of an operator (for the LLM prompt)."""
    return _OP_DOCS.get(name, name)


# ---------------------------------------------------------------------------
# vendor interop
# ---------------------------------------------------------------------------
def enable_vendor_features() -> bool:
    """Make AlphaGPT's ``FORMULA_VOCAB`` use our 60 features.

    ``model_core/vocab.py`` hard-codes six Solana-meme features.  The patch in
    ``alphagpt/patch/0001-vocab-feature-names-from-env.patch`` lets the names
    be injected through ``ALPHAGPT_FEATURE_NAMES``; this helper sets that
    variable *before* the vendor module is imported.

    Returns ``True`` when the vendor package could be imported (i.e. torch is
    installed), ``False`` otherwise.
    """
    os.environ["ALPHAGPT_FEATURE_NAMES"] = ",".join(FEATURE_NAMES)
    if str(VENDOR_DIR) not in sys_path_cache:
        sys_path_cache.append(str(VENDOR_DIR))
        sys.path.insert(0, str(VENDOR_DIR))
    try:
        import model_core.vocab as _v  # noqa: F401
    except Exception:
        return False
    return True


sys_path_cache: list[str] = []


def vendor_feature_names() -> tuple[str, ...] | None:
    """Feature names as seen by the vendor ``FORMULA_VOCAB`` (``None`` if the
    vendor package is not importable)."""
    try:
        import model_core.vocab as _v

        return tuple(_v.FORMULA_VOCAB.feature_names)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# parsing / rendering
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[(),]")


class DslError(ValueError):
    """Raised when an expression cannot be parsed."""


def _op_index(name: str) -> int:
    try:
        return OP_NAMES.index(name)
    except ValueError as exc:  # pragma: no cover - defensive
        raise DslError(f"unknown operator {name!r}") from exc


def parse(text: str, feature_names: Sequence[str] = FEATURE_NAMES) -> list[int]:
    """Parse a prefix-notation expression into AlphaGPT postfix tokens.

    ``text`` uses function-call syntax, e.g. ``ADD(DELAY1(f0), NEG(f3))``.
    Feature names are matched case-insensitively.  The returned list contains
    feature ids (``0..len(feature_names)-1``) followed by operator ids
    (``len(feature_names) + op_index``), in postfix order — exactly what
    ``model_core/vm.py`` expects.
    """
    toks = _TOKEN_RE.findall(text)
    if not toks:
        raise DslError("empty expression")
    pos = 0
    out: list[int] = []
    lookup = {name.lower(): i for i, name in enumerate(feature_names)}
    # also allow bare "F12" / "f12" spellings
    for i, name in enumerate(feature_names):
        lookup.setdefault(name.lower(), i)

    def parse_expr() -> None:
        nonlocal pos
        if pos >= len(toks):
            raise DslError("unexpected end of expression")
        name = toks[pos]
        pos += 1
        low = name.lower()
        if low in lookup:
            out.append(lookup[low])
            return
        if name.upper() not in OP_ARITY:
            raise DslError(f"unknown token {name!r}")
        op = name.upper()
        # expect "("
        if pos >= len(toks) or toks[pos] != "(":
            raise DslError(f"operator {op} must be called with parentheses")
        pos += 1
        n_args = 0
        while True:
            parse_expr()
            n_args += 1
            if pos >= len(toks):
                raise DslError("unbalanced parentheses")
            if toks[pos] == ",":
                pos += 1
                continue
            if toks[pos] == ")":
                pos += 1
                break
            raise DslError(f"unexpected token {toks[pos]!r} in call to {op}")
        if n_args != OP_ARITY[op]:
            raise DslError(f"{op} takes {OP_ARITY[op]} arguments, got {n_args}")
        out.append(len(feature_names) + _op_index(op))

    parse_expr()
    if pos != len(toks):
        raise DslError(f"trailing tokens after expression: {toks[pos:]}")
    return out


def tokenize_prefix(text: str, feature_names: Sequence[str] = FEATURE_NAMES) -> list[int]:
    """Alias of :func:`parse` kept for readability at call sites."""
    return parse(text, feature_names)


def render(tokens: Sequence[int], feature_names: Sequence[str] = FEATURE_NAMES) -> str:
    """Render postfix tokens back into prefix notation.

    Round-trips :func:`parse`: ``render(parse(s)) == s`` for canonical input.
    """
    n_feat = len(feature_names)
    stack: list[str] = []
    for tok in tokens:
        if tok < n_feat:
            stack.append(feature_names[tok])
            continue
        idx = tok - n_feat
        if idx < 0 or idx >= len(OP_NAMES):
            raise DslError(f"token {tok} is neither a feature nor an operator")
        op = OP_NAMES[idx]
        arity = OP_ARITY[op]
        if len(stack) < arity:
            raise DslError(f"not enough operands for {op}")
        args = stack[len(stack) - arity :]
        del stack[len(stack) - arity :]
        stack.append(f"{op}({', '.join(args)})")
    if len(stack) != 1:
        raise DslError("token stream does not reduce to a single expression")
    return stack[0]


# ---------------------------------------------------------------------------
# numpy evaluator (mirror of model_core/vm.py)
# ---------------------------------------------------------------------------
def _delay(x: np.ndarray, d: int) -> np.ndarray:
    """Mirror of ``ops._ts_delay`` — zero padding on the time axis (axis 1)."""
    if d == 0:
        return x
    pad = np.zeros((x.shape[0], d), dtype=x.dtype)
    return np.concatenate([pad, x[:, :-d]], axis=1)


def _sanitize(res: np.ndarray) -> np.ndarray:
    """Mirror of the ``torch.nan_to_num`` call inside ``vm.StackVM.execute``.

    Upstream maps NaN -> 0, +inf -> 1, -inf -> -1.  Note this is applied to
    the *result of an operator only*; raw feature columns are not sanitised.
    """
    out = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0)
    return out


def evaluate_numpy(
    tokens: Sequence[int],
    features: np.ndarray,
) -> np.ndarray | None:
    """Evaluate a postfix token stream on a feature matrix.

    Parameters
    ----------
    tokens:
        Postfix token stream, as produced by :func:`parse`.
    features:
        Array of shape ``(n_series, n_features, n_time)`` — the same layout
        AlphaGPT's ``StackVM`` expects (upstream builds it with
        ``torch.stack([...], dim=1)`` over ``(n_series, n_time)`` panels).
        Feature ``i`` of series ``s`` at time ``t`` is
        ``features[s, i, t]``.

    Returns
    -------
    ``(n_series, n_time)`` array, or ``None`` when the expression is invalid
    (stack underflow, unknown token, feature out of range) — mirroring the
    upstream contract, where an invalid formula scores ``-5``.
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 3:
        raise ValueError("features must have shape (n_series, n_features, n_time)")
    n_feat = features.shape[1]
    stack: list[np.ndarray] = []
    try:
        for tok in tokens:
            tok = int(tok)
            if tok < n_feat:
                if tok < 0:
                    return None
                stack.append(features[:, tok, :])
                continue
            idx = tok - n_feat
            if idx < 0 or idx >= len(OP_NAMES):
                return None
            op = OP_NAMES[idx]
            arity = OP_ARITY[op]
            if len(stack) < arity:
                return None
            # Upstream pops the operands and then reverses the list, so
            # args[0] is the *left-most* (first pushed) operand.
            args = stack[len(stack) - arity :]
            del stack[len(stack) - arity :]
            if op == "ADD":
                res = args[0] + args[1]
            elif op == "SUB":
                res = args[0] - args[1]
            elif op == "MUL":
                res = args[0] * args[1]
            elif op == "DIV":
                res = args[0] / (args[1] + 1e-6)
            elif op == "NEG":
                res = -args[0]
            elif op == "ABS":
                res = np.abs(args[0])
            elif op == "SIGN":
                res = np.sign(args[0])
            elif op == "GATE":
                mask = (args[0] > 0).astype(np.float64)
                res = mask * args[1] + (1.0 - mask) * args[2]
            elif op == "JUMP":
                mean = args[0].mean(axis=1, keepdims=True)
                # ddof=1 matches torch's (unbiased) default std.
                std = args[0].std(axis=1, keepdims=True, ddof=1) + 1e-6
                z = (args[0] - mean) / std
                res = np.maximum(z - 3.0, 0.0)
            elif op == "DECAY":
                x = args[0]
                res = x + 0.8 * _delay(x, 1) + 0.6 * _delay(x, 2)
            elif op == "DELAY1":
                res = _delay(args[0], 1)
            elif op == "MAX3":
                x = args[0]
                res = np.maximum(np.maximum(x, _delay(x, 1)), _delay(x, 2))
            else:  # pragma: no cover - unreachable
                return None
            stack.append(_sanitize(res))
    except Exception:
        return None
    if len(stack) != 1:
        return None
    return stack[0]


def vendor_stack_vm():
    """The patched upstream ``model_core.vm.StackVM`` if importable.

    The vendored AlphaGPT is patched to a numpy backend (see
    ``alphagpt/patch/0002-torch-free-numpy-backend.patch``), so this works
    without torch.  ``None`` when the vendor tree is missing or unpatched.
    """
    try:
        enable_vendor_features()
        from model_core.vm import StackVM  # type: ignore
        return StackVM()
    except Exception:
        return None


def evaluate(tokens: Sequence[int], features: np.ndarray) -> np.ndarray | None:
    """Evaluate a token stream, preferring the upstream VM.

    Falls back to :func:`evaluate_numpy` when the vendor tree is not
    importable.  Both backends implement the same semantics; the equivalence
    test in ``alphagpt/tests/test_dsl_equivalence.py`` pins them together.
    """
    vm = vendor_stack_vm()
    if vm is not None:
        return vm.execute(tokens, features)
    return evaluate_numpy(tokens, features)


def node_count(tokens: Sequence[int], feature_names: Sequence[str] = FEATURE_NAMES) -> int:
    """Number of nodes (tokens) in an expression."""
    return len(tokens)


def iter_vocab(feature_names: Sequence[str] = FEATURE_NAMES) -> Iterable[str]:
    """All token names, features first (the order AlphaGPT's vocab uses)."""
    yield from feature_names
    yield from OP_NAMES
