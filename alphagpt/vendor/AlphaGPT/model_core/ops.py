"""AlphaGPT expression operators.

This is a **numpy** port of the upstream torch implementation.  It exists
because the operator set is the heart of AlphaGPT's DSL and we want to run
it, but the host does not have room for a ~1.3 GB torch install (the disk is
shared with five other workers).  The semantics are kept identical:

* ``_ts_delay(x, d)``  -> zero padding on the time axis (axis 1);
* ``_op_gate(c, x, y)`` -> ``x`` where ``c > 0`` else ``y``;
* ``_op_jump(x)``      -> ``relu(zscore(x) - 3)`` with a **whole-sample**
  z-score (see the look-ahead note below);
* ``_op_decay(x)``     -> ``x + 0.8*lag(x,1) + 0.6*lag(x,2)``.

The only deliberate difference from the torch version is the standard
deviation used by ``JUMP``: torch's ``std`` is unbiased (``ddof=1``) and
numpy defaults to ``ddof=0``, so we pass ``ddof=1`` explicitly.

LOOK-AHEAD WARNING: ``JUMP`` normalises with the mean/std of the whole
sample, i.e. it uses future information.  ``alphagpt/fitness.py`` therefore
excludes ``JUMP`` from the operator set it offers to the LLM proposer
(``alphagpt.fitness.EXCLUDED_OPS``).  The operator is kept here so the
upstream semantics remain reproducible.

The module keeps the upstream public surface: ``OPS_CONFIG`` is a list of
``(name, callable, arity)`` triples, which ``model_core/vocab.py`` and
``model_core/vm.py`` consume.
"""

import numpy as np


def _ts_delay(x, d):
    """Zero-pad ``x`` on the time axis (axis 1) by ``d`` bars."""
    if d == 0:
        return x
    pad = np.zeros((x.shape[0], d), dtype=x.dtype)
    return np.concatenate([pad, x[:, :-d]], axis=1)


def _op_gate(condition, x, y):
    mask = (condition > 0).astype(x.dtype)
    return mask * x + (1.0 - mask) * y


def _op_jump(x):
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True, ddof=1) + 1e-6
    z = (x - mean) / std
    return np.maximum(z - 3.0, 0.0)


def _op_decay(x):
    return x + 0.8 * _ts_delay(x, 1) + 0.6 * _ts_delay(x, 2)


OPS_CONFIG = [
    ('ADD', lambda x, y: x + y, 2),
    ('SUB', lambda x, y: x - y, 2),
    ('MUL', lambda x, y: x * y, 2),
    ('DIV', lambda x, y: x / (y + 1e-6), 2),
    ('NEG', lambda x: -x, 1),
    ('ABS', np.abs, 1),
    ('SIGN', np.sign, 1),
    ('GATE', _op_gate, 3),
    ('JUMP', _op_jump, 1),
    ('DECAY', _op_decay, 1),
    ('DELAY1', lambda x: _ts_delay(x, 1), 1),
    ('MAX3', lambda x: np.maximum(x, np.maximum(_ts_delay(x, 1), _ts_delay(x, 2))), 1),
]
