"""AlphaGPT stack VM -- numpy backend.

A faithful port of the upstream torch ``StackVM``: the same token grammar,
the same stack discipline (operands are pushed before the operator that
consumes them, i.e. the token stream is **postfix / RPN**), the same error
behaviour (an invalid formula returns ``None``) and the same ``nan_to_num``
sanitising of operator results (``nan -> 0``, ``+inf -> 1``, ``-inf -> -1``).

See ``model_core/ops.py`` for why the numpy backend exists.
"""

import numpy as np

from .ops import OPS_CONFIG
from .vocab import FORMULA_VOCAB


class StackVM:
    def __init__(self):
        self.feat_offset = FORMULA_VOCAB.operator_offset
        self.op_map = {i + self.feat_offset: cfg[1] for i, cfg in enumerate(OPS_CONFIG)}
        self.arity_map = {i + self.feat_offset: cfg[2] for i, cfg in enumerate(OPS_CONFIG)}

    def execute(self, formula_tokens, feat_tensor):
        """Execute a postfix token stream.

        Parameters
        ----------
        formula_tokens:
            Iterable of integer tokens: ``< feature_count`` selects a feature
            column, ``>= feature_count`` selects an operator.
        feat_tensor:
            Array of shape ``(n_features, n_series, n_time)``; feature ``i``
            of series ``s`` at time ``t`` is ``feat_tensor[i, s, t]``.

        Returns
        -------
        An array of shape ``(n_series, n_time)``, or ``None`` when the
        formula is invalid.
        """
        feat_tensor = np.asarray(feat_tensor, dtype=np.float64)
        stack = []
        try:
            for token in formula_tokens:
                token = int(token)
                if token < self.feat_offset:
                    if token >= feat_tensor.shape[1]:
                        return None
                    stack.append(feat_tensor[:, token, :])
                elif token in self.op_map:
                    arity = self.arity_map[token]
                    if len(stack) < arity:
                        return None
                    args = []
                    for _ in range(arity):
                        args.append(stack.pop())
                    args.reverse()
                    func = self.op_map[token]
                    res = func(*args)
                    res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0)
                    stack.append(res)
                else:
                    return None
            if len(stack) == 1:
                return stack[0]
            else:
                return None
        except Exception:
            return None
