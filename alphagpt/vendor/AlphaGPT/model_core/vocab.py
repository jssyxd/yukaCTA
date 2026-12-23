"""AlphaGPT formula vocabulary.

The upstream file hard-codes six Solana-memecoin features (``RET``,
``LIQ_SCORE``, ``PRESSURE``, ``FOMO``, ``DEV``, ``LOG_VOL``) that only make
sense for the upstream PostgreSQL liquidity/FDV schema.

For the yukaCTA crypto project we inject the **ported feature layer**
(F0..F59) instead, so that AlphaGPT mines factors over the same feature
space the rest of the project uses.  The names are taken from the
``ALPHAGPT_FEATURE_NAMES`` environment variable (comma separated); when it is
unset the upstream defaults are kept, so the patch is a no-op for the
upstream use case.

Because ``operator_offset`` is derived from ``feature_count``, the operator
token ids shift automatically when the feature set changes -- no other file
needs to know the feature count.
"""

import os
from dataclasses import dataclass

from .ops import OPS_CONFIG


def _feature_names_from_env():
    raw = os.environ.get("ALPHAGPT_FEATURE_NAMES", "").strip()
    if not raw:
        return None
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    return names or None


#: Upstream defaults, kept for backwards compatibility.
DEFAULT_FEATURE_NAMES = (
    "RET",
    "LIQ_SCORE",
    "PRESSURE",
    "FOMO",
    "DEV",
    "LOG_VOL",
)

FEATURE_NAMES = _feature_names_from_env() or DEFAULT_FEATURE_NAMES


@dataclass(frozen=True)
class FormulaVocab:
    feature_names: tuple[str, ...]
    operator_names: tuple[str, ...]

    @property
    def feature_count(self) -> int:
        return len(self.feature_names)

    @property
    def operator_offset(self) -> int:
        return self.feature_count

    @property
    def token_names(self) -> tuple[str, ...]:
        return self.feature_names + self.operator_names

    @property
    def size(self) -> int:
        return len(self.token_names)


FORMULA_VOCAB = FormulaVocab(
    feature_names=FEATURE_NAMES,
    operator_names=tuple(cfg[0] for cfg in OPS_CONFIG),
)
