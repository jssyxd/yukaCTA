#!/usr/bin/env bash
# Regenerate alphagpt/patch/*.patch from the vendored AlphaGPT tree.
#
# The patches must apply to a *fresh* upstream clone
# (https://github.com/imbue-bit/AlphaGPT, commit d851f22) with
#
#     git apply -p1 alphagpt/patch/*.patch
#
# so the diff paths are relative to the clone root ("model_core/ops.py"),
# not to this repository.
#
# ALPHAGPT_BASE_REF is the commit in *this* repository that holds the
# pristine (unpatched) vendor tree.
set -euo pipefail

ALPHAGPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$ALPHAGPT_DIR/.." && pwd)"
cd "$REPO"

BASE_REF="${ALPHAGPT_BASE_REF:-744a16b}"   # commit holding the pristine vendor tree
VENDOR="alphagpt/vendor/AlphaGPT"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

FILES=(vocab.py ops.py vm.py data_loader.py)
for f in "${FILES[@]}"; do
  mkdir -p "$WORK/base/model_core"
  git show "$BASE_REF:$VENDOR/model_core/$f" > "$WORK/base/model_core/$f"
done

emit() {                     # emit <patch-file> <header-file> <file>...
  local out="$1"; shift
  local header="$1"; shift
  {
    cat "$header"
    echo
    for f in "$@"; do
      diff -u --label "a/model_core/$f" --label "b/model_core/$f" \
        "$WORK/base/model_core/$f" "$VENDOR/model_core/$f" || true
    done
  } > "$out"
  echo "wrote $out ($(wc -l < "$out") lines)"
}

mkdir -p alphagpt/patch

cat > "$WORK/h1" <<'EOF'
# PATCH 0001 - take the base feature set from the environment
#
# WHAT:
#   model_core/vocab.py hard-codes six Solana-memecoin features
#   (RET, LIQ_SCORE, PRESSURE, FOMO, DEV, LOG_VOL) that only make sense for
#   the upstream PostgreSQL liquidity/FDV schema.
#
# WHY:
#   This project mines factors over the *ported yukaCTA feature layer*
#   (F0..F59, see src/yuka/features.py).  Reading the feature names from
#   ALPHAGPT_FEATURE_NAMES lets the same upstream code serve both feature
#   sets: operator_offset is derived from feature_count, so the operator
#   token ids shift automatically and no other file needs to know the count.
#
# HOW TO APPLY:
#   git clone https://github.com/imbue-bit/AlphaGPT && cd AlphaGPT
#   git apply -p1 /path/to/alphagpt/patch/0001-vocab-feature-names-from-env.patch
#
# NOTES:
#   With ALPHAGPT_FEATURE_NAMES unset the patch is a no-op: the upstream
#   defaults are kept.
EOF
emit alphagpt/patch/0001-vocab-feature-names-from-env.patch "$WORK/h1" vocab.py

cat > "$WORK/h2" <<'EOF'
# PATCH 0002 - numpy backend for the expression DSL
#
# WHAT:
#   model_core/ops.py and model_core/vm.py are ported from torch to numpy.
#   The public surface is unchanged: OPS_CONFIG is still a list of
#   (name, callable, arity) triples, StackVM.execute() still takes a postfix
#   token stream and a (n_series, n_features, n_time) tensor and returns a
#   (n_series, n_time) array (or None for an invalid formula).
#
# WHY:
#   torch's CPU wheel unpacks to ~1.3 GB.  The host this project runs on has
#   under 1 GB free (shared with five other workers), so torch cannot be
#   installed reliably.  The expression DSL -- the part of AlphaGPT that
#   actually matters for factor mining -- does not need it.
#
# SEMANTICS:
#   * identical stack discipline (postfix / RPN) and identical error
#     behaviour (invalid formula -> None);
#   * identical operator results, including the nan_to_num sanitising of
#     operator outputs (nan -> 0, +inf -> 1, -inf -> -1);
#   * JUMP's z-score uses ddof=1 to match torch's unbiased default std.
#
# LOOK-AHEAD:
#   JUMP normalises with the whole-sample mean/std, i.e. it uses future
#   information.  alphagpt/fitness.py therefore excludes JUMP from the
#   operator set it offers to the proposer (fitness.EXCLUDED_OPS).  The
#   operator is kept here so the upstream behaviour stays reproducible.
#
# HOW TO APPLY:
#   git apply -p1 /path/to/alphagpt/patch/0002-torch-free-numpy-backend.patch
#
# VERIFICATION:
#   alphagpt/tests/test_dsl_equivalence.py checks that the numpy mirror in
#   alphagpt/dsl.py and the patched upstream StackVM agree exactly.
EOF
emit alphagpt/patch/0002-torch-free-numpy-backend.patch "$WORK/h2" ops.py vm.py

cat > "$WORK/h3" <<'EOF'
# PATCH 0003 - load a local parquet dataset instead of PostgreSQL
#
# WHAT:
#   model_core/data_loader.py gains load_local() and dispatches to it when
#   ALPHAGPT_DATA_DIR is set.  The local layout is this project's:
#   <root>/<SYMBOL>/1h.parquet, one row per closed 60-minute bar, indexed by
#   the UTC bar close.
#
# WHY:
#   The upstream loader needs a PostgreSQL instance with a `tokens` and an
#   `ohlcv` table describing Solana memecoins.  There is no such database in
#   the yukaCTA crypto project, and the meme-token schema does not describe
#   the instruments we mine factors on.
#
# NOTES:
#   The upstream feature builder expects `liquidity` and `fdv` columns that
#   crypto bars do not have; they are filled with the quote volume as a
#   shape-compatible stand-in.  Their *values* are meaningless for a liquid
#   crypto instrument, which is why the mining loop injects the ported
#   feature layer (F0..F59) instead of using this builder.
#
# HOW TO APPLY:
#   git apply -p1 /path/to/alphagpt/patch/0003-local-dataset-loader.patch
EOF
emit alphagpt/patch/0003-local-dataset-loader.patch "$WORK/h3" data_loader.py

echo "done"
