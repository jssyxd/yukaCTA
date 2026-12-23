"""Helper module that RD-Agent's factor code imports to write ``result.h5``.

pandas cannot store a tz-aware MultiIndex in HDF5 (``NotImplementedError:
Saving a MultiIndex with an extension dtype is not supported``), and the LLM
does not know that.  This module is copied into the factor data folder, so it
is symlinked into the factor workspace and can simply be imported::

    from crypto_factor_io import save_result
"""

from __future__ import annotations

import pandas as pd


def naive_utc(index):
    """Return the index as a naive-UTC DatetimeIndex."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def save_result(df, name=None, path="result.h5"):
    """Write the factor frame to ``result.h5`` -- index ``(datetime, instrument)``, one column.

    Parameters
    ----------
    df:
        DataFrame indexed by ``(datetime, instrument)`` (or with those two as
        columns) holding exactly one column: the factor value.
    name:
        Optional column name; defaults to the existing single column name.
    path:
        Output path; RD-Agent expects ``result.h5`` next to the factor script.
    """
    out = df.copy()
    if not isinstance(out.index, pd.MultiIndex):
        if {"datetime", "instrument"} <= set(out.columns):
            out = out.set_index(["datetime", "instrument"])
        else:
            raise ValueError("expected a (datetime, instrument) MultiIndex")
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[-1] for c in out.columns]
    if name is not None:
        out = out.iloc[:, :1]
        out.columns = [name]
    out.index = pd.MultiIndex.from_arrays(
        [
            naive_utc(out.index.get_level_values("datetime")),
            out.index.get_level_values("instrument"),
        ],
        names=["datetime", "instrument"],
    )
    out = out.sort_index()
    out.to_hdf(path, key="data", mode="w")
    return out
