"""Price input validation and return computation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_index(index: pd.Index) -> None:
    """Check that a time index is sorted and has no missing or duplicate stamps."""
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("input must be indexed by timestamps")
    if index.hasnans:
        raise ValueError("timestamps must not be missing")
    if not index.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted ascending")
    if index.has_duplicates:
        raise ValueError("timestamps must not contain duplicates")


def log_returns(prices: pd.Series | pd.DataFrame) -> pd.Series:
    """Return log returns from a clean close-price series.

    Accepts a Series of close prices or a DataFrame with a single ``close``
    column. The first observation is dropped because it has no previous close.
    """
    if isinstance(prices, pd.DataFrame):
        if "close" not in prices.columns:
            raise ValueError("prices DataFrame must have a 'close' column")
        close = prices["close"]
        if isinstance(close, pd.DataFrame):
            raise ValueError("prices DataFrame must have exactly one 'close' column")
        series = close
    elif isinstance(prices, pd.Series):
        series = prices
    else:
        raise TypeError("prices must be a pandas Series or DataFrame")

    validate_index(series.index)

    clean = series.astype(float)
    if not np.isfinite(clean).all():
        raise ValueError("prices must be finite and non-missing")
    if (clean <= 0).any():
        raise ValueError("prices must be strictly positive")
    if len(clean) < 2:
        raise ValueError("need at least two prices to compute returns")

    return np.log(clean).diff().iloc[1:].rename(None)
