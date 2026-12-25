"""One-step-ahead volatility forecasts from return history."""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np
import pandas as pd

from .data import validate_index


def _validate_returns(returns: pd.Series) -> pd.Series:
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    validate_index(returns.index)
    values = returns.astype(float)
    if not np.isfinite(values).all():
        raise ValueError("returns must be finite and non-missing")
    return values


def _integer(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def historical_volatility(
    returns: pd.Series,
    window: int = 20,
    *,
    annualization: int = 1,
) -> pd.Series:
    """Return rolling one-step-ahead volatility forecasts.

    The forecast for period ``t`` uses the sample mean and standard deviation
    of the trailing ``window`` returns strictly before ``t``. Warm-up entries
    are NaN.
    """
    values = _validate_returns(returns)
    annualization = _integer(annualization, "annualization", 1)
    window = _integer(window, "window", 2)
    if len(values) <= window:
        raise ValueError("need more returns than window")

    forecasts = values.rolling(window=window, min_periods=window).std(ddof=1).shift(1)
    return (forecasts * math.sqrt(annualization)).rename(None)


def ewma_volatility(
    returns: pd.Series,
    *,
    decay: float = 0.94,
    initial_window: int = 30,
    annualization: int = 1,
) -> pd.Series:
    """Return RiskMetrics-style EWMA one-step-ahead volatility forecasts.

    Variance is seeded from the mean squared return over the first
    ``initial_window`` observations and then updated with
    ``var = decay * var + (1 - decay) * r**2`` after each return. Forecasts
    start at the first observation after the seed window.
    """
    values = _validate_returns(returns)
    annualization = _integer(annualization, "annualization", 1)
    initial_window = _integer(initial_window, "initial_window", 2)
    if isinstance(decay, bool) or not isinstance(decay, (int, float, Integral, np.floating)):
        raise TypeError("decay must be a number")
    decay = float(decay)
    if not (0.0 < decay < 1.0):
        raise ValueError("decay must be between 0 and 1")
    if len(values) <= initial_window:
        raise ValueError("need more returns than initial_window")

    r = values.to_numpy()
    variance = float(np.mean(r[:initial_window] ** 2))
    scale = math.sqrt(annualization)
    out = np.full(len(r), np.nan)
    for i in range(initial_window, len(r)):
        out[i] = math.sqrt(variance) * scale
        variance = decay * variance + (1.0 - decay) * r[i] ** 2
    return pd.Series(out, index=values.index)
