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


def historical_volatility_next(
    returns: pd.Series,
    window: int = 20,
    *,
    annualization: int = 1,
) -> float:
    """Forecast volatility for the period after the last return.

    Uses the sample standard deviation (``ddof=1``) of the trailing
    ``window`` returns, matching ``historical_volatility``.
    """
    values = _validate_returns(returns)
    annualization = _integer(annualization, "annualization", 1)
    window = _integer(window, "window", 2)
    if len(values) < window:
        raise ValueError("need at least window returns")
    trailing = values.iloc[-window:].std(ddof=1)
    return float(trailing * math.sqrt(annualization))


def _ewma_settings(returns, decay, initial_window, annualization):
    values = _validate_returns(returns)
    annualization = _integer(annualization, "annualization", 1)
    initial_window = _integer(initial_window, "initial_window", 2)
    if isinstance(decay, bool) or not isinstance(
        decay, (int, float, Integral, np.floating)
    ):
        raise TypeError("decay must be a number")
    decay = float(decay)
    if not (0.0 < decay < 1.0):
        raise ValueError("decay must be between 0 and 1")
    return values, decay, initial_window, math.sqrt(annualization)


def _ewma_variances(values, decay, initial_window):
    r = values.to_numpy()
    variance = float(np.mean(r[:initial_window] ** 2))
    out = np.full(len(r), np.nan)
    for i in range(initial_window, len(r)):
        out[i] = variance
        variance = decay * variance + (1.0 - decay) * r[i] ** 2
    return out, variance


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
    values, decay, initial_window, scale = _ewma_settings(
        returns, decay, initial_window, annualization
    )
    if len(values) <= initial_window:
        raise ValueError("need more returns than initial_window")

    variances, _ = _ewma_variances(values, decay, initial_window)
    return pd.Series(np.sqrt(variances) * scale, index=values.index)


def ewma_volatility_next(
    returns: pd.Series,
    *,
    decay: float = 0.94,
    initial_window: int = 30,
    annualization: int = 1,
) -> float:
    """Forecast volatility for the period after the last return.

    Seeds variance from the first ``initial_window`` returns and updates it
    through every return, matching ``ewma_volatility``.
    """
    values, decay, initial_window, scale = _ewma_settings(
        returns, decay, initial_window, annualization
    )
    if len(values) < initial_window:
        raise ValueError("need at least initial_window returns")
    _, variance = _ewma_variances(values, decay, initial_window)
    return float(math.sqrt(variance) * scale)
