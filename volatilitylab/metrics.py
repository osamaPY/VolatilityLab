"""Forecast accuracy metrics for volatility models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import validate_index


@dataclass(frozen=True)
class ForecastMetrics:
    n_obs: int
    qlike: float
    mae: float
    rmse: float


def evaluate(returns: pd.Series, volatility: pd.Series) -> ForecastMetrics:
    """Compare one-step-ahead volatility forecasts with daily returns.

    Both inputs must be on the same time scale and share an index. Leading
    missing forecasts from model warm-up are skipped; gaps after the first
    forecast are rejected. Realized volatility is proxied by absolute returns
    and realized variance by squared returns.
    """
    if not isinstance(returns, pd.Series) or not isinstance(volatility, pd.Series):
        raise TypeError("returns and volatility must be pandas Series")
    ret = returns.astype(float)
    vol = volatility.astype(float)
    validate_index(ret.index)
    if not ret.index.equals(vol.index):
        raise ValueError("returns and volatility must share an index")
    if not np.isfinite(ret).all():
        raise ValueError("returns must be finite and non-missing")
    if np.isinf(vol).any():
        raise ValueError("volatility forecasts must be finite or missing")

    mask = vol.notna().to_numpy()
    if not mask.any():
        raise ValueError("no overlapping forecast observations")
    first = int(mask.argmax())
    if not mask[first:].all():
        raise ValueError("volatility forecasts must not have gaps after warm-up")
    if (vol.to_numpy()[mask] <= 0).any():
        raise ValueError("volatility forecasts must be positive")

    r = ret.to_numpy()[mask]
    f = vol.to_numpy()[mask]
    loss = 2.0 * np.log(f) + (r / f) ** 2
    error = np.abs(r) - f
    qlike = float(np.mean(loss))
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    if not (np.isfinite(qlike) and np.isfinite(mae) and np.isfinite(rmse)):
        raise ValueError("non-finite forecast metrics; check forecast scale")
    return ForecastMetrics(n_obs=len(r), qlike=qlike, mae=mae, rmse=rmse)
