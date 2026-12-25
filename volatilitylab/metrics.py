"""Forecast accuracy metrics for volatility models."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from scipy.special import xlog1py, xlogy
from scipy.stats import chi2, norm

from .data import validate_index


@dataclass(frozen=True)
class ForecastMetrics:
    n_obs: int
    qlike: float
    mae: float
    rmse: float


@dataclass(frozen=True)
class RiskMetrics:
    n_obs: int
    quantile: float
    quantile_loss: float
    exceedances: int
    expected_coverage: float
    observed_coverage: float
    kupiec_lr: float
    kupiec_pvalue: float


def _aligned_inputs(
    returns: pd.Series, volatility: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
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

    return ret.to_numpy()[mask], vol.to_numpy()[mask]


def evaluate(returns: pd.Series, volatility: pd.Series) -> ForecastMetrics:
    """Compare one-step-ahead volatility forecasts with daily returns.

    Both inputs must be on the same time scale and share an index. Leading
    missing forecasts from model warm-up are skipped; gaps after the first
    forecast are rejected. Realized volatility is proxied by absolute returns
    and realized variance by squared returns.
    """
    r, f = _aligned_inputs(returns, volatility)
    loss = 2.0 * np.log(f) + (r / f) ** 2
    error = np.abs(r) - f
    qlike = float(np.mean(loss))
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    if not (np.isfinite(qlike) and np.isfinite(mae) and np.isfinite(rmse)):
        raise ValueError("non-finite forecast metrics; check forecast scale")
    return ForecastMetrics(n_obs=len(r), qlike=qlike, mae=mae, rmse=rmse)


def _kupiec_lr(exceedances: int, n: int, quantile: float) -> float:
    hit_rate = exceedances / n
    misses = n - exceedances
    log_null = xlogy(exceedances, quantile) + xlog1py(misses, -quantile)
    log_alt = xlogy(exceedances, hit_rate) + xlog1py(misses, -hit_rate)
    return max(0.0, float(2.0 * (log_alt - log_null)))


def evaluate_risk(
    returns: pd.Series, volatility: pd.Series, *, quantile: float = 0.05
) -> RiskMetrics:
    """Score a zero-mean Gaussian Value-at-Risk forecast implied by volatility.

    ``quantile`` is the lower-tail probability in ``(0, 0.5)`` (0.05 by
    default), so the return threshold is ``norm.ppf(quantile) * volatility``.
    A breach is a return strictly below that threshold. Reports the mean
    pinball loss of the quantile, exceedance count and coverage, and Kupiec's
    asymptotic unconditional coverage likelihood-ratio test.
    """
    if isinstance(quantile, bool) or not isinstance(quantile, Real):
        raise TypeError("quantile must be a real number")
    quantile = float(quantile)
    if not (0.0 < quantile < 0.5):
        raise ValueError("quantile must be between 0 and 0.5")

    r, f = _aligned_inputs(returns, volatility)
    threshold = norm.ppf(quantile) * f
    diff = r - threshold
    breaches = diff < 0.0
    quantile_loss = float(np.mean(diff * (quantile - breaches)))
    if not np.isfinite(quantile_loss):
        raise ValueError("non-finite quantile loss; check forecast scale")
    exceedances = int(np.count_nonzero(breaches))
    n = len(r)
    kupiec_lr = _kupiec_lr(exceedances, n, quantile)
    pvalue = float(chi2.sf(kupiec_lr, 1))
    return RiskMetrics(
        n_obs=n,
        quantile=quantile,
        quantile_loss=quantile_loss,
        exceedances=exceedances,
        expected_coverage=1.0 - quantile,
        observed_coverage=1.0 - exceedances / n,
        kupiec_lr=kupiec_lr,
        kupiec_pvalue=pvalue,
    )
