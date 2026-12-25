"""Forecast accuracy metrics for volatility models."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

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


@dataclass(frozen=True)
class LossComparison:
    """Mean losses of two forecasts and their Diebold-Mariano comparison.

    ``difference`` is ``mean_a - mean_b``, so it is negative when forecast A
    has the lower loss. ``ci_low`` and ``ci_high`` are the 95% interval for
    that difference.
    """

    mean_a: float
    mean_b: float
    difference: float
    std_error: float
    statistic: float
    pvalue: float
    ci_low: float
    ci_high: float


def _aligned_inputs(
    returns: pd.Series, volatility: pd.Series
) -> tuple[np.ndarray, np.ndarray, pd.Index]:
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

    return ret.to_numpy()[mask], vol.to_numpy()[mask], ret.index[mask]


def _qlike_values(r: np.ndarray, f: np.ndarray) -> np.ndarray:
    return 2.0 * np.log(f) + (r / f) ** 2


def qlike_loss(returns: pd.Series, volatility: pd.Series) -> pd.Series:
    """Return per-observation QLIKE losses on the forecast sample.

    Uses the same alignment rules as ``evaluate``: leading warm-up missing
    forecasts are skipped and gaps after the first forecast are rejected.
    """
    r, f, index = _aligned_inputs(returns, volatility)
    loss = _qlike_values(r, f)
    if not np.isfinite(loss).all():
        raise ValueError("non-finite QLIKE loss; check forecast scale")
    return pd.Series(loss, index=index)


def evaluate(returns: pd.Series, volatility: pd.Series) -> ForecastMetrics:
    """Compare one-step-ahead volatility forecasts with daily returns.

    Both inputs must be on the same time scale and share an index. Leading
    missing forecasts from model warm-up are skipped; gaps after the first
    forecast are rejected. Realized volatility is proxied by absolute returns
    and realized variance by squared returns.
    """
    r, f, _ = _aligned_inputs(returns, volatility)
    loss = _qlike_values(r, f)
    error = np.abs(r) - f
    qlike = float(np.mean(loss))
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    if not (np.isfinite(qlike) and np.isfinite(mae) and np.isfinite(rmse)):
        raise ValueError("non-finite forecast metrics; check forecast scale")
    return ForecastMetrics(n_obs=len(r), qlike=qlike, mae=mae, rmse=rmse)


def _default_hac_lag(n: int) -> int:
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def diebold_mariano(
    loss_a: pd.Series, loss_b: pd.Series, *, max_lag: int | None = None
) -> LossComparison:
    """Compare two forecast loss series with the Diebold-Mariano test.

    ``loss_a`` and ``loss_b`` must be finite Series on the same index from the
    same forecast sample. The loss differential is ``d = loss_a - loss_b``; its
    mean is negative when ``loss_a`` is better (lower loss). The variance of
    the mean is estimated with a Newey-West HAC estimator using Bartlett
    weights and ``max_lag`` lags, which defaults to
    ``floor(4 * (n / 100) ** (2 / 9))``. The statistic is asymptotically
    standard normal under equal predictive accuracy, and ``pvalue`` is the
    two-sided p-value.
    """
    if not isinstance(loss_a, pd.Series) or not isinstance(loss_b, pd.Series):
        raise TypeError("losses must be pandas Series")
    validate_index(loss_a.index)
    if not loss_a.index.equals(loss_b.index):
        raise ValueError("loss series must share an index")
    n = len(loss_a)
    if n < 2:
        raise ValueError("need at least 2 observations")
    a = loss_a.astype(float).to_numpy()
    b = loss_b.astype(float).to_numpy()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("losses must be finite and non-missing")

    if max_lag is None:
        max_lag = _default_hac_lag(n)
    elif isinstance(max_lag, bool) or not isinstance(max_lag, Integral):
        raise TypeError("max_lag must be an integer")
    else:
        max_lag = int(max_lag)
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")
    if max_lag >= n:
        raise ValueError("max_lag must be smaller than the sample size")

    diff = a - b
    mean = float(np.mean(diff))
    centered = diff - mean
    variance = float(np.dot(centered, centered)) / n
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(centered[lag:], centered[:-lag])) / n
        variance += 2.0 * weight * cov
    scale = float(np.max(np.abs(diff)))
    if (
        not math.isfinite(variance)
        or variance <= (1e-12 * scale) ** 2
    ):
        raise ValueError("loss differences have zero variance")

    std_error = math.sqrt(variance / n)
    statistic = mean / std_error
    pvalue = float(2.0 * norm.sf(abs(statistic)))
    half_width = float(norm.ppf(0.975)) * std_error
    return LossComparison(
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        difference=mean,
        std_error=std_error,
        statistic=statistic,
        pvalue=pvalue,
        ci_low=mean - half_width,
        ci_high=mean + half_width,
    )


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

    r, f, _ = _aligned_inputs(returns, volatility)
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
