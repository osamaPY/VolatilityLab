"""GARCH(1,1) volatility forecasts."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from .estimators import _integer, _validate_returns

_MIN_OBS = 100
_BOUNDS = [(-30.0, 5.0), (-15.0, 15.0), (-15.0, 15.0)]
_STARTS = [(0.95, 0.10), (0.70, 0.50)]


@dataclass(frozen=True)
class GarchFit:
    """Constant-mean GARCH(1,1) fit.

    ``mu`` is the sample mean used to center the returns, not a jointly
    optimized parameter. ``omega`` is in squared-return units; ``alpha`` and
    ``beta`` are dimensionless. ``loglik`` is the full Gaussian log-likelihood
    conditional on the fixed initial variance, so it can be compared across
    models on the same returns.
    """

    mu: float
    omega: float
    alpha: float
    beta: float
    loglik: float
    n_obs: int


def _variance_path(
    squared_errors: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    seed: float,
) -> np.ndarray:
    variance = np.empty(len(squared_errors))
    variance[0] = seed
    for t in range(1, len(squared_errors)):
        variance[t] = (
            omega + alpha * squared_errors[t - 1] + beta * variance[t - 1]
        )
    return variance


def _loglik(
    squared_errors: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    seed: float,
) -> float:
    variance = _variance_path(squared_errors, omega, alpha, beta, seed)
    if not np.isfinite(variance).all() or (variance <= 0).any():
        return -math.inf
    return -0.5 * float(np.sum(np.log(variance) + squared_errors / variance))


def _unpack(theta: np.ndarray) -> tuple[float, float, float]:
    omega = math.exp(float(theta[0]))
    persistence = float(expit(theta[1]))
    share = float(expit(theta[2]))
    return omega, persistence * share, persistence * (1.0 - share)


def fit_garch(returns: pd.Series) -> GarchFit:
    """Fit a constant-mean GARCH(1,1) by Gaussian quasi-maximum likelihood.

    Returns are centered by their sample mean and scaled to unit variance for
    the optimization, so the fit is invariant to return units. ``omega``,
    ``alpha``, and ``beta`` are constrained to be positive with
    ``alpha + beta < 1`` through a smooth reparameterization. Requires at
    least 100 observations.
    """
    values = _validate_returns(returns)
    if len(values) < _MIN_OBS:
        raise ValueError(f"need at least {_MIN_OBS} returns to fit GARCH")
    r = values.to_numpy()
    mu = float(np.mean(r))
    errors = r - mu
    seed = float(np.mean(errors**2))
    if np.ptp(r) == 0.0 or not math.isfinite(seed) or seed <= 0.0:
        raise ValueError("returns must have positive finite variance")

    scale = math.sqrt(seed)
    squared_errors = (errors / scale) ** 2

    best = None
    message = "no finite objective"
    for persistence, share in _STARTS:
        start = np.array(
            [
                math.log(1.0 - persistence),
                logit(persistence),
                logit(share),
            ]
        )

        def objective(theta: np.ndarray) -> float:
            omega, alpha, beta = _unpack(theta)
            return -_loglik(squared_errors, omega, alpha, beta, 1.0)

        result = minimize(objective, start, method="L-BFGS-B", bounds=_BOUNDS)
        message = result.message
        if (
            result.success
            and np.isfinite(result.fun)
            and (best is None or result.fun < best.fun)
        ):
            best = result
    if best is None:
        raise RuntimeError(f"GARCH fit failed: {message}")

    omega, alpha, beta = _unpack(best.x)
    n = len(r)
    loglik = (
        -0.5 * n * math.log(2.0 * math.pi)
        - n * math.log(scale)
        - float(best.fun)
    )
    return GarchFit(
        mu=mu,
        omega=omega * seed,
        alpha=alpha,
        beta=beta,
        loglik=loglik,
        n_obs=n,
    )


def garch_volatility(
    returns: pd.Series,
    *,
    initial_window: int = 500,
    annualization: int = 1,
) -> pd.Series:
    """Return GARCH(1,1) one-step-ahead volatility forecasts.

    The model is fit on the first ``initial_window`` returns (at least 100) and
    its parameters are held fixed. From there, each forecast uses the actual
    returns strictly before it in the variance recursion. Warm-up entries are
    NaN.
    """
    values = _validate_returns(returns)
    annualization = _integer(annualization, "annualization", 1)
    initial_window = _integer(initial_window, "initial_window", _MIN_OBS)
    if len(values) <= initial_window:
        raise ValueError("need more returns than initial_window")

    fit = fit_garch(values.iloc[:initial_window])
    errors = values.to_numpy() - fit.mu
    squared_errors = errors**2
    seed = float(np.mean(squared_errors[:initial_window]))
    variance = _variance_path(
        squared_errors, fit.omega, fit.alpha, fit.beta, seed
    )
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("GARCH variance forecast is not positive and finite")
    variance[:initial_window] = np.nan
    out = np.sqrt(variance) * math.sqrt(annualization)
    return pd.Series(out, index=values.index)
