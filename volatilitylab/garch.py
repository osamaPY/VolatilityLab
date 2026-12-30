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


def _garch_forecasts(
    returns: pd.Series,
    *,
    initial_window: int,
    refit_every: int | None,
    annualization: int,
) -> pd.Series:
    values = _validate_returns(returns)
    annualization = _integer(annualization, "annualization", 1)
    initial_window = _integer(initial_window, "initial_window", _MIN_OBS)
    if len(values) <= initial_window:
        raise ValueError("need more returns than initial_window")

    r = values.to_numpy()
    out = np.full(len(r), np.nan)
    scale = math.sqrt(annualization)
    step = len(r) if refit_every is None else refit_every
    for start in range(initial_window, len(r), step):
        end = min(start + step, len(r))
        try:
            fit = fit_garch(values.iloc[:start])
        except RuntimeError as exc:
            raise RuntimeError(
                f"GARCH fit failed for window ending at "
                f"{values.index[start - 1]}: {exc}"
            ) from exc
        squared_errors = (r[:end] - fit.mu) ** 2
        seed = float(np.mean(squared_errors[:start]))
        variance = _variance_path(
            squared_errors, fit.omega, fit.alpha, fit.beta, seed
        )
        if not np.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError(
                "GARCH variance forecast is not positive and finite for "
                f"window ending at {values.index[start - 1]}"
            )
        out[start:end] = np.sqrt(variance[start:end]) * scale
    return pd.Series(out, index=values.index)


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
    return _garch_forecasts(
        returns,
        initial_window=initial_window,
        refit_every=None,
        annualization=annualization,
    )


def garch_volatility_next(
    returns: pd.Series,
    *,
    initial_window: int = 500,
    annualization: int = 1,
) -> float:
    """Forecast volatility for the period after the last return.

    Fits GARCH(1,1) on the first ``initial_window`` returns (at least 100),
    like ``garch_volatility``, and filters every return before the forecast.
    """
    values = _validate_returns(returns)
    annualization = _integer(annualization, "annualization", 1)
    initial_window = _integer(initial_window, "initial_window", _MIN_OBS)
    if len(values) < initial_window:
        raise ValueError("need at least initial_window returns")
    try:
        fit = fit_garch(values.iloc[:initial_window])
    except RuntimeError as exc:
        raise RuntimeError(
            f"GARCH fit failed for window ending at "
            f"{values.index[initial_window - 1]}: {exc}"
        ) from exc
    squared_errors = (values.to_numpy() - fit.mu) ** 2
    seed = float(np.mean(squared_errors[:initial_window]))
    variance = _variance_path(
        squared_errors, fit.omega, fit.alpha, fit.beta, seed
    )
    next_variance = (
        fit.omega + fit.alpha * squared_errors[-1] + fit.beta * variance[-1]
    )
    if not math.isfinite(next_variance) or next_variance <= 0.0:
        raise ValueError(
            "GARCH variance forecast is not positive and finite for "
            f"window ending at {values.index[initial_window - 1]}"
        )
    return math.sqrt(next_variance) * math.sqrt(annualization)


def walk_forward_garch(
    returns: pd.Series,
    *,
    initial_window: int = 500,
    refit_every: int = 21,
    annualization: int = 1,
) -> pd.Series:
    """Return walk-forward GARCH(1,1) one-step-ahead volatility forecasts.

    Parameters are refit on an expanding window of all returns strictly before
    each block, every ``refit_every`` observations, starting from the first
    ``initial_window`` returns (at least 100). At each refit the residual mean
    and variance history are recomputed with the new parameters. Within a block
    the parameters are held fixed and the variance recursion uses the realized
    returns before each forecast, so no forecast sees the return it predicts.
    Warm-up entries are NaN.
    """
    refit_every = _integer(refit_every, "refit_every", 1)
    return _garch_forecasts(
        returns,
        initial_window=initial_window,
        refit_every=refit_every,
        annualization=annualization,
    )
