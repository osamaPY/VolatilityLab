"""Machine-learning volatility forecasts from engineered return features."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .estimators import (
    _integer,
    _validate_returns,
    ewma_volatility,
    historical_volatility,
)

_LAGS = 5
_WINDOWS = (5, 10, 21, 63)
_MIN_TRAIN = 100
# Feature warm-up is the longest rolling window; keep at least 100 training rows.
_MIN_WINDOW = max(_WINDOWS) + _MIN_TRAIN
# E[log|Z|] for a standard normal Z is -(gamma + log 2) / 2.
_LOG_SCALE_SHIFT = 0.5 * (float(np.euler_gamma) + math.log(2.0))
# Floor zero absolute returns at 1% of the training mean to keep logs finite.
_ZERO_FLOOR = 0.01
_MODELS = ("gbm", "mlp")


def _feature_frame(values: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Build causal features for each return and return the |r| target."""
    abs_returns = values.abs()
    features = {
        f"abs_lag{lag}": abs_returns.shift(lag)
        for lag in range(1, _LAGS + 1)
    }
    for window in _WINDOWS:
        features[f"vol_{window}"] = historical_volatility(values, window=window)
    features["ewma_94"] = ewma_volatility(values, decay=0.94, initial_window=30)
    features["ewma_97"] = ewma_volatility(values, decay=0.97, initial_window=30)
    return pd.DataFrame(features, index=values.index), abs_returns


def _fit_predict(
    model: str, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    if model == "gbm":
        regressor = HistGradientBoostingRegressor(
            max_iter=100,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=0,
        )
        regressor.fit(x_train, y_train)
        return regressor.predict(x_test)
    if model != "mlp":
        raise ValueError(f"model must be one of {_MODELS}")

    x_scaler = StandardScaler().fit(x_train)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    regressor = MLPRegressor(
        hidden_layer_sizes=(16,),
        solver="adam",
        max_iter=500,
        tol=1e-3,
        random_state=0,
    )
    regressor.fit(
        x_scaler.transform(x_train),
        y_scaler.transform(y_train.reshape(-1, 1)).ravel(),
    )
    scaled = regressor.predict(x_scaler.transform(x_test))
    return y_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()


def ml_volatility(
    returns: pd.Series,
    *,
    model: str = "gbm",
    initial_window: int = 500,
    refit_every: int = 21,
    annualization: int = 1,
) -> pd.Series:
    """Return walk-forward machine-learning one-step-ahead volatility forecasts.

    ``model`` is ``"gbm"`` (histogram gradient boosting) or ``"mlp"`` (a
    single 16-unit hidden layer). Features for period ``t`` use only returns
    strictly before ``t``: absolute-return lags 1 to 5, historical volatility
    over 5, 10, 21, and 63 days, and EWMA volatility with decays 0.94 and 0.97.

    The model is trained on ``log(max(|r[t]|, floor))``, where ``floor`` is
    ``1e-2`` times the mean absolute return of the training window. Under a
    zero-mean Gaussian return model ``E[log|Z|] = -(gamma + log 2) / 2``, so
    forecasts are converted back with ``exp(prediction + (gamma + log 2) / 2)``.
    ``annualization`` scales volatility by ``sqrt(annualization)``.

    The model is refit on an expanding window of all usable feature rows
    strictly before each block, every ``refit_every`` observations, starting
    from the first ``initial_window`` returns (at least 163: 63 feature warm-up
    rows plus 100 training rows). Warm-up entries are NaN.
    """
    values = _validate_returns(returns)
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}")
    annualization = _integer(annualization, "annualization", 1)
    initial_window = _integer(initial_window, "initial_window", _MIN_WINDOW)
    refit_every = _integer(refit_every, "refit_every", 1)
    if len(values) <= initial_window:
        raise ValueError("need more returns than initial_window")

    features, target = _feature_frame(values)
    row_ok = np.isfinite(features).all(axis=1).to_numpy()
    first = int(row_ok.argmax())
    if not row_ok[first:].all():
        raise ValueError("features must not contain non-finite values after warm-up")
    if first >= initial_window:
        raise ValueError("initial_window is too short for the feature warm-up")
    x = features.to_numpy()
    y = target.to_numpy()

    out = np.full(len(values), np.nan)
    scale = math.exp(_LOG_SCALE_SHIFT) * math.sqrt(annualization)
    for start in range(initial_window, len(values), refit_every):
        end = min(start + refit_every, len(values))
        y_train = y[first:start]
        floor = _ZERO_FLOOR * float(np.mean(y_train))
        if not math.isfinite(floor) or floor <= 0.0:
            raise ValueError("returns must have positive scale for ML models")
        log_target = np.log(np.maximum(y_train, floor))
        predictions = _fit_predict(
            model, x[first:start], log_target, x[start:end]
        )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            forecasts = np.exp(predictions) * scale
        if not np.isfinite(forecasts).all() or (forecasts <= 0).any():
            raise ValueError(
                f"{model} volatility forecast is not finite and positive for "
                f"block starting at {values.index[start]}"
            )
        out[start:end] = forecasts
    return pd.Series(out, index=values.index)
