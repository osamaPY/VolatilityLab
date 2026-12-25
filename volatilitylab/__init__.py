"""Volatility forecasting baselines and evaluation."""

from .data import log_returns
from .estimators import ewma_volatility, historical_volatility
from .garch import GarchFit, fit_garch, garch_volatility
from .metrics import ForecastMetrics, evaluate

__all__ = [
    "ForecastMetrics",
    "GarchFit",
    "ewma_volatility",
    "evaluate",
    "fit_garch",
    "garch_volatility",
    "historical_volatility",
    "log_returns",
]
