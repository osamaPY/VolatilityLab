"""Volatility forecasting baselines and evaluation."""

from .data import log_returns
from .estimators import ewma_volatility, historical_volatility
from .metrics import ForecastMetrics, evaluate

__all__ = [
    "ForecastMetrics",
    "ewma_volatility",
    "evaluate",
    "historical_volatility",
    "log_returns",
]
