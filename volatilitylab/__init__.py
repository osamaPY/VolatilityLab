"""Volatility forecasting baselines and evaluation."""

from .data import log_returns
from .estimators import (
    ewma_volatility,
    ewma_volatility_next,
    historical_volatility,
    historical_volatility_next,
)
from .garch import (
    GarchFit,
    fit_garch,
    garch_volatility,
    garch_volatility_next,
    walk_forward_garch,
)
from .metrics import (
    ForecastMetrics,
    LossComparison,
    RiskMetrics,
    diebold_mariano,
    evaluate,
    evaluate_risk,
    qlike_loss,
)
from .ml import ml_volatility

__all__ = [
    "ForecastMetrics",
    "GarchFit",
    "LossComparison",
    "RiskMetrics",
    "diebold_mariano",
    "ewma_volatility",
    "ewma_volatility_next",
    "evaluate",
    "evaluate_risk",
    "fit_garch",
    "garch_volatility",
    "garch_volatility_next",
    "historical_volatility",
    "historical_volatility_next",
    "log_returns",
    "ml_volatility",
    "qlike_loss",
    "walk_forward_garch",
]
