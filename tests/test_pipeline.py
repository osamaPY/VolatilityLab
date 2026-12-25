import numpy as np
import pandas as pd

from volatilitylab import (
    ewma_volatility,
    evaluate,
    historical_volatility,
    log_returns,
)


def test_prices_to_metrics_uses_default_daily_scale():
    rng = np.random.default_rng(3)
    index = pd.bdate_range("2024-01-01", periods=200)
    prices = pd.Series(
        100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, len(index))),
        index=index,
    )
    returns = log_returns(prices)

    for forecast in (
        historical_volatility(returns, window=20),
        ewma_volatility(returns, decay=0.94, initial_window=30),
    ):
        metrics = evaluate(returns, forecast)
        assert metrics.n_obs > 0
        assert 0.001 < metrics.mae < 0.05
        assert np.isfinite(metrics.qlike)
        assert np.isfinite(metrics.rmse)
