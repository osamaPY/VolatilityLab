"""Compare baseline, GARCH, and ML volatility forecasts on a simulated series."""

import math

import numpy as np
import pandas as pd

from volatilitylab import (
    ewma_volatility,
    ewma_volatility_next,
    evaluate,
    evaluate_risk,
    garch_volatility,
    garch_volatility_next,
    historical_volatility,
    historical_volatility_next,
    ml_volatility,
    walk_forward_garch,
)


def simulate_garch(n=2000, *, seed=11):
    """Simulate daily returns and their true conditional volatility."""
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 2e-6, 0.08, 0.90
    variance = omega / (1.0 - alpha - beta)
    returns = np.empty(n)
    true_vol = np.empty(n)
    for i in range(n):
        true_vol[i] = math.sqrt(variance)
        returns[i] = true_vol[i] * rng.normal()
        variance = omega + alpha * returns[i] ** 2 + beta * variance
    index = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(returns, index=index), pd.Series(true_vol, index=index)


def main():
    returns, true_vol = simulate_garch()
    models = {
        "historical 20d": historical_volatility(returns, window=20),
        "historical 60d": historical_volatility(returns, window=60),
        "ewma 0.94": ewma_volatility(returns, decay=0.94, initial_window=30),
        "ewma 0.97": ewma_volatility(returns, decay=0.97, initial_window=30),
        "garch(1,1)": garch_volatility(returns, initial_window=500),
        "garch refit 125d": walk_forward_garch(
            returns, initial_window=500, refit_every=125
        ),
        "gbm refit 125d": ml_volatility(
            returns, model="gbm", initial_window=500, refit_every=125
        ),
        "mlp refit 125d": ml_volatility(
            returns, model="mlp", initial_window=500, refit_every=125
        ),
        "oracle": true_vol,
    }
    forecasts = pd.DataFrame(models).dropna()
    actual = returns.loc[forecasts.index]
    print(
        f"simulated GARCH(1,1): {len(returns)} days, "
        f"all models scored on the same {len(forecasts)} days (daily scale)"
    )
    print(
        f"{'model':<18}{'QLIKE':>10}{'MAE':>10}{'RMSE':>10}"
        f"{'QLoss5%':>10}{'Coverage':>10}"
    )
    for name, forecast in forecasts.items():
        m = evaluate(actual, forecast)
        risk = evaluate_risk(actual, forecast, quantile=0.05)
        print(
            f"{name:<18}{m.qlike:>10.3f}{m.mae:>10.4f}{m.rmse:>10.4f}"
            f"{risk.quantile_loss:>10.4f}{risk.observed_coverage:>10.1%}"
        )
    next_forecasts = {
        "historical 20d": historical_volatility_next(returns, window=20),
        "ewma 0.94": ewma_volatility_next(returns, decay=0.94, initial_window=30),
        "garch(1,1)": garch_volatility_next(returns, initial_window=500),
    }
    print("next-day volatility forecast:")
    for name, value in next_forecasts.items():
        print(f"  {name:<18}{value:.4f}")


if __name__ == "__main__":
    main()
