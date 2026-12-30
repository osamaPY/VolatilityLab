import math

import numpy as np
import pandas as pd
import pytest

from volatilitylab import (
    ewma_volatility,
    ewma_volatility_next,
    garch_volatility,
    garch_volatility_next,
    historical_volatility,
    historical_volatility_next,
)
from volatilitylab.garch import fit_garch


def _series(values):
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=index)


def _with_next(returns, value):
    next_index = pd.bdate_range(returns.index[-1], periods=2)[1:]
    return pd.concat(
        [returns, pd.Series([value], index=next_index)]
    )


def test_historical_next_matches_trailing_std_and_appended_forecast():
    returns = _series([0.01, -0.02, 0.015, -0.01, 0.03, 0.005])

    result = historical_volatility_next(returns, window=3, annualization=252)

    expected = float(np.std(returns.iloc[-3:].to_numpy(), ddof=1) * math.sqrt(252))
    assert result == pytest.approx(expected)
    appended = historical_volatility(_with_next(returns, 0.9), window=3, annualization=252)
    assert result == pytest.approx(appended.iloc[-1])


def test_historical_next_accepts_exact_window():
    returns = _series([0.01, -0.02, 0.015])

    result = historical_volatility_next(returns, window=3)

    assert result == pytest.approx(float(np.std(returns.to_numpy(), ddof=1)))


def test_historical_next_rejects_insufficient_history():
    with pytest.raises(ValueError, match="at least window returns"):
        historical_volatility_next(_series([0.01, 0.02]), window=3)


def test_ewma_next_matches_manual_recursion_and_appended_forecast():
    returns = _series([0.01, -0.02, 0.015, -0.01, 0.03, 0.005])

    result = ewma_volatility_next(returns, decay=0.9, initial_window=3, annualization=252)

    variance = float(np.mean(returns.iloc[:3].to_numpy() ** 2))
    for value in returns.iloc[3:]:
        variance = 0.9 * variance + 0.1 * float(value) ** 2
    assert result == pytest.approx(math.sqrt(variance) * math.sqrt(252))
    appended = ewma_volatility(
        _with_next(returns, 0.9), decay=0.9, initial_window=3, annualization=252
    )
    assert result == pytest.approx(appended.iloc[-1])


def test_ewma_next_accepts_exact_initial_window():
    returns = _series([0.01, -0.02, 0.015])

    result = ewma_volatility_next(returns, decay=0.9, initial_window=3)

    expected = math.sqrt(float(np.mean(returns.to_numpy() ** 2)))
    assert result == pytest.approx(expected)


def test_ewma_next_constant_returns():
    returns = _series([0.02] * 8)

    result = ewma_volatility_next(returns, decay=0.94, initial_window=3, annualization=252)

    assert result == pytest.approx(0.02 * math.sqrt(252))


def test_ewma_next_rejects_short_series():
    with pytest.raises(ValueError, match="at least initial_window returns"):
        ewma_volatility_next(_series([0.01, 0.02]), initial_window=3)


@pytest.mark.parametrize("decay", [0.0, 1.0, 1.5, np.nan])
def test_ewma_next_rejects_invalid_decay(decay):
    with pytest.raises(ValueError, match="decay"):
        ewma_volatility_next(_series([0.01, 0.02, 0.03]), decay=decay, initial_window=2)


def test_ewma_next_rejects_non_numeric_decay():
    with pytest.raises(TypeError, match="decay"):
        ewma_volatility_next(_series([0.01, 0.02, 0.03]), decay="0.94")


def test_ewma_next_rejects_bad_initial_window():
    with pytest.raises(ValueError, match="at least 2"):
        ewma_volatility_next(_series([0.01, 0.02, 0.03]), initial_window=1)
    with pytest.raises(TypeError, match="initial_window"):
        ewma_volatility_next(_series([0.01, 0.02, 0.03]), initial_window=2.0)


@pytest.mark.parametrize(
    "estimator",
    [historical_volatility_next, ewma_volatility_next, garch_volatility_next],
)
def test_next_forecasts_reject_non_series(estimator):
    with pytest.raises(TypeError, match="Series"):
        estimator(np.array([0.01, 0.02, 0.03]))


def _garch_returns(n=120, seed=3):
    rng = np.random.default_rng(seed)
    return _series(rng.normal(0.0, 0.01, n))


def test_garch_next_matches_manual_recurrence_and_appended_forecast():
    returns = _garch_returns()
    initial_window = 100

    result = garch_volatility_next(returns, initial_window=initial_window)

    fit = fit_garch(returns.iloc[:initial_window])
    squared_errors = (returns.to_numpy() - fit.mu) ** 2
    variance = float(np.mean(squared_errors[:initial_window]))
    for t in range(1, len(squared_errors)):
        variance = fit.omega + fit.alpha * squared_errors[t - 1] + fit.beta * variance
    expected = math.sqrt(
        fit.omega + fit.alpha * squared_errors[-1] + fit.beta * variance
    )
    assert result == pytest.approx(expected)

    appended_a = garch_volatility(
        _with_next(returns, 0.5), initial_window=initial_window
    ).iloc[-1]
    appended_b = garch_volatility(
        _with_next(returns, -0.2), initial_window=initial_window
    ).iloc[-1]
    assert result == pytest.approx(appended_a)
    assert result == pytest.approx(appended_b)


def test_garch_next_accepts_exact_initial_window():
    returns = _garch_returns(n=100)

    result = garch_volatility_next(returns, initial_window=100, annualization=252)

    fit = fit_garch(returns)
    squared_errors = (returns.to_numpy() - fit.mu) ** 2
    variance = float(np.mean(squared_errors))
    for t in range(1, len(squared_errors)):
        variance = fit.omega + fit.alpha * squared_errors[t - 1] + fit.beta * variance
    expected = math.sqrt(
        fit.omega + fit.alpha * squared_errors[-1] + fit.beta * variance
    ) * math.sqrt(252)
    assert result == pytest.approx(expected)


def test_garch_next_rejects_insufficient_history():
    with pytest.raises(ValueError, match="at least initial_window returns"):
        garch_volatility_next(_garch_returns(n=100), initial_window=101)


def test_garch_next_rejects_constant_returns():
    with pytest.raises(ValueError, match="variance"):
        garch_volatility_next(_series([0.01] * 100), initial_window=100)


def test_garch_next_rejects_bad_annualization_and_window():
    returns = _garch_returns()
    with pytest.raises(ValueError, match="annualization"):
        garch_volatility_next(returns, initial_window=100, annualization=0)
    with pytest.raises(ValueError, match="at least 100"):
        garch_volatility_next(returns, initial_window=50)


def test_garch_next_fit_failure_names_window_end(monkeypatch):
    returns = _garch_returns()

    def fail(_returns):
        raise RuntimeError("no finite objective")

    monkeypatch.setattr("volatilitylab.garch.fit_garch", fail)
    with pytest.raises(RuntimeError, match=f"{returns.index[99].date()}"):
        garch_volatility_next(returns, initial_window=100)
