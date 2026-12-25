import math

import numpy as np
import pandas as pd
import pytest

from volatilitylab import ewma_volatility, historical_volatility


def _series(values, index=None):
    if index is None:
        index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=index)


def test_historical_volatility_matches_manual_rolling_std():
    returns = _series([0.01, -0.02, 0.015, -0.01, 0.03, 0.005])

    result = historical_volatility(returns, window=3, annualization=252)

    assert result.iloc[:3].isna().all()
    for pos in range(3, len(returns)):
        window = returns.iloc[pos - 3 : pos].to_numpy()
        expected = float(np.std(window, ddof=1) * math.sqrt(252))
        assert result.iloc[pos] == pytest.approx(expected)


def test_default_annualization_is_daily():
    returns = _series([0.01, -0.02, 0.015, -0.01, 0.03, 0.005])

    hist = historical_volatility(returns, window=3)
    emwa = ewma_volatility(returns, initial_window=3)

    pd.testing.assert_series_equal(hist, historical_volatility(returns, window=3, annualization=1))
    pd.testing.assert_series_equal(emwa, ewma_volatility(returns, initial_window=3, annualization=1))
    assert hist.name is None


def test_ewma_volatility_matches_manual_recursion():
    returns = _series([0.01, -0.02, 0.015, -0.01, 0.03, 0.005])

    result = ewma_volatility(returns, decay=0.9, initial_window=3, annualization=1)

    assert result.iloc[:3].isna().all()
    variance = float(np.mean(returns.iloc[:3].to_numpy() ** 2))
    for pos in range(3, len(returns)):
        assert result.iloc[pos] == pytest.approx(math.sqrt(variance))
        variance = 0.9 * variance + 0.1 * float(returns.iloc[pos]) ** 2


@pytest.mark.parametrize(
    "estimator, kwargs",
    [
        (historical_volatility, {"window": 3}),
        (ewma_volatility, {"initial_window": 3, "decay": 0.9}),
    ],
)
def test_forecasts_are_causal(estimator, kwargs):
    rng = np.random.default_rng(42)
    returns = _series(rng.normal(0.0, 0.01, 20))
    baseline = estimator(returns, **kwargs)

    for cut in range(4, len(returns)):
        altered = returns.copy()
        altered.iloc[cut:] += 0.5
        changed = estimator(altered, **kwargs)

        pd.testing.assert_series_equal(baseline.iloc[: cut + 1], changed.iloc[: cut + 1])
        if cut + 1 < len(returns):
            assert baseline.iloc[cut + 1] != pytest.approx(changed.iloc[cut + 1])


def test_ewma_constant_returns_give_constant_volatility():
    returns = _series([0.02] * 8)

    result = ewma_volatility(returns, decay=0.94, initial_window=3, annualization=252).dropna()

    assert len(result) == 5
    expected = 0.02 * math.sqrt(252)
    np.testing.assert_allclose(result.to_numpy(), np.full(len(result), expected))


def test_ewma_higher_decay_keeps_shock_longer():
    returns = _series([0.0] * 4 + [0.10] + [0.0] * 16)

    slow = ewma_volatility(returns, decay=0.98, initial_window=3, annualization=1)
    fast = ewma_volatility(returns, decay=0.80, initial_window=3, annualization=1)

    # fast model reacts more to the shock but forgets it sooner
    assert fast.iloc[5] > slow.iloc[5]
    assert slow.iloc[18] > fast.iloc[18]


@pytest.mark.parametrize("estimator", [historical_volatility, ewma_volatility])
def test_rejects_non_series(estimator):
    with pytest.raises(TypeError, match="Series"):
        estimator(np.array([0.01, 0.02, 0.03]))


@pytest.mark.parametrize("estimator", [historical_volatility, ewma_volatility])
def test_rejects_non_finite_returns(estimator):
    with pytest.raises(ValueError, match="finite"):
        estimator(_series([0.01, np.nan, 0.02, 0.03]))


@pytest.mark.parametrize("estimator", [historical_volatility, ewma_volatility])
def test_rejects_non_datetime_index(estimator):
    with pytest.raises(ValueError, match="timestamps"):
        estimator(pd.Series([0.01, 0.02, 0.03, 0.04]))


@pytest.mark.parametrize("estimator", [historical_volatility, ewma_volatility])
def test_rejects_unsorted_index(estimator):
    index = pd.DatetimeIndex(["2024-01-04", "2024-01-03", "2024-01-02", "2024-01-01"])
    with pytest.raises(ValueError, match="ascending"):
        estimator(_series([0.01, -0.03, 0.02, 0.04], index=index))


@pytest.mark.parametrize("estimator", [historical_volatility, ewma_volatility])
def test_rejects_duplicate_timestamps(estimator):
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03"])
    with pytest.raises(ValueError, match="duplicate"):
        estimator(_series([0.01, -0.03, 0.02, 0.04], index=index))


@pytest.mark.parametrize("estimator", [historical_volatility, ewma_volatility])
@pytest.mark.parametrize("annualization", [0, -1])
def test_rejects_non_positive_annualization(estimator, annualization):
    with pytest.raises(ValueError, match="annualization"):
        estimator(_series([0.01, 0.02, 0.03]), annualization=annualization)


@pytest.mark.parametrize("estimator", [historical_volatility, ewma_volatility])
def test_rejects_non_integer_annualization(estimator):
    with pytest.raises(TypeError, match="annualization"):
        estimator(_series([0.01, 0.02, 0.03]), annualization=252.0)


def test_historical_volatility_rejects_insufficient_history():
    with pytest.raises(ValueError, match="more returns than window"):
        historical_volatility(_series([0.01, 0.02, 0.03]), window=3)


@pytest.mark.parametrize("window", [1, 0, -3])
def test_historical_volatility_rejects_small_window(window):
    with pytest.raises(ValueError, match="at least 2"):
        historical_volatility(_series([0.01, 0.02, 0.03]), window=window)


def test_historical_volatility_rejects_non_integer_window():
    with pytest.raises(TypeError, match="window"):
        historical_volatility(_series([0.01, 0.02, 0.03]), window=2.0)


@pytest.mark.parametrize("decay", [0.0, 1.0, 1.5, np.nan])
def test_ewma_rejects_invalid_decay(decay):
    with pytest.raises(ValueError, match="decay"):
        ewma_volatility(_series([0.01, 0.02, 0.03]), decay=decay)


def test_ewma_rejects_non_numeric_decay():
    with pytest.raises(TypeError, match="decay"):
        ewma_volatility(_series([0.01, 0.02, 0.03]), decay="0.94")


def test_ewma_rejects_short_series():
    with pytest.raises(ValueError, match="initial_window"):
        ewma_volatility(_series([0.01, 0.02, 0.03]), initial_window=3)


def test_ewma_rejects_small_initial_window():
    with pytest.raises(ValueError, match="at least 2"):
        ewma_volatility(_series([0.01, 0.02, 0.03, 0.04]), initial_window=1)


def test_ewma_rejects_non_integer_initial_window():
    with pytest.raises(TypeError, match="initial_window"):
        ewma_volatility(_series([0.01, 0.02, 0.03, 0.04]), initial_window=2.0)
