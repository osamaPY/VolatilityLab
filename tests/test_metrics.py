import math

import numpy as np
import pandas as pd
import pytest

from volatilitylab import evaluate


def _series(values):
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=index)


def test_evaluate_matches_manual_formulas():
    returns = _series([0.02, -0.01, 0.015])
    forecasts = _series([0.01, 0.02, 0.03])

    result = evaluate(returns, forecasts)

    expected_qlike = (
        2.0 * math.log(0.01) + 4.0
        + 2.0 * math.log(0.02) + 0.25
        + 2.0 * math.log(0.03) + 0.25
    ) / 3.0
    assert result.n_obs == 3
    assert result.qlike == pytest.approx(expected_qlike)
    assert result.mae == pytest.approx(0.035 / 3.0)
    assert result.rmse == pytest.approx(math.sqrt(0.000425 / 3.0))


def test_evaluate_unit_variance():
    result = evaluate(_series([1.0, -1.0]), _series([1.0, 1.0]))

    assert result.n_obs == 2
    assert result.qlike == pytest.approx(1.0)
    assert result.mae == 0.0
    assert result.rmse == 0.0


def test_evaluate_skips_leading_warmup_forecasts():
    returns = _series([0.02, -0.01, 0.015, 0.005])
    forecasts = _series([np.nan, np.nan, 0.02, 0.01])

    result = evaluate(returns, forecasts)
    expected = evaluate(returns.iloc[2:], forecasts.iloc[2:])

    assert result == expected
    assert result.n_obs == 2


@pytest.mark.parametrize(
    "forecasts",
    [
        [0.01, np.nan, 0.02, 0.01],
        [0.01, 0.02, 0.01, np.nan],
    ],
)
def test_evaluate_rejects_gaps_after_warmup(forecasts):
    returns = _series([0.02, -0.01, 0.015, 0.005])

    with pytest.raises(ValueError, match="gaps after warm-up"):
        evaluate(returns, _series(forecasts))


def test_evaluate_rejects_mismatched_index():
    returns = _series([0.02, -0.01, 0.015])
    forecasts = pd.Series([0.01, 0.02, 0.03], index=pd.bdate_range("2024-02-01", periods=3))

    with pytest.raises(ValueError, match="share an index"):
        evaluate(returns, forecasts)


def test_evaluate_rejects_unsorted_index():
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-01"])
    returns = pd.Series([0.02, -0.01], index=index)
    forecasts = pd.Series([0.01, 0.02], index=index)

    with pytest.raises(ValueError, match="ascending"):
        evaluate(returns, forecasts)


def test_evaluate_rejects_non_datetime_index():
    returns = pd.Series([0.02, -0.01])
    with pytest.raises(ValueError, match="timestamps"):
        evaluate(returns, returns)


def test_evaluate_rejects_all_missing_forecasts():
    returns = _series([0.02, -0.01, 0.015])
    forecasts = _series([np.nan, np.nan, np.nan])

    with pytest.raises(ValueError, match="no overlapping"):
        evaluate(returns, forecasts)


@pytest.mark.parametrize("forecast", [0.0, -0.01])
def test_evaluate_rejects_non_positive_forecast(forecast):
    returns = _series([0.02, -0.01, 0.015])
    forecasts = _series([0.01, forecast, 0.03])

    with pytest.raises(ValueError, match="positive"):
        evaluate(returns, forecasts)


def test_evaluate_rejects_infinite_forecast():
    returns = _series([0.02, -0.01, 0.015])
    forecasts = _series([0.01, math.inf, 0.03])

    with pytest.raises(ValueError, match="finite or missing"):
        evaluate(returns, forecasts)


def test_evaluate_rejects_missing_returns():
    returns = _series([0.02, np.nan, 0.015])
    forecasts = _series([0.01, 0.02, 0.03])

    with pytest.raises(ValueError, match="returns must be finite"):
        evaluate(returns, forecasts)


def test_evaluate_rejects_non_series():
    returns = _series([0.02, 0.015])
    with pytest.raises(TypeError, match="Series"):
        evaluate(returns.to_numpy(), _series([0.01, 0.02]))
    with pytest.raises(TypeError, match="Series"):
        evaluate(returns, _series([0.01, 0.02]).to_numpy())
