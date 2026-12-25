import numpy as np
import pandas as pd
import pytest

from volatilitylab import log_returns


def test_log_returns_values_and_index():
    index = pd.bdate_range("2024-01-01", periods=4)
    prices = pd.Series([100.0, 110.0, 99.0, 108.9], index=index, name="close")

    result = log_returns(prices)

    assert list(result.index) == list(index[1:])
    assert result.name is None
    expected = np.log([110.0 / 100.0, 99.0 / 110.0, 108.9 / 99.0])
    np.testing.assert_allclose(result.to_numpy(), expected)


def test_log_returns_accepts_dataframe_with_close():
    index = pd.bdate_range("2024-01-01", periods=3)
    frame = pd.DataFrame(
        {"open": [1.0, 2.0, 3.0], "close": [10.0, 11.0, 12.1]},
        index=index,
    )

    result = log_returns(frame)

    assert result.name is None
    np.testing.assert_allclose(result.to_numpy(), np.log([1.1, 1.1]))


def test_rejects_unsupported_type():
    with pytest.raises(TypeError, match="Series or DataFrame"):
        log_returns([100.0, 101.0])


def test_rejects_missing_close_column():
    frame = pd.DataFrame({"price": [1.0, 2.0]})
    with pytest.raises(ValueError, match="'close'"):
        log_returns(frame)


def test_rejects_duplicate_close_columns():
    index = pd.bdate_range("2024-01-01", periods=2)
    frame = pd.DataFrame([[100.0, 101.0], [102.0, 103.0]], columns=["close", "close"], index=index)
    with pytest.raises(ValueError, match="exactly one 'close'"):
        log_returns(frame)


def test_rejects_non_datetime_index():
    with pytest.raises(ValueError, match="timestamps"):
        log_returns(pd.Series([100.0, 101.0]))


def test_rejects_unsorted_index():
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-01"])
    with pytest.raises(ValueError, match="ascending"):
        log_returns(pd.Series([100.0, 101.0], index=index))


def test_rejects_duplicate_timestamps():
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-01"])
    with pytest.raises(ValueError, match="duplicate"):
        log_returns(pd.Series([100.0, 101.0], index=index))


@pytest.mark.parametrize("prices", [[100.0, np.nan], [100.0, np.inf]])
def test_rejects_non_finite_prices(prices):
    index = pd.bdate_range("2024-01-01", periods=2)
    with pytest.raises(ValueError, match="finite"):
        log_returns(pd.Series(prices, index=index))


def test_rejects_non_positive_prices():
    index = pd.bdate_range("2024-01-01", periods=2)
    with pytest.raises(ValueError, match="positive"):
        log_returns(pd.Series([100.0, 0.0], index=index))


def test_rejects_single_price():
    index = pd.bdate_range("2024-01-01", periods=1)
    with pytest.raises(ValueError, match="at least two"):
        log_returns(pd.Series([100.0], index=index))
