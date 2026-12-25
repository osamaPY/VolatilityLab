import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from volatilitylab import diebold_mariano, evaluate, qlike_loss


def _series(values):
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=index)


def test_qlike_loss_matches_evaluate_and_skips_warmup():
    returns = _series([0.01, -0.02, 0.015, -0.005])
    forecasts = _series([np.nan, np.nan, 0.012, 0.018])

    loss = qlike_loss(returns, forecasts)
    metrics = evaluate(returns, forecasts)

    expected = [
        2.0 * math.log(0.012) + (0.015 / 0.012) ** 2,
        2.0 * math.log(0.018) + (-0.005 / 0.018) ** 2,
    ]
    assert loss.index.equals(returns.index[2:])
    assert loss.to_numpy() == pytest.approx(expected)
    assert loss.mean() == pytest.approx(metrics.qlike)
    assert metrics.n_obs == 2


def test_qlike_loss_rejects_gaps_after_warmup():
    returns = _series([0.01, -0.02, 0.015])
    forecasts = _series([np.nan, 0.01, np.nan])

    with pytest.raises(ValueError, match="gaps"):
        qlike_loss(returns, forecasts)


def test_diebold_mariano_matches_manual_hac_formula():
    loss_a = _series([1.0, 2.0, 1.5, 3.0, 2.5])
    loss_b = _series([1.2, 1.8, 1.7, 2.7, 2.9])
    max_lag = 2

    result = diebold_mariano(loss_a, loss_b, max_lag=max_lag)

    diff = loss_a.to_numpy() - loss_b.to_numpy()
    mean = float(np.mean(diff))
    centered = diff - mean
    variance = float(np.mean(centered**2))
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        covariance = float(np.dot(centered[lag:], centered[:-lag])) / len(diff)
        variance += 2.0 * weight * covariance
    std_error = math.sqrt(variance / len(diff))
    statistic = mean / std_error
    half_width = float(norm.ppf(0.975)) * std_error

    assert result.mean_a == pytest.approx(float(np.mean(loss_a)))
    assert result.mean_b == pytest.approx(float(np.mean(loss_b)))
    assert result.difference == pytest.approx(mean)
    assert result.std_error == pytest.approx(std_error)
    assert result.statistic == pytest.approx(statistic)
    assert result.pvalue == pytest.approx(2.0 * norm.sf(abs(statistic)))
    assert result.ci_low == pytest.approx(mean - half_width)
    assert result.ci_high == pytest.approx(mean + half_width)


def test_diebold_mariano_default_lag_and_sign():
    loss_a = _series([0.1, 0.4, 0.2, 0.5, 0.3, 0.6, 0.2, 0.4, 0.5, 0.3])
    excess = [0.1, 0.2, 0.1, 0.3, 0.05, 0.2, 0.1, 0.25, 0.15, 0.1]
    loss_b = _series(loss_a.to_numpy() + np.array(excess))

    result = diebold_mariano(loss_a, loss_b)

    assert result.difference == pytest.approx(
        float(np.mean(loss_a - loss_b))
    )
    assert result.difference < 0.0
    assert result.ci_high < 0.0
    assert result.pvalue < 0.05
    # Default lag for n=10 is floor(4 * (10 / 100) ** (2 / 9)) = 2.
    assert result == diebold_mariano(loss_a, loss_b, max_lag=2)
    assert result != diebold_mariano(loss_a, loss_b, max_lag=0)


def test_diebold_mariano_rejects_zero_variance_differences():
    loss = _series([0.1, 0.2, 0.3, 0.4])

    with pytest.raises(ValueError, match="zero variance"):
        diebold_mariano(loss, loss.copy())
    with pytest.raises(ValueError, match="zero variance"):
        diebold_mariano(
            _series([0.1, 0.1, 0.1]), _series([0.0, 0.0, 0.0])
        )


def test_diebold_mariano_symmetry_scaling_and_lag_zero():
    loss_a = _series([0.1, 0.4, 0.2, 0.5, 0.3, 0.6, 0.2, 0.4, 0.5, 0.3])
    excess = [0.1, 0.2, 0.1, 0.3, 0.05, 0.2, 0.1, 0.25, 0.15, 0.1]
    loss_b = _series(loss_a.to_numpy() + np.array(excess))

    forward = diebold_mariano(loss_a, loss_b, max_lag=0)
    reverse = diebold_mariano(loss_b, loss_a, max_lag=0)

    assert reverse.difference == pytest.approx(-forward.difference)
    assert reverse.statistic == pytest.approx(-forward.statistic)
    assert reverse.std_error == pytest.approx(forward.std_error)
    assert reverse.pvalue == pytest.approx(forward.pvalue)
    assert reverse.ci_low == pytest.approx(-forward.ci_high)
    assert reverse.ci_high == pytest.approx(-forward.ci_low)

    diff = loss_a.to_numpy() - loss_b.to_numpy()
    assert forward.std_error == pytest.approx(
        float(np.std(diff)) / math.sqrt(len(diff))
    )
    scaled = diebold_mariano(3.0 * loss_a, 3.0 * loss_b, max_lag=0)
    assert scaled.difference == pytest.approx(3.0 * forward.difference)
    assert scaled.statistic == pytest.approx(forward.statistic)
    assert scaled.pvalue == pytest.approx(forward.pvalue)

    shifted = diebold_mariano(
        1e6 + loss_a, 1e6 + loss_b, max_lag=0
    )
    assert shifted.difference == pytest.approx(forward.difference)
    assert shifted.statistic == pytest.approx(forward.statistic)
    assert shifted.pvalue == pytest.approx(forward.pvalue)


def test_diebold_mariano_validates_inputs():
    loss = _series([0.1, 0.2, 0.3])

    with pytest.raises(TypeError, match="pandas Series"):
        diebold_mariano([0.1, 0.2], loss)
    with pytest.raises(ValueError, match="share an index"):
        diebold_mariano(loss, loss.iloc[1:])
    with pytest.raises(ValueError, match="sorted ascending"):
        diebold_mariano(loss.iloc[::-1], loss.iloc[::-1])
    duplicate_index = pd.DatetimeIndex(["2024-01-01", "2024-01-01", "2024-01-02"])
    duplicate = pd.Series([0.1, 0.2, 0.3], index=duplicate_index)
    with pytest.raises(ValueError, match="duplicates"):
        diebold_mariano(duplicate, duplicate)
    with pytest.raises(ValueError, match="at least 2"):
        diebold_mariano(loss.iloc[:1], loss.iloc[:1])
    with pytest.raises(ValueError, match="finite"):
        diebold_mariano(_series([0.1, np.nan, 0.3]), loss)
    with pytest.raises(TypeError, match="max_lag"):
        diebold_mariano(loss, loss, max_lag=True)
    with pytest.raises(ValueError, match="non-negative"):
        diebold_mariano(loss, loss, max_lag=-1)
    with pytest.raises(ValueError, match="smaller than"):
        diebold_mariano(loss, loss, max_lag=3)
