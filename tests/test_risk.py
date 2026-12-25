import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, chi2, norm

from volatilitylab import evaluate_risk


def _series(values):
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=index)


def _binomial_lr(exceedances, n, quantile):
    return 2.0 * (
        binom.logpmf(exceedances, n, exceedances / n)
        - binom.logpmf(exceedances, n, quantile)
    )


def test_evaluate_risk_matches_manual_formulas():
    returns = _series([-0.10, -0.01, 0.02])
    forecasts = _series([0.01, 0.02, 0.03])
    q = 0.05

    result = evaluate_risk(returns, forecasts, quantile=q)

    threshold = norm.ppf(q) * forecasts.to_numpy()
    r = returns.to_numpy()
    pinball = [
        q * (ri - ti) if ri >= ti else (q - 1.0) * (ri - ti)
        for ri, ti in zip(r, threshold)
    ]
    n, x = 3, 1
    expected_lr = _binomial_lr(x, n, q)

    assert result.n_obs == n
    assert result.quantile == q
    assert result.quantile_loss == pytest.approx(sum(pinball) / n)
    assert result.exceedances == x
    assert result.expected_coverage == pytest.approx(0.95)
    assert result.observed_coverage == pytest.approx(2.0 / 3.0)
    assert result.kupiec_lr == pytest.approx(expected_lr)
    assert result.kupiec_pvalue == pytest.approx(chi2.sf(expected_lr, 1))


def test_perfect_coverage_has_zero_kupiec_lr():
    returns = _series([-0.10] + [0.01] * 19)
    forecasts = _series([0.01] * 20)

    result = evaluate_risk(returns, forecasts, quantile=0.05)

    assert result.exceedances == 1
    assert result.observed_coverage == pytest.approx(0.95)
    assert result.kupiec_lr == pytest.approx(0.0, abs=1e-12)
    assert result.kupiec_pvalue == pytest.approx(1.0)


@pytest.mark.parametrize(
    "returns,exceedances,expected_lr",
    [
        ([0.01, 0.01, 0.01, 0.01], 0, -2.0 * 4.0 * math.log1p(-0.05)),
        ([-0.5, -0.5, -0.5], 3, -2.0 * 3.0 * math.log(0.05)),
    ],
)
def test_evaluate_risk_handles_zero_and_all_exceedances(
    returns, exceedances, expected_lr
):
    result = evaluate_risk(
        _series(returns), _series([0.01] * len(returns)), quantile=0.05
    )

    assert result.exceedances == exceedances
    assert result.observed_coverage == pytest.approx(1.0 - exceedances / len(returns))
    assert result.kupiec_lr == pytest.approx(expected_lr)
    assert result.kupiec_pvalue == pytest.approx(chi2.sf(expected_lr, 1))


def test_evaluate_risk_uses_requested_quantile():
    returns = _series([-0.02, -0.01, 0.01, 0.03])
    forecasts = _series([0.01] * 4)

    default = evaluate_risk(returns, forecasts)
    result = evaluate_risk(returns, forecasts, quantile=0.25)

    threshold = norm.ppf(0.25) * forecasts.to_numpy()
    r = returns.to_numpy()
    pinball = [
        0.25 * (ri - ti) if ri >= ti else -0.75 * (ri - ti)
        for ri, ti in zip(r, threshold)
    ]
    expected_lr = _binomial_lr(2, 4, 0.25)

    assert default.exceedances == 1
    assert result.quantile == 0.25
    assert result.exceedances == 2
    assert result.expected_coverage == pytest.approx(0.75)
    assert result.quantile_loss == pytest.approx(sum(pinball) / 4)
    assert result.kupiec_lr == pytest.approx(expected_lr)


def test_default_quantile_is_five_percent():
    returns = _series([-0.10, -0.01, 0.02])
    forecasts = _series([0.01, 0.02, 0.03])

    result = evaluate_risk(returns, forecasts)

    assert result.quantile == 0.05
    assert result == evaluate_risk(returns, forecasts, quantile=0.05)
    assert result == evaluate_risk(returns, forecasts, quantile=np.float64(0.05))


def test_return_at_threshold_is_not_an_exceedance():
    threshold = norm.ppf(0.05) * 0.01

    result = evaluate_risk(_series([threshold]), _series([0.01]))

    assert result.exceedances == 0
    assert result.quantile_loss == pytest.approx(0.0)


def test_evaluate_risk_is_scale_equivariant():
    returns = _series([-0.10, -0.01, 0.02, 0.005])
    forecasts = _series([0.01, 0.02, 0.03, 0.015])

    base = evaluate_risk(returns, forecasts)
    scaled = evaluate_risk(returns * 100.0, forecasts * 100.0)

    assert scaled.exceedances == base.exceedances
    assert scaled.observed_coverage == pytest.approx(base.observed_coverage)
    assert scaled.kupiec_lr == pytest.approx(base.kupiec_lr)
    assert scaled.kupiec_pvalue == pytest.approx(base.kupiec_pvalue)
    assert scaled.quantile_loss == pytest.approx(100.0 * base.quantile_loss)


def test_evaluate_risk_skips_leading_warmup_forecasts():
    returns = _series([-0.10, -0.01, 0.02, 0.005])
    forecasts = _series([np.nan, np.nan, 0.02, 0.01])

    result = evaluate_risk(returns, forecasts)
    expected = evaluate_risk(returns.iloc[2:], forecasts.iloc[2:])

    assert result == expected
    assert result.n_obs == 2


@pytest.mark.parametrize("quantile", [0.0, 0.5, 0.95, 1.0, -0.1, 1.5, math.nan])
def test_evaluate_risk_rejects_out_of_range_quantile(quantile):
    returns = _series([0.02, -0.01, 0.015])
    forecasts = _series([0.01, 0.02, 0.03])

    with pytest.raises(ValueError, match="between 0 and 0.5"):
        evaluate_risk(returns, forecasts, quantile=quantile)


@pytest.mark.parametrize("quantile", [True, "0.05", None])
def test_evaluate_risk_rejects_non_numeric_quantile(quantile):
    returns = _series([0.02, -0.01, 0.015])
    forecasts = _series([0.01, 0.02, 0.03])

    with pytest.raises(TypeError, match="real number"):
        evaluate_risk(returns, forecasts, quantile=quantile)


def test_evaluate_risk_reuses_forecast_validation():
    returns = _series([0.02, -0.01, 0.015])

    with pytest.raises(ValueError, match="gaps after warm-up"):
        evaluate_risk(returns, _series([0.01, np.nan, 0.02]))
    with pytest.raises(ValueError, match="positive"):
        evaluate_risk(returns, _series([0.01, 0.0, 0.02]))
    with pytest.raises(ValueError, match="share an index"):
        evaluate_risk(
            returns,
            pd.Series(
                [0.01, 0.02, 0.03],
                index=pd.bdate_range("2024-02-01", periods=3),
            ),
        )
    with pytest.raises(ValueError, match="no overlapping"):
        evaluate_risk(returns, _series([np.nan, np.nan, np.nan]))
