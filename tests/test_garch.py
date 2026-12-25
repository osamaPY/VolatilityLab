import math

import numpy as np
import pandas as pd
import pytest

from volatilitylab import (
    GarchFit,
    evaluate,
    fit_garch,
    garch_volatility,
    walk_forward_garch,
)


def _series(values):
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=index)


def _simulate_garch(n, *, seed, omega=2e-6, alpha=0.08, beta=0.90):
    rng = np.random.default_rng(seed)
    variance = omega / (1.0 - alpha - beta)
    returns = np.empty(n)
    for i in range(n):
        returns[i] = math.sqrt(variance) * rng.normal()
        variance = omega + alpha * returns[i] ** 2 + beta * variance
    return _series(returns)


def _manual_loglik(returns, mu, omega, alpha, beta):
    errors = returns - mu
    variance = float(np.mean(errors**2))
    loglik = 0.0
    for t, e in enumerate(errors):
        if t > 0:
            variance = omega + alpha * errors[t - 1] ** 2 + beta * variance
        loglik += (
            -0.5 * math.log(2.0 * math.pi)
            - 0.5 * math.log(variance)
            - 0.5 * e**2 / variance
        )
    return loglik


def test_fit_garch_recovers_simulated_parameters():
    returns = _simulate_garch(4000, seed=7, omega=5e-6, alpha=0.20, beta=0.55)

    fit = fit_garch(returns)

    assert fit.n_obs == len(returns)
    assert fit.mu == pytest.approx(float(returns.mean()))
    assert fit.omega > 0
    assert fit.alpha >= 0 and fit.beta >= 0
    assert fit.alpha + fit.beta < 1
    assert fit.alpha == pytest.approx(0.20, abs=0.06)
    assert fit.beta == pytest.approx(0.55, abs=0.08)
    long_run_variance = fit.omega / (1.0 - fit.alpha - fit.beta)
    assert long_run_variance == pytest.approx(2e-5, rel=0.6)
    expected = _manual_loglik(
        returns.to_numpy(), fit.mu, fit.omega, fit.alpha, fit.beta
    )
    assert fit.loglik == pytest.approx(expected, rel=1e-6)


def test_fit_garch_recovers_persistent_parameters():
    returns = _simulate_garch(4000, seed=11)

    fit = fit_garch(returns)

    assert fit.alpha == pytest.approx(0.08, abs=0.04)
    assert fit.beta == pytest.approx(0.90, abs=0.05)
    assert fit.alpha + fit.beta < 1


def test_fit_garch_is_scale_equivariant():
    returns = _simulate_garch(1000, seed=8)

    base = fit_garch(returns)
    scaled = fit_garch(returns * 100.0)

    assert scaled.mu == pytest.approx(base.mu * 100.0, rel=1e-9)
    assert scaled.omega == pytest.approx(base.omega * 100.0**2, rel=1e-4)
    assert scaled.alpha == pytest.approx(base.alpha, abs=1e-6)
    assert scaled.beta == pytest.approx(base.beta, abs=1e-6)
    assert scaled.loglik == pytest.approx(
        base.loglik - len(returns) * math.log(100.0), rel=1e-9
    )


def test_fit_garch_maximizes_likelihood():
    returns = _simulate_garch(500, seed=5)
    fit = fit_garch(returns)
    r = returns.to_numpy()
    best = _manual_loglik(r, fit.mu, fit.omega, fit.alpha, fit.beta)

    seed = float(np.mean((r - r.mean()) ** 2))
    constant = _manual_loglik(r, fit.mu, seed, 0.0, 0.0)
    assert best > constant

    for omega, alpha, beta in [
        (fit.omega * 1.02, fit.alpha, fit.beta),
        (fit.omega * 0.98, fit.alpha, fit.beta),
        (fit.omega, fit.alpha * 1.02, fit.beta),
        (fit.omega, fit.alpha * 0.98, fit.beta),
        (fit.omega, fit.alpha, fit.beta * 1.02),
        (fit.omega, fit.alpha, fit.beta * 0.98),
    ]:
        if alpha + beta < 1.0:
            assert best >= _manual_loglik(r, fit.mu, omega, alpha, beta) - 1e-4


def test_garch_volatility_matches_manual_recursion():
    returns = _simulate_garch(400, seed=3)
    window = 200

    result = garch_volatility(returns, initial_window=window)
    fit = fit_garch(returns.iloc[:window])

    assert result.iloc[:window].isna().all()
    errors = returns.to_numpy() - fit.mu
    variance = float(np.mean(errors[:window] ** 2))
    for t in range(1, len(errors)):
        variance = (
            fit.omega + fit.alpha * errors[t - 1] ** 2 + fit.beta * variance
        )
        if t < window:
            assert np.isnan(result.iloc[t])
        else:
            assert result.iloc[t] == pytest.approx(math.sqrt(variance))


def test_garch_volatility_is_causal():
    returns = _simulate_garch(400, seed=4)
    window = 150
    cutoff = 300
    altered = returns.copy()
    altered.iloc[cutoff] += 0.10

    base = garch_volatility(returns, initial_window=window)
    changed = garch_volatility(altered, initial_window=window)

    pd.testing.assert_series_equal(
        base.iloc[: cutoff + 1], changed.iloc[: cutoff + 1]
    )
    assert base.iloc[cutoff + 1] != pytest.approx(changed.iloc[cutoff + 1])


def test_garch_volatility_annualization():
    returns = _simulate_garch(300, seed=6)

    daily = garch_volatility(returns, initial_window=150)
    annual = garch_volatility(returns, initial_window=150, annualization=252)

    pd.testing.assert_series_equal(
        annual.dropna(), daily.dropna() * math.sqrt(252)
    )


def test_garch_volatility_scores_through_evaluate():
    returns = _simulate_garch(600, seed=12)

    forecast = garch_volatility(returns, initial_window=200)
    metrics = evaluate(returns, forecast)

    assert metrics.n_obs == len(returns) - 200
    assert np.isfinite([metrics.qlike, metrics.mae, metrics.rmse]).all()


def test_fit_garch_rejects_non_series():
    with pytest.raises(TypeError, match="Series"):
        fit_garch(np.array([0.01, -0.02, 0.015]))


def test_fit_garch_rejects_non_finite_returns():
    with pytest.raises(ValueError, match="finite"):
        fit_garch(_series([0.01, np.nan, -0.02]))


def test_fit_garch_rejects_too_few_returns():
    with pytest.raises(ValueError, match="at least 100"):
        fit_garch(_simulate_garch(99, seed=1))


def test_fit_garch_rejects_constant_returns():
    with pytest.raises(ValueError, match="variance"):
        fit_garch(_series([0.01] * 120))


def test_fit_garch_reports_optimizer_failure(monkeypatch):
    class Failed:
        success = False
        fun = math.inf
        message = "line search failed"

    monkeypatch.setattr(
        "volatilitylab.garch.minimize", lambda *args, **kwargs: Failed()
    )
    with pytest.raises(RuntimeError, match="line search failed"):
        fit_garch(_simulate_garch(150, seed=1))


def test_garch_volatility_rejects_short_series():
    with pytest.raises(ValueError, match="initial_window"):
        garch_volatility(_simulate_garch(150, seed=1), initial_window=150)


def test_garch_volatility_rejects_small_initial_window():
    with pytest.raises(ValueError, match="at least 100"):
        garch_volatility(_simulate_garch(150, seed=1), initial_window=99)


def test_garch_volatility_rejects_non_integer_initial_window():
    with pytest.raises(TypeError, match="initial_window"):
        garch_volatility(_simulate_garch(150, seed=1), initial_window=100.0)


@pytest.mark.parametrize("annualization", [0, -1])
def test_garch_volatility_rejects_non_positive_annualization(annualization):
    with pytest.raises(ValueError, match="annualization"):
        garch_volatility(
            _simulate_garch(150, seed=1),
            initial_window=100,
            annualization=annualization,
        )


def _stub_fit(series):
    return GarchFit(
        mu=float(series.mean()),
        omega=1e-5,
        alpha=0.1,
        beta=0.8,
        loglik=0.0,
        n_obs=len(series),
    )


def test_walk_forward_matches_single_fit():
    returns = _simulate_garch(400, seed=1)

    walk = walk_forward_garch(returns, initial_window=200, refit_every=1000)
    fixed = garch_volatility(returns, initial_window=200)

    pd.testing.assert_series_equal(walk, fixed)


@pytest.mark.parametrize(
    "n, initial_window, refit_every, expected",
    [
        (101, 100, 21, [100]),
        (103, 100, 1, [100, 101, 102]),
        (150, 100, None, [100, 121, 142]),
        (300, 150, 50, [150, 200, 250]),
        (301, 150, 50, [150, 200, 250, 300]),
    ],
)
def test_walk_forward_refits_on_expanding_prefixes(
    monkeypatch, n, initial_window, refit_every, expected
):
    returns = _simulate_garch(n, seed=2)
    seen = []

    def recording_fit(series):
        seen.append(series.copy())
        return _stub_fit(series)

    monkeypatch.setattr("volatilitylab.garch.fit_garch", recording_fit)
    if refit_every is None:
        result = walk_forward_garch(returns, initial_window=initial_window)
    else:
        result = walk_forward_garch(
            returns, initial_window=initial_window, refit_every=refit_every
        )

    assert [len(series) for series in seen] == expected
    for series, end in zip(seen, expected):
        pd.testing.assert_series_equal(series, returns.iloc[:end])
    assert result.iloc[:initial_window].isna().all()
    assert np.isfinite(result.iloc[initial_window:]).all()


def test_walk_forward_matches_manual_refit_recursion(monkeypatch):
    returns = _simulate_garch(500, seed=3)
    initial_window = 200
    refit_every = 120

    def varying_fit(series):
        n = len(series)
        return GarchFit(
            mu=float(series.mean()),
            omega=n * 1e-8,
            alpha=0.1,
            beta=0.8,
            loglik=0.0,
            n_obs=n,
        )

    monkeypatch.setattr("volatilitylab.garch.fit_garch", varying_fit)
    result = walk_forward_garch(
        returns, initial_window=initial_window, refit_every=refit_every
    )

    assert result.iloc[:initial_window].isna().all()
    for start in range(initial_window, len(returns), refit_every):
        end = min(start + refit_every, len(returns))
        fit = varying_fit(returns.iloc[:start])
        errors = returns.to_numpy() - fit.mu
        variance = float(np.mean(errors[:start] ** 2))
        for t in range(1, end):
            variance = (
                fit.omega
                + fit.alpha * errors[t - 1] ** 2
                + fit.beta * variance
            )
            if t >= start:
                assert result.iloc[t] == pytest.approx(math.sqrt(variance))


@pytest.mark.parametrize("cutoff", [249, 250, 251, 260])
def test_walk_forward_is_causal(monkeypatch, cutoff):
    monkeypatch.setattr("volatilitylab.garch.fit_garch", _stub_fit)
    returns = _simulate_garch(400, seed=4)
    altered = returns.copy()
    altered.iloc[cutoff:] *= 10.0

    base = walk_forward_garch(returns, initial_window=150, refit_every=50)
    changed = walk_forward_garch(altered, initial_window=150, refit_every=50)

    pd.testing.assert_series_equal(
        base.iloc[: cutoff + 1], changed.iloc[: cutoff + 1]
    )
    assert base.iloc[cutoff + 1] != pytest.approx(changed.iloc[cutoff + 1])


def test_walk_forward_annualization(monkeypatch):
    monkeypatch.setattr("volatilitylab.garch.fit_garch", _stub_fit)
    returns = _simulate_garch(400, seed=5)

    daily = walk_forward_garch(returns, initial_window=150, refit_every=100)
    annual = walk_forward_garch(
        returns, initial_window=150, refit_every=100, annualization=252
    )

    pd.testing.assert_series_equal(
        annual.dropna(), daily.dropna() * math.sqrt(252)
    )


def test_walk_forward_reports_failed_refit(monkeypatch):
    calls = []

    def failing_second(series):
        calls.append(len(series))
        if len(calls) == 2:
            raise RuntimeError("line search failed")
        return _stub_fit(series)

    monkeypatch.setattr("volatilitylab.garch.fit_garch", failing_second)
    returns = _simulate_garch(300, seed=1)
    with pytest.raises(RuntimeError, match="line search failed") as excinfo:
        walk_forward_garch(returns, initial_window=150, refit_every=50)

    assert str(returns.index[199]) in str(excinfo.value)


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"initial_window": 99}, ValueError, "at least 100"),
        ({"initial_window": 100.0}, TypeError, "initial_window"),
        ({"refit_every": 21.0}, TypeError, "refit_every"),
        ({"refit_every": 0}, ValueError, "refit_every"),
        ({"annualization": 0}, ValueError, "annualization"),
    ],
)
def test_walk_forward_rejects_invalid_parameters(kwargs, error, match):
    with pytest.raises(error, match=match):
        walk_forward_garch(_simulate_garch(501, seed=1), **kwargs)


def test_walk_forward_rejects_short_series():
    with pytest.raises(ValueError, match="initial_window"):
        walk_forward_garch(_simulate_garch(150, seed=1), initial_window=150)


def test_walk_forward_rejects_non_series():
    with pytest.raises(TypeError, match="Series"):
        walk_forward_garch(np.zeros(200))


def test_walk_forward_rejects_non_finite_returns():
    returns = _simulate_garch(150, seed=1)
    returns.iloc[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        walk_forward_garch(returns, initial_window=100)
