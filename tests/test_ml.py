import math

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from volatilitylab import evaluate, evaluate_risk, ml_volatility
from volatilitylab.ml import _LOG_SCALE_SHIFT, _feature_frame, _fit_predict


def _series(values):
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.Series(values, index=index)


def _simulate(n, *, seed):
    rng = np.random.default_rng(seed)
    time = np.arange(n)
    vol = 0.01 * np.exp(0.4 * np.sin(time / 30.0))
    return _series(vol * rng.normal(size=n))


@pytest.mark.parametrize("model", ["gbm", "mlp"])
def test_ml_volatility_starts_after_initial_window(model):
    returns = _simulate(270, seed=1)
    start = 180

    forecast = ml_volatility(
        returns, model=model, initial_window=start, refit_every=60
    )

    assert forecast.index.equals(returns.index)
    assert forecast.name is None
    assert forecast.iloc[:start].isna().all()
    assert np.isfinite(forecast.iloc[start:]).all()
    assert (forecast.iloc[start:] > 0).all()
    metrics = evaluate(returns, forecast)
    assert metrics.n_obs == len(returns) - start
    assert evaluate_risk(returns, forecast).n_obs == metrics.n_obs


@pytest.mark.parametrize("model", ["gbm", "mlp"])
def test_ml_volatility_does_not_use_future_returns(model):
    returns = _simulate(270, seed=2)
    start = 180

    base = ml_volatility(returns, model=model, initial_window=start, refit_every=50)

    changed = returns.copy()
    changed.iloc[215:] = changed.iloc[215:] * 5.0
    shocked = ml_volatility(changed, model=model, initial_window=start, refit_every=50)
    pd.testing.assert_series_equal(base.iloc[:216], shocked.iloc[:216])
    assert not np.allclose(
        base.iloc[216:].dropna(), shocked.iloc[216:].dropna()
    )

    truncated = returns.iloc[:216]
    cut = ml_volatility(truncated, model=model, initial_window=start, refit_every=50)
    pd.testing.assert_series_equal(base.iloc[:216], cut)

    boundary = returns.copy()
    boundary.iloc[230:] = boundary.iloc[230:] * 5.0
    after_refit = ml_volatility(
        boundary, model=model, initial_window=start, refit_every=50
    )
    pd.testing.assert_series_equal(base.iloc[:231], after_refit.iloc[:231])
    assert not np.allclose(
        base.iloc[231:].dropna(), after_refit.iloc[231:].dropna()
    )


def test_feature_frame_matches_manual_features():
    returns = _simulate(100, seed=3)
    features, target = _feature_frame(returns)
    t = 80
    values = returns.to_numpy()

    for lag in range(1, 6):
        expected = abs(returns.iloc[t - lag])
        assert features.iloc[t][f"abs_lag{lag}"] == expected
    assert target.iloc[t] == abs(returns.iloc[t])
    for window in (5, 10, 21, 63):
        expected = returns.iloc[t - window : t].std(ddof=1)
        assert features.iloc[t][f"vol_{window}"] == pytest.approx(expected)

    for decay in (0.94, 0.97):
        variance = float(np.mean(values[:30] ** 2))
        for i in range(30, t):
            variance = decay * variance + (1.0 - decay) * values[i] ** 2
        expected = math.sqrt(variance)
        assert features.iloc[t][f"ewma_{int(decay * 100)}"] == pytest.approx(expected)

    expected_shift = 0.5 * (0.5772156649015329 + math.log(2.0))
    assert _LOG_SCALE_SHIFT == pytest.approx(expected_shift, rel=1e-12)


def test_gbm_volatility_matches_manual_fit_for_first_block():
    returns = _simulate(260, seed=4)
    start = 180
    block = 40
    features, target = _feature_frame(returns)
    first = 63
    x = features.to_numpy()
    y = target.to_numpy()
    floor = 0.01 * float(np.mean(y[first:start]))
    regressor = HistGradientBoostingRegressor(
        max_iter=100,
        max_depth=3,
        learning_rate=0.05,
        min_samples_leaf=20,
        early_stopping=False,
        random_state=0,
    )
    regressor.fit(
        x[first:start], np.log(np.maximum(y[first:start], floor))
    )
    expected = (
        np.exp(regressor.predict(x[start : start + block]))
        * math.exp(_LOG_SCALE_SHIFT)
    )

    actual = ml_volatility(
        returns, model="gbm", initial_window=start, refit_every=block
    ).iloc[start : start + block]

    assert actual.to_numpy() == pytest.approx(expected, rel=1e-9)


def test_mlp_fit_predict_matches_manual_scaling():
    rng = np.random.default_rng(12)
    x_train = rng.normal(size=(80, 3))
    y_train = rng.normal(size=80)
    x_test = rng.normal(size=(5, 3))
    x_scaler = StandardScaler().fit(x_train)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    regressor = MLPRegressor(
        hidden_layer_sizes=(16,),
        solver="adam",
        max_iter=500,
        tol=1e-3,
        random_state=0,
    )
    regressor.fit(
        x_scaler.transform(x_train),
        y_scaler.transform(y_train.reshape(-1, 1)).ravel(),
    )
    expected = y_scaler.inverse_transform(
        regressor.predict(x_scaler.transform(x_test)).reshape(-1, 1)
    ).ravel()

    actual = _fit_predict("mlp", x_train, y_train, x_test)

    assert actual == pytest.approx(expected, rel=1e-12)


def test_ml_volatility_refits_on_expanding_windows(monkeypatch):
    returns = _simulate(240, seed=5)
    calls = []

    def fake_fit(model, x_train, y_train, x_test):
        calls.append(
            (x_train.shape[0], x_test.shape[0], bool(np.isfinite(y_train).all()))
        )
        return np.zeros(x_test.shape[0])

    monkeypatch.setattr("volatilitylab.ml._fit_predict", fake_fit)
    forecast = ml_volatility(
        returns, model="gbm", initial_window=180, refit_every=25
    )

    assert calls == [
        (180 - 63, 25, True),
        (205 - 63, 25, True),
        (230 - 63, 10, True),
    ]
    assert forecast.iloc[:180].isna().all()
    assert (forecast.iloc[180:] > 0).all()


@pytest.mark.parametrize("model", ["gbm", "mlp"])
def test_ml_volatility_is_scale_equivariant(model):
    returns = _simulate(260, seed=6)

    base = ml_volatility(
        returns, model=model, initial_window=180, refit_every=200
    )
    scaled = ml_volatility(
        returns * 100.0, model=model, initial_window=180, refit_every=200
    )

    ratio = scaled.iloc[180:] / base.iloc[180:]
    assert np.isfinite(ratio).all()
    assert ratio.to_numpy() == pytest.approx(100.0, rel=1e-5)


@pytest.mark.parametrize("model", ["gbm", "mlp"])
def test_ml_volatility_is_deterministic(model):
    returns = _simulate(230, seed=7)

    first = ml_volatility(
        returns, model=model, initial_window=180, refit_every=200
    )
    second = ml_volatility(
        returns, model=model, initial_window=180, refit_every=200
    )

    pd.testing.assert_series_equal(first, second)


@pytest.mark.parametrize("model", ["gbm", "mlp"])
def test_ml_volatility_handles_zero_returns_and_annualization(model):
    values = _simulate(260, seed=8).to_numpy().copy()
    values[[90, 170, 195, 220]] = 0.0
    returns = _series(values)

    daily = ml_volatility(
        returns, model=model, initial_window=180, refit_every=30
    )
    annual = ml_volatility(
        returns, model=model, initial_window=180, refit_every=30,
        annualization=252,
    )

    assert np.isfinite(daily.iloc[180:]).all()
    assert (daily.iloc[180:] > 0).all()
    assert annual.iloc[180:].to_numpy() == pytest.approx(
        daily.iloc[180:].to_numpy() * math.sqrt(252.0), rel=1e-12
    )


@pytest.mark.parametrize("value", [800.0, -800.0])
def test_ml_volatility_rejects_invalid_model_output(monkeypatch, value):
    returns = _simulate(200, seed=9)
    monkeypatch.setattr(
        "volatilitylab.ml._fit_predict",
        lambda model, x_train, y_train, x_test: np.full(x_test.shape[0], value),
    )

    with pytest.raises(ValueError, match="not finite and positive"):
        ml_volatility(returns, initial_window=163, refit_every=20)


def test_ml_volatility_rejects_invalid_parameters():
    returns = _simulate(200, seed=10)

    with pytest.raises(ValueError, match="model"):
        ml_volatility(returns, model="forest")
    with pytest.raises(TypeError, match="initial_window"):
        ml_volatility(returns, initial_window=True)
    with pytest.raises(ValueError, match="at least 163"):
        ml_volatility(returns, initial_window=162)
    with pytest.raises(ValueError, match="need more returns"):
        ml_volatility(returns.iloc[:163], initial_window=163)
    with pytest.raises(ValueError, match="refit_every"):
        ml_volatility(returns, refit_every=0)
    with pytest.raises(TypeError, match="refit_every"):
        ml_volatility(returns, refit_every=True)
    with pytest.raises(TypeError, match="refit_every"):
        ml_volatility(returns, refit_every=1.5)
    with pytest.raises(ValueError, match="annualization"):
        ml_volatility(returns, annualization=0)


def test_ml_volatility_rejects_invalid_returns():
    returns = _simulate(200, seed=11)

    with pytest.raises(ValueError, match="positive scale"):
        ml_volatility(_series(np.zeros(200)), initial_window=163)
    with pytest.raises(TypeError, match="pandas Series"):
        ml_volatility(returns.to_numpy())
    bad_index = returns.copy()
    bad_index.index = bad_index.index[::-1]
    with pytest.raises(ValueError, match="sorted"):
        ml_volatility(bad_index)
    duplicate = pd.concat([returns.iloc[:5], returns.iloc[4:5], returns.iloc[5:]])
    with pytest.raises(ValueError, match="duplicates"):
        ml_volatility(duplicate)
    missing = returns.copy()
    missing.iloc[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ml_volatility(missing)
    infinite = returns.copy()
    infinite.iloc[3] = np.inf
    with pytest.raises(ValueError, match="finite"):
        ml_volatility(infinite)
