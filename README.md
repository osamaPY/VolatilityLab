# VolatilityLab

Live research report and dashboard: <https://osamapy.github.io/VolatilityLab/>

A small research codebase for forecasting financial volatility and evaluating
the forecasts without look-ahead bias. It includes three standard baselines
(historical volatility, EWMA, and GARCH(1,1)) plus gradient boosting and a small
neural network on a strict one-step-ahead evaluation setup, and a zero-mean
Gaussian VaR risk check.

## Forecast rules

- Every forecast for period `t` uses returns strictly before `t`, so the
  model never sees the return it is predicting.
- Return series must be indexed by a sorted `DatetimeIndex` with no missing
  or duplicate timestamps. Outputs are unnamed `Series` aligned to the input.
- Volatility is daily by default (`annualization=1`); pass `annualization=252`
  to annualize by `sqrt(annualization)`. `evaluate` expects both inputs on the
  same scale.
- Historical volatility is the sample standard deviation (`ddof=1`) of the
  trailing window, so it removes the trailing sample mean. EWMA volatility is
  RiskMetrics-style with a zero-mean assumption: variance is seeded from the
  mean squared return over the first `initial_window` observations, then
  updated with `var = decay * var + (1 - decay) * r**2` after each return.
- GARCH(1,1) uses a constant mean: `mu` is the sample mean of the fit window
  and is not jointly optimized. `omega`, `alpha`, and `beta` are fit by
  Gaussian quasi-maximum likelihood on the first `initial_window` returns (at
  least 100) with `alpha`, `beta > 0` and `alpha + beta < 1`. The initial
  conditional variance is the mean squared residual over the fit window. The
  parameters are then held fixed and each later forecast uses the recursion
  `h[t] = omega + alpha * (r[t-1] - mu)**2 + beta * h[t-1]`.
- `walk_forward_garch` refits the GARCH(1,1) parameters on an expanding window
  of all returns strictly before each block, every `refit_every` observations
  (21 by default), and holds them fixed inside the block. At each refit the
  residual mean and variance history are recomputed with the new parameters.
  The variance recursion still uses the realized returns before each forecast.
- `ml_volatility` fits a model on an expanding window of all rows strictly
  before each block, every `refit_every` observations (21 by default) from
  `initial_window` returns (at least 163: 63 feature warm-up rows plus 100
  training rows). Features for `t` use only returns before `t`:
  absolute-return lags 1 to 5, historical volatility over 5, 10, 21, and 63
  days, and EWMA volatility with decays 0.94 and 0.97. The target is
  `log(max(|r[t]|, floor))` where `floor` is `0.01` times the training window's
  mean absolute return, so zero returns stay finite; forecasts are mapped back with
  `exp(prediction + (gamma + log 2) / 2)`, the Gaussian correction for
  `E[log|Z|]`. `model="gbm"` uses histogram gradient boosting and `model="mlp"`
  a single 16-unit hidden layer with standardized inputs and target. Random
  seeds are fixed for reproducibility.
- `evaluate` skips leading warm-up NaNs, rejects gaps after the first forecast,
  and requires strictly positive forecasts because QLIKE is undefined at zero
  variance.
- `evaluate_risk` evaluates the zero-mean Gaussian lower-tail return quantile
  `norm.ppf(quantile) * volatility`. `quantile` is a lower-tail probability in
  `(0, 0.5)` (0.05 by default, i.e. 5% VaR), a breach is a return strictly
  below the threshold, and expected coverage is `1 - quantile`. It reports the
  mean pinball (quantile) loss, breach count, observed coverage, and Kupiec's
  asymptotic unconditional coverage likelihood-ratio test (chi-square, one
  degree of freedom). It shares `evaluate`'s input validation and warm-up
  handling.

## Install

Requires Python 3.10+.

Install the tagged release from GitHub:

```powershell
pip install "volatilitylab @ git+https://github.com/osamaPY/VolatilityLab.git@v0.1.0"
```

For development, work in a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

On Linux or macOS, activate with `source .venv/bin/activate` instead.

## Example

```python
import numpy as np
import pandas as pd

from volatilitylab import ewma_volatility, evaluate, log_returns

index = pd.bdate_range("2024-01-01", periods=300)
rng = np.random.default_rng(0)
prices = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, 300)), index=index)
returns = log_returns(prices)

forecast = ewma_volatility(returns, decay=0.94)
metrics = evaluate(returns, forecast)
print(metrics)
```

`python examples/demo.py` simulates a GARCH(1,1) return series with a fixed
seed and scores historical, EWMA, GARCH(1,1), walk-forward GARCH(1,1),
gradient boosting, and MLP forecasts (refit every 125 days) against the same
evaluation dates, alongside the simulated oracle volatility, using QLIKE, MAE,
and RMSE, plus the 5% VaR quantile loss and observed coverage.

## Research report

`python reports/build_report.py` regenerates the self-contained dashboard at
`docs/index.html` (also published at
<https://osamapy.github.io/VolatilityLab/>). It compares the same models on
three seeded simulated series: Gaussian GARCH(1,1), a two-regime Markov
volatility process, and GARCH(1,1) with standardized Student-t(5) shocks. The
report covers the model math, QLIKE and VaR tables, Diebold-Mariano tests with
Newey-West standard errors and 95% confidence intervals against walk-forward
GARCH, forecast and cumulative loss charts, and limitations.

On the fixed seed, walk-forward GARCH has the lowest mean QLIKE among the
causal models on all three series, and gradient boosting and the MLP have
higher mean QLIKE than walk-forward GARCH on every series (DM p < 0.05 for
each gap). On the Student-t series, Kupiec's test rejects nominal 5%
unconditional coverage for both ML forecasts and does not reject it for
GARCH. These are negative results on synthetic one-step-ahead data with
hand-built features, not a general claim about machine learning.

## What is included

- `volatilitylab.data.log_returns`: validates a close-price Series or a
  DataFrame with a single `close` column and returns log returns.
- `volatilitylab.estimators.historical_volatility`: rolling one-step-ahead
  volatility forecast.
- `volatilitylab.estimators.ewma_volatility`: EWMA one-step-ahead volatility
  forecast with an explicit seed window.
- `volatilitylab.garch.fit_garch`: constant-mean GARCH(1,1) parameter fit.
- `volatilitylab.garch.garch_volatility`: GARCH(1,1) one-step-ahead volatility
  forecast using parameters fit on the first `initial_window` returns.
- `volatilitylab.garch.walk_forward_garch`: GARCH(1,1) forecast with periodic
  refits on an expanding window.
- `volatilitylab.ml.ml_volatility`: walk-forward gradient boosting or small MLP
  volatility forecast from causal return features.
- `volatilitylab.metrics.evaluate`: QLIKE (on variance), MAE, and RMSE against
  absolute returns, skipping warm-up gaps.
- `volatilitylab.metrics.evaluate_risk`: zero-mean Gaussian VaR quantile loss,
  observed coverage, exceedances, and Kupiec's unconditional coverage test.
- `volatilitylab.metrics.qlike_loss`: per-observation QLIKE losses on the
  scored forecast sample, using `evaluate`'s alignment rules.
- `volatilitylab.metrics.diebold_mariano`: compares two loss Series on the same
  index and returns mean losses, their difference, a Newey-West HAC standard
  error (default lag `floor(4 * (n / 100) ** (2 / 9))`), the two-sided DM
  statistic and p-value, and a 95% confidence interval for the difference.

## Tests

```powershell
pytest
```

The suite checks return construction, estimator formulas against manual
recursion, future-data isolation across cutoffs, input validation including
index ordering, metric definitions, DM test formulas, ML feature/training
alignment and scale equivariance, the full prices-to-metrics path, and the
report generator and committed dashboard structure. Exact numbers in the
dashboard can vary slightly with the installed scikit-learn version.

## Limitations

- The ML models use a small hand-built feature set and estimate
  `E[log|r[t]|]` rather than the conditional variance directly. The Gaussian
  correction requires standardized innovations to be approximately standard
  normal, not just symmetric, and clipping tiny absolute returns at the floor
  can bias training targets upward when many returns are near zero. The models
  do not include realized measures, cross-asset features, or a tuned
  architecture, and their forecasts are not calibrated for fat tails.
- `garch_volatility` estimates its parameters once on the first window and
  never refits, so later forecasts can go stale if the variance dynamics
  change. `walk_forward_garch` refits periodically instead, at the cost of
  repeated optimizer runs on an expanding history.
- Estimators return aligned forecasts for observed dates. Forecasting a
  future date from the latest observation is not provided.
- Returns are assumed to be daily log returns with a fixed annualization
  factor; no intraday or multi-horizon forecasts.
- QLIKE uses squared returns as the realized variance proxy, which is noisy
  for daily data; realized measures such as RV are not included. MAE and RMSE
  compare forecasts with absolute returns, whose conditional mean and median
  are below conditional volatility under a zero-mean Gaussian, so those two
  losses favor slight underforecasting.
- The VaR forecast assumes a zero mean and Gaussian tails, so it ignores drift
  and fat tails. Kupiec's p-value is asymptotic and unreliable when the
  expected number of breaches is small; it only checks breach frequency, not
  whether breaches cluster.
- EWMA seeds from the first window instead of a backcast, so the first
  forecasts depend on that window.

## License

MIT. See `LICENSE`.
