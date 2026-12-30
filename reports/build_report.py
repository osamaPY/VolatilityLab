"""Build the self-contained VolatilityLab research report and dashboard.

Run from the repo root:

    python reports/build_report.py

The output is deterministic for the fixed seed, has no external assets, and is
written to ``docs/index.html``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from volatilitylab import (
    ForecastMetrics,
    LossComparison,
    RiskMetrics,
    diebold_mariano,
    evaluate,
    evaluate_risk,
    ewma_volatility,
    garch_volatility,
    historical_volatility,
    ml_volatility,
    qlike_loss,
    walk_forward_garch,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "index.html"
PERIODS = 2000
SEED = 11
INITIAL_WINDOW = 500
REFIT_EVERY = 125
VAR_QUANTILE = 0.05
GARCH_NAME = "garch(1,1)"
BENCHMARK = f"garch refit {REFIT_EVERY}d"
GBM_NAME = f"gbm refit {REFIT_EVERY}d"
MLP_NAME = f"mlp refit {REFIT_EVERY}d"
ORACLE = "oracle (true volatility)"
CHART_COLORS = ("#1f6f8b", "#d17a22", "#4f7d46", "#8a5fa8")
CUMULATIVE_COLORS = ("#4f7d46", "#8a5fa8", "#b0546b")


@dataclass(frozen=True)
class Simulation:
    key: str
    title: str
    summary: str
    returns: pd.Series
    true_vol: pd.Series


@dataclass(frozen=True)
class ModelScore:
    name: str
    forecast: pd.Series
    metrics: ForecastMetrics
    risk: RiskMetrics
    mean_ratio: float
    loss: pd.Series


@dataclass(frozen=True)
class Experiment:
    simulation: Simulation
    n_obs: int
    start: pd.Timestamp
    end: pd.Timestamp
    scores: dict[str, ModelScore]
    comparisons: dict[str, LossComparison]


def _garch_path(
    n: int, seed: int, *, student_t_df: float | None = None
) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 2e-6, 0.08, 0.90
    variance = omega / (1.0 - alpha - beta)
    returns = np.empty(n)
    vol = np.empty(n)
    for i in range(n):
        vol[i] = math.sqrt(variance)
        if student_t_df is None:
            shock = rng.normal()
        else:
            shock = rng.standard_t(student_t_df) / math.sqrt(
                student_t_df / (student_t_df - 2.0)
            )
        returns[i] = vol[i] * shock
        variance = omega + alpha * returns[i] ** 2 + beta * variance
    index = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(returns, index=index), pd.Series(vol, index=index)


def _regime_path(n: int, seed: int) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    volatilities = np.array([0.006, 0.022])
    stay = np.array([0.985, 0.94])
    state = 0
    returns = np.empty(n)
    vol = np.empty(n)
    for i in range(n):
        if rng.random() > stay[state]:
            state = 1 - state
        vol[i] = volatilities[state]
        returns[i] = vol[i] * rng.normal()
    index = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(returns, index=index), pd.Series(vol, index=index)


def simulations() -> dict[str, Simulation]:
    garch_returns, garch_vol = _garch_path(PERIODS, SEED)
    regime_returns, regime_vol = _regime_path(PERIODS, SEED)
    t_returns, t_vol = _garch_path(PERIODS, SEED, student_t_df=5)
    return {
        "garch": Simulation(
            key="garch",
            title="Gaussian GARCH(1,1)",
            summary=(
                "Returns follow the same GARCH(1,1) recursion that "
                "volatilitylab.garch estimates, with standard normal shocks."
            ),
            returns=garch_returns,
            true_vol=garch_vol,
        ),
        "regime": Simulation(
            key="regime",
            title="Two-regime Markov volatility",
            summary=(
                "Volatility switches between a calm state (0.6% daily) and a "
                "stressed state (2.2% daily) with persistent transition "
                "probabilities, so the single-regime GARCH model is "
                "misspecified."
            ),
            returns=regime_returns,
            true_vol=regime_vol,
        ),
        "fat_tails": Simulation(
            key="fat_tails",
            title="GARCH(1,1) with Student-t(5) shocks",
            summary=(
                "The same GARCH variance recursion as the first series, but "
                "shocks are standardized Student-t with 5 degrees of freedom."
            ),
            returns=t_returns,
            true_vol=t_vol,
        ),
    }


def _model_forecasts(
    returns: pd.Series, true_vol: pd.Series
) -> dict[str, pd.Series]:
    return {
        "historical 20d": historical_volatility(returns, window=20),
        "historical 60d": historical_volatility(returns, window=60),
        "ewma 0.94": ewma_volatility(returns, decay=0.94, initial_window=30),
        "ewma 0.97": ewma_volatility(returns, decay=0.97, initial_window=30),
        GARCH_NAME: garch_volatility(
            returns, initial_window=INITIAL_WINDOW
        ),
        BENCHMARK: walk_forward_garch(
            returns, initial_window=INITIAL_WINDOW, refit_every=REFIT_EVERY
        ),
        GBM_NAME: ml_volatility(
            returns,
            model="gbm",
            initial_window=INITIAL_WINDOW,
            refit_every=REFIT_EVERY,
        ),
        MLP_NAME: ml_volatility(
            returns,
            model="mlp",
            initial_window=INITIAL_WINDOW,
            refit_every=REFIT_EVERY,
        ),
        ORACLE: true_vol,
    }


def _common_sample(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Trim the common warm-up and reject missing forecasts after it."""
    if forecasts.isna().all().any():
        raise ValueError("a model produced no forecasts")
    start = max(
        column.first_valid_index() for _, column in forecasts.items()
    )
    common = forecasts.loc[start:]
    if common.isna().any().any():
        raise ValueError("forecasts must not have gaps after warm-up")
    return common


def run_simulation(simulation: Simulation) -> Experiment:
    forecasts = _common_sample(
        pd.DataFrame(
            _model_forecasts(simulation.returns, simulation.true_vol)
        )
    )
    actual = simulation.returns.loc[forecasts.index]
    if len(actual) < 2:
        raise ValueError("not enough overlapping forecasts to score")
    oracle_mean = float(simulation.true_vol.loc[forecasts.index].mean())
    scores = {}
    for name, forecast in forecasts.items():
        scores[name] = ModelScore(
            name=name,
            forecast=forecast,
            metrics=evaluate(actual, forecast),
            risk=evaluate_risk(actual, forecast, quantile=VAR_QUANTILE),
            mean_ratio=float(forecast.mean()) / oracle_mean,
            loss=qlike_loss(actual, forecast),
        )
    benchmark_loss = scores[BENCHMARK].loss
    comparisons = {
        name: diebold_mariano(score.loss, benchmark_loss)
        for name, score in scores.items()
        if name not in (BENCHMARK, ORACLE)
    }
    return Experiment(
        simulation=simulation,
        n_obs=len(actual),
        start=actual.index[0],
        end=actual.index[-1],
        scores=scores,
        comparisons=comparisons,
    )


def _fmt_date(timestamp: pd.Timestamp) -> str:
    return timestamp.strftime("%Y-%m-%d")


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("report values must be finite")
    return value


def _fmt_num(value: float, digits: int = 3) -> str:
    return f"{_finite(value):.{digits}f}"


def _fmt_p(value: float) -> str:
    value = _finite(value)
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.3f}"


def _fmt_vol(value: float) -> str:
    return f"{_finite(value):.2%}"


def _fmt_diff(value: float) -> str:
    return f"{_finite(value):+.3f}"


def _line_chart(
    chart_id: str,
    series: Sequence[tuple[str, pd.Series]],
    colors: Sequence[str],
    *,
    aria_label: str,
    value_format: Callable[[float], str],
    zero_line: bool = False,
) -> tuple[str, dict]:
    if len(series) != len(colors):
        raise ValueError("every chart series needs a color")
    index = series[0][1].index
    if any(not values.index.equals(index) for _, values in series):
        raise ValueError("chart series must share an index")
    width, height = 760, 320
    left, right, top, bottom = 62, 18, 16, 34
    plot_width = width - left - right
    plot_height = height - top - bottom
    start = min(values.index[0] for _, values in series)
    end = max(values.index[-1] for _, values in series)
    span_days = max((end - start).days, 1)
    all_values = [
        float(value) for _, values in series for value in values.to_numpy()
    ]
    if not all(math.isfinite(value) for value in all_values):
        raise ValueError("chart data must be finite")
    y_min, y_max = min(all_values), max(all_values)
    margin = (y_max - y_min) * 0.08 if y_max != y_min else 0.05
    y_min -= margin
    y_max += margin

    def x_coord(timestamp: pd.Timestamp) -> float:
        return left + (timestamp - start).days / span_days * plot_width

    def y_coord(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_height

    labels = ", ".join(name for name, _ in series)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(aria_label)}: {html.escape(labels)}">'
    ]
    for tick in range(5):
        value = y_min + (y_max - y_min) * tick / 4
        y = y_coord(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
            f'y2="{y:.1f}" stroke="#e4e4e4" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis-label">{html.escape(value_format(value))}</text>'
        )
    if zero_line and y_min < 0.0 < y_max:
        y = y_coord(0.0)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
            f'y2="{y:.1f}" stroke="#8a949e" stroke-width="1" '
            'stroke-dasharray="4 3"/>'
        )
    parts.append(
        f'<text x="{left}" y="{height - 10}" class="axis-label">'
        f"{_fmt_date(start)}</text>"
    )
    parts.append(
        f'<text x="{width - right}" y="{height - 10}" text-anchor="end" '
        f'class="axis-label">{_fmt_date(end)}</text>'
    )
    for (_, values), color in zip(series, colors, strict=True):
        coords = [
            f"{x_coord(timestamp):.1f},{y_coord(float(value)):.1f}"
            for timestamp, value in values.items()
        ]
        path = "M" + " L".join(coords)
        parts.append(
            f'<path d="{path}" fill="none" stroke="{color}" '
            'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    parts.append("</svg>")
    epoch = pd.Timestamp("1970-01-01")
    days = [int((timestamp - epoch).days) for timestamp in index]
    chart = {
        "id": chart_id,
        "width": width,
        "left": left,
        "top": top,
        "plotWidth": plot_width,
        "plotHeight": plot_height,
        "startDay": days[0],
        "spanDays": span_days,
        "names": [name for name, _ in series],
        "colors": list(colors),
        "days": days,
        "values": [
            [value_format(float(value)) for value in values.to_numpy()]
            for _, values in series
        ],
    }
    return "\n".join(parts), chart


def _chart_block(chart_id: str, svg: str) -> str:
    return (
        f'<div class="chart" id="{chart_id}" tabindex="0">\n'
        f"{svg}\n"
        '<p class="readout" aria-live="polite">'
        "Hover over the chart or use the arrow keys.</p>\n"
        "</div>"
    )


def _legend(series: Sequence[tuple[str, pd.Series]], colors: Sequence[str]) -> str:
    items = "".join(
        f'<li><span class="swatch" style="background:{color}"></span>'
        f"{html.escape(name)}</li>"
        for (name, _), color in zip(series, colors, strict=True)
    )
    return f'<ul class="legend">{items}</ul>'


def _metrics_table(experiment: Experiment) -> str:
    body = []
    for score in experiment.scores.values():
        body.append(
            "<tr>"
            f'<th scope="row">{html.escape(score.name)}</th>'
            f"<td>{_fmt_num(score.metrics.qlike)}</td>"
            f"<td>{_fmt_num(score.metrics.mae, 4)}</td>"
            f"<td>{_fmt_num(score.metrics.rmse, 4)}</td>"
            f"<td>{_fmt_num(score.mean_ratio, 2)}</td>"
            f"<td>{_fmt_num(score.risk.quantile_loss, 4)}</td>"
            f"<td>{score.risk.observed_coverage:.1%}</td>"
            f"<td>{_fmt_p(score.risk.kupiec_pvalue)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th>model</th><th>QLIKE</th><th>MAE</th><th>RMSE</th>"
        "<th>mean f / oracle</th><th>5% quantile loss</th>"
        "<th>coverage</th><th>Kupiec p</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def _dm_table(experiment: Experiment) -> str:
    body = []
    for name, comparison in experiment.comparisons.items():
        body.append(
            "<tr>"
            f'<th scope="row">{html.escape(name)}</th>'
            f"<td>{_fmt_diff(comparison.difference)}</td>"
            f"<td>[{_fmt_diff(comparison.ci_low)}, "
            f"{_fmt_diff(comparison.ci_high)}]</td>"
            f"<td>{_fmt_num(comparison.statistic, 2)}</td>"
            f"<td>{_fmt_p(comparison.pvalue)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr><th>model vs {html.escape(BENCHMARK)}</th>"
        "<th>mean QLIKE diff</th><th>95% CI</th><th>DM stat</th>"
        "<th>p-value</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _forecast_chart(
    experiment: Experiment, chart_id: str
) -> tuple[str, str, dict]:
    names = (ORACLE, BENCHMARK, "ewma 0.94", GBM_NAME)
    series = [
        (name, experiment.scores[name].forecast) for name in names
    ]
    svg, data = _line_chart(
        chart_id,
        series,
        CHART_COLORS,
        aria_label=f"{experiment.simulation.title} volatility",
        value_format=_fmt_vol,
    )
    return _chart_block(chart_id, svg), _legend(series, CHART_COLORS), data


def _cumulative_chart(
    experiment: Experiment, chart_id: str
) -> tuple[str, str, dict]:
    benchmark = experiment.scores[BENCHMARK].loss
    names = ("ewma 0.94", GBM_NAME, MLP_NAME)
    series = [
        (
            f"{name} minus {BENCHMARK}",
            (experiment.scores[name].loss - benchmark).cumsum(),
        )
        for name in names
    ]
    svg, data = _line_chart(
        chart_id,
        series,
        CUMULATIVE_COLORS,
        aria_label=f"{experiment.simulation.title} cumulative QLIKE difference",
        value_format=lambda value: f"{value:+.0f}",
        zero_line=True,
    )
    return _chart_block(chart_id, svg), _legend(series, CUMULATIVE_COLORS), data


def _experiment_section(
    experiment: Experiment,
    chart_ids: tuple[str, str],
    chart_data: list[dict],
) -> str:
    simulation = experiment.simulation
    forecast_chart, forecast_legend, forecast_data = _forecast_chart(
        experiment, chart_ids[0]
    )
    cumulative_chart, cumulative_legend, cumulative_data = _cumulative_chart(
        experiment, chart_ids[1]
    )
    chart_data.extend((forecast_data, cumulative_data))
    return f"""
<section>
<h2>{html.escape(simulation.title)}</h2>
<p>{html.escape(simulation.summary)} For this series the common scoring sample
covers {experiment.n_obs} days from {_fmt_date(experiment.start)} to
{_fmt_date(experiment.end)}, after every model has finished its warm-up.</p>
{_metrics_table(experiment)}
<p>QLIKE and MAE/RMSE are on the daily scale. The VaR columns use a zero-mean
Gaussian 5% lower-tail threshold; Kupiec's p-value tests whether the breach
count matches the nominal 5% rate.</p>
{forecast_chart}
{forecast_legend}
<p class="caption">Daily volatility forecasts and the simulated true
volatility.</p>
<h3>QLIKE difference vs {html.escape(BENCHMARK)}</h3>
{_dm_table(experiment)}
<p>Difference is model loss minus {html.escape(BENCHMARK)} loss, so negative
values favor the model. The interval is a 95% normal interval using the
Newey-West HAC standard error; the DM p-value is two-sided.</p>
{cumulative_chart}
{cumulative_legend}
<p class="caption">Cumulative QLIKE loss difference against walk-forward GARCH.
A rising line means the model is accumulating more loss than the benchmark.</p>
</section>"""


CSS = """
:root {
  color-scheme: light;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: #ffffff;
  color: #111111;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.5;
}
main { max-width: 860px; margin: 0 auto; padding: 32px 20px 56px; }
h1 { margin: 0 0 12px; font-size: 26px; line-height: 1.25; }
h2 { margin: 32px 0 8px; font-size: 19px; }
h3 { margin: 22px 0 6px; font-size: 16px; }
p { max-width: 76ch; }
.caption { color: #555555; font-size: 13px; }
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.92em;
}
.formula-block {
  margin: 10px 0;
  padding: 8px 10px;
  background: #f4f4f4;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 13px;
  white-space: pre-wrap;
}
.table-wrap { overflow-x: auto; margin: 12px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td {
  padding: 6px 8px;
  border-bottom: 1px solid #d0d0d0;
  text-align: right;
  white-space: nowrap;
}
th:first-child, td:first-child { text-align: left; }
thead th { font-weight: 600; }
tbody th { font-weight: 600; }
.chart { overflow-x: auto; margin: 14px 0 6px; }
.chart:focus-visible { outline: 2px solid #555555; outline-offset: 2px; }
.chart svg { display: block; width: 100%; min-width: 620px; height: auto; }
.axis-label { fill: #555555; font-size: 11px; font-family: inherit; }
.readout { min-height: 1.5em; margin: 4px 0 0; font-size: 13px; color: #555555; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 16px; margin: 6px 0 0; padding: 0; list-style: none; font-size: 13px; }
.swatch { display: inline-block; width: 10px; height: 10px; margin-right: 6px; }
footer { margin-top: 36px; padding-top: 12px; border-top: 1px solid #d0d0d0; font-size: 13px; }
@media (max-width: 560px) {
  main { padding-top: 20px; }
  h1 { font-size: 22px; }
}
"""


REPORT_JS = """
(function () {
  "use strict";
  var holder = document.getElementById("chart-data");
  if (!holder) return;
  var charts = JSON.parse(holder.textContent);
  var hint = "Hover over the chart or use the arrow keys.";
  function dayString(day) {
    return new Date(day * 86400000).toISOString().slice(0, 10);
  }
  function nearestIndex(chart, day) {
    var lo = 0;
    var hi = chart.days.length - 1;
    while (lo < hi) {
      var mid = (lo + hi) >> 1;
      if (chart.days[mid] < day) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && day - chart.days[lo - 1] <= chart.days[lo] - day) return lo - 1;
    return lo;
  }
  charts.forEach(function (chart) {
    var block = document.getElementById(chart.id);
    if (!block) return;
    var svg = block.querySelector("svg");
    var readout = block.querySelector(".readout");
    var index = -1;
    var crosshair = document.createElementNS("http://www.w3.org/2000/svg", "line");
    crosshair.setAttribute("y1", chart.top);
    crosshair.setAttribute("y2", chart.top + chart.plotHeight);
    crosshair.setAttribute("stroke", "#8a949e");
    crosshair.setAttribute("stroke-width", "1");
    crosshair.setAttribute("stroke-dasharray", "3 3");
    crosshair.setAttribute("pointer-events", "none");
    crosshair.setAttribute("visibility", "hidden");
    svg.appendChild(crosshair);
    function xFor(day) {
      return chart.left + (day - chart.startDay) / chart.spanDays * chart.plotWidth;
    }
    function show(i) {
      if (i < 0 || i >= chart.days.length) return;
      index = i;
      var x = xFor(chart.days[i]).toFixed(1);
      crosshair.setAttribute("x1", x);
      crosshair.setAttribute("x2", x);
      crosshair.setAttribute("visibility", "visible");
      var parts = chart.names.map(function (name, s) {
        return name + ": " + chart.values[s][i];
      });
      readout.textContent = dayString(chart.days[i]) + "  " + parts.join("  ");
    }
    svg.addEventListener("pointermove", function (event) {
      var rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return;
      var x = (event.clientX - rect.left) / rect.width * chart.width;
      if (x < chart.left || x > chart.left + chart.plotWidth) return;
      var day = chart.startDay + (x - chart.left) / chart.plotWidth * chart.spanDays;
      show(nearestIndex(chart, day));
    });
    svg.addEventListener("pointerleave", function () {
      index = -1;
      crosshair.setAttribute("visibility", "hidden");
      readout.textContent = hint;
    });
    block.addEventListener("keydown", function (event) {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      var next = index < 0 ? chart.days.length - 1 : index;
      next += event.key === "ArrowRight" ? 1 : -1;
      show(Math.max(0, Math.min(chart.days.length - 1, next)));
    });
  });
})();
"""


def _gap_sentence(name: str, comparison: LossComparison) -> str:
    if abs(comparison.difference) < 1e-12:
        side = "identical to"
        amount = ""
    elif comparison.difference > 0:
        side = "worse than"
        amount = f"by {abs(comparison.difference):.3f} QLIKE "
    else:
        side = "better than"
        amount = f"by {abs(comparison.difference):.3f} QLIKE "
    return (
        f"{html.escape(name)} is {side} walk-forward GARCH {amount}"
        f"(95% CI {_fmt_diff(comparison.ci_low)} to "
        f"{_fmt_diff(comparison.ci_high)}, DM p = "
        f"{_fmt_p(comparison.pvalue)})"
    )


def _findings(experiments: Sequence[Experiment]) -> str:
    by_key = {experiment.simulation.key: experiment for experiment in experiments}
    garch = by_key["garch"]
    regime = by_key["regime"]
    tails = by_key["fat_tails"]

    causal = {
        experiment.simulation.key: min(
            (score for name, score in experiment.scores.items() if name != ORACLE),
            key=lambda score: score.metrics.qlike,
        )
        for experiment in experiments
    }
    best_names = {score.name for score in causal.values()}
    if len(best_names) == 1:
        best_text = (
            f"{html.escape(next(iter(best_names)))} has the lowest mean QLIKE "
            "among the causal models on all three series."
        )
    else:
        best_text = "The best causal model differs by series: " + ", ".join(
            f"{key} {html.escape(score.name)}"
            for key, score in causal.items()
        ) + "."

    gap_lines = []
    for experiment in experiments:
        comparisons = experiment.comparisons
        gap_lines.append(
            f"<li>{html.escape(experiment.simulation.title)}: "
            f"{_gap_sentence(GBM_NAME, comparisons[GBM_NAME])}; "
            f"{_gap_sentence(MLP_NAME, comparisons[MLP_NAME])}.</li>"
        )
    gap_list = "\n".join(gap_lines)

    def coverage(key: str, name: str) -> str:
        risk = by_key[key].scores[name].risk
        return f"{risk.observed_coverage:.1%} (p = {_fmt_p(risk.kupiec_pvalue)})"

    def ratio(key: str, name: str) -> str:
        return _fmt_num(by_key[key].scores[name].mean_ratio, 2)

    return f"""
<section>
<h2>What the numbers show</h2>
<p>On this fixed seed, {best_text} The QLIKE gaps against walk-forward GARCH
are:</p>
<ul>
{gap_list}
</ul>
<p>Why the ML forecasts trail is not separated into causes by this experiment.
Possible explanations include the noisy <code>log|r[t]|</code> target, the
Gaussian scale correction (misspecified for Student-t shocks), a fixed
feature set and hyperparameters, and estimation noise on an expanding window.
The mean forecast level relative to the simulated oracle is also a simple
check: on the Gaussian GARCH series the ratios are {ratio("garch", GARCH_NAME)}
for fixed GARCH, {ratio("garch", BENCHMARK)} for walk-forward GARCH,
{ratio("garch", GBM_NAME)} for gradient boosting, and
{ratio("garch", MLP_NAME)} for the MLP, so the mean ratios alone do not
explain the QLIKE differences. This is a negative result for these
implementations on one-step-ahead synthetic data, not a general claim that
machine learning cannot help.</p>
<p>The 5% VaR check adds a second warning. On the Gaussian and regime series
walk-forward GARCH observes {coverage("garch", BENCHMARK)} and
{coverage("regime", BENCHMARK)} coverage. On the Student-t series the oracle
volatility observes {coverage("fat_tails", ORACLE)}, walk-forward GARCH
observes {coverage("fat_tails", BENCHMARK)}, gradient boosting observes
{coverage("fat_tails", GBM_NAME)}, and the MLP observes
{coverage("fat_tails", MLP_NAME)}. Standardized Student-t(5) shocks put about
4.4% of returns below the Gaussian 5% threshold, so the oracle slightly
over-covers and the Gaussian threshold is not obviously too aggressive at
this level. On that series the ML rejections line up with their lower mean
forecast levels ({ratio("fat_tails", GBM_NAME)} for GBM and
{ratio("fat_tails", MLP_NAME)} for the MLP relative to oracle, against
{ratio("fat_tails", BENCHMARK)} for walk-forward GARCH), though this single-seed
check does not prove the cause. Kupiec's test only checks unconditional
breach frequency, so not rejecting it is not proof of a calibrated VaR, and
the zero-mean Gaussian assumption is not tested here against skew or drift.</p>
</section>"""


def build_report(output_path: Path) -> None:
    chart_data: list[dict] = []
    experiments = []
    sections = []
    for simulation in simulations().values():
        experiment = run_simulation(simulation)
        experiments.append(experiment)
        chart_ids = (f"chart-{2 * len(sections)}", f"chart-{2 * len(sections) + 1}")
        sections.append(
            _experiment_section(experiment, chart_ids, chart_data)
        )
    sections_text = "\n".join(sections)
    chart_json = json.dumps(chart_data, separators=(",", ":"))
    first_dates = (
        f"{_fmt_date(experiments[0].start)} to {_fmt_date(experiments[0].end)}"
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VolatilityLab research report</title>
<style>{CSS}</style>
</head>
<body>
<main>
<header>
<h1>Statistical baselines vs gradient boosting and an MLP for daily volatility</h1>
<p>A reproducible comparison of historical volatility, EWMA,
GARCH(1,1), histogram gradient boosting, and a small neural network on three
seeded simulated return series, with QLIKE, VaR coverage, and Diebold-Mariano
tests with 95% confidence intervals.</p>
</header>

<section>
<h2>Data and setup</h2>
<p>Each series has {PERIODS} business days from 2015-01-01, simulated with
seed {SEED}. All causal models are one-step-ahead: the forecast for day t
uses returns strictly before t. GARCH is fit once on the first
{INITIAL_WINDOW} returns in <code>{html.escape(GARCH_NAME)}</code>, and refits
on an expanding window every {REFIT_EVERY} days in walk-forward GARCH,
gradient boosting, and the MLP. The oracle row is the simulated true
conditional volatility; on the regime series it includes that day's latent
state transition, so it is a privileged benchmark rather than a causal
forecast. Every model is scored on the same {experiments[0].n_obs} days
({first_dates}) after the longest warm-up.</p>
<p>These are synthetic series for checking the methods and the
evaluation code. They are not evidence about real markets.</p>
</section>

<section>
<h2>Math and metrics</h2>
<p>Volatility is the conditional standard deviation of daily log returns.
The parametric model is GARCH(1,1) with constant mean mu:</p>
<div class="formula-block">h[t] = omega + alpha * (r[t-1] - mu)^2 + beta * h[t-1]
forecast for t: sqrt(h[t])</div>
<p>EWMA updates variance with <code>var = decay * var + (1 - decay) * r^2</code>
and historical volatility is the trailing sample standard deviation. The ML
models predict <code>log(max(|r[t]|, floor))</code> and map predictions back
with <code>exp(prediction + (gamma + log 2) / 2)</code>, the E[log|Z|]
correction for a standard normal innovation Z.</p>
<p>QLIKE is evaluated on the volatility forecast f[t], with implied variance
forecast h[t] = f[t]^2 and return r[t]:</p>
<div class="formula-block">L[t] = log(h[t]) + r[t]^2 / h[t]
     = 2 * log(f[t]) + (r[t] / f[t])^2</div>
<p>Terms that do not depend on the forecast are omitted. MAE and RMSE
compare forecasts with |r[t]|. For the VaR check the lower-tail threshold is
<code>norm.ppf(q) * f[t]</code> with q = {VAR_QUANTILE:g}, quantile loss is
the mean pinball loss, a breach is a return strictly below the threshold,
and Kupiec's likelihood-ratio test compares the breach rate with q.</p>
<p>Pairwise differences in mean QLIKE use the Diebold-Mariano test. With loss
differential d[t] = L_a[t] - L_b[t] and sample mean d-bar, the statistic is
d-bar / sqrt(V / n), where V is a Newey-West HAC estimate of the long-run
variance of d[t] with Bartlett weights up to lag floor(4 * (n / 100)^(2/9)).
The 95% intervals are d-bar +/- 1.96 * sqrt(V / n), and p-values are two-sided
normal p-values. Negative differences mean the first model has lower loss.</p>
</section>

{sections_text}

{_findings(experiments)}

<section>
<h2>Limitations</h2>
<ul>
<li>All three series are simulated, single-asset daily returns with zero
drift, and there is one realization per process (seed {SEED}). The DM tests
describe differences along these paths, not Monte Carlo evidence across
simulated paths.</li>
<li>Real returns have leverage effects, jumps, seasonality, and non-Gaussian
dependence that these experiments do not cover.</li>
<li>The ML models use a small hand-built feature set and one fixed
hyperparameter setup; no tuning, realized measures, longer horizons, or
cross-asset features were tried. The comparison does not rule out machine
learning helping in those settings.</li>
<li>QLIKE uses squared returns as the variance proxy, which is noisy daily.
Loss differences are evaluated pairwise against one benchmark across three
series and seven models with no multiple-testing correction, and the normal
DM approximation is approximate for these estimated models and expanding
windows.</li>
<li>The VaR check assumes a zero mean and Gaussian standardized innovations.
It tests the forecast level and unconditional breach frequency, not breach
clustering, skew, or drift.</li>
<li>GARCH and the ML models refit every {REFIT_EVERY} days on an expanding
window; different refit intervals or rolling windows could change the
results.</li>
</ul>
</section>

<footer>
<p>Generated by <code>python reports/build_report.py</code>. The output is
deterministic for the fixed seed and uses no external assets.</p>
</footer>
<script type="application/json" id="chart-data">{chart_json}</script>
<script>{REPORT_JS}</script>
</main>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(document)


def main() -> None:
    build_report(DEFAULT_OUTPUT)
    print(f"wrote {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
