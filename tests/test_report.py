from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from reports.build_report import (
    _common_sample,
    build_report,
    simulations,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def generated_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "index.html"
    build_report(path)
    return path.read_text(encoding="utf-8")


def test_simulations_are_deterministic_and_distinct():
    first = simulations()
    second = simulations()

    assert list(first) == ["garch", "regime", "fat_tails"]
    for key in first:
        assert first[key].returns.index.equals(second[key].returns.index)
        assert first[key].returns.to_numpy() == pytest.approx(
            second[key].returns.to_numpy()
        )
        assert first[key].true_vol.to_numpy() == pytest.approx(
            second[key].true_vol.to_numpy()
        )
        assert (first[key].true_vol > 0.0).all()
    assert not first["garch"].returns.equals(first["regime"].returns)


def test_common_sample_trims_warmup_and_rejects_gaps():
    index = pd.bdate_range("2024-01-01", periods=5)
    frame = pd.DataFrame(
        {
            "a": [np.nan, 1.0, 2.0, 3.0, 4.0],
            "b": [0.5, 0.6, 0.7, 0.8, 0.9],
        },
        index=index,
    )

    trimmed = _common_sample(frame)
    assert trimmed.index.equals(index[1:])
    with pytest.raises(ValueError, match="gaps"):
        _common_sample(frame.assign(b=[0.5, np.nan, 0.7, 0.8, 0.9]))
    with pytest.raises(ValueError, match="no forecasts"):
        _common_sample(frame.assign(b=np.nan))


def test_build_report_writes_self_contained_dashboard(generated_report):
    assert generated_report.startswith("<!doctype html>")
    for heading in (
        "Gaussian GARCH(1,1)",
        "Two-regime Markov volatility",
        "GARCH(1,1) with Student-t(5) shocks",
        "Math and metrics",
        "What the numbers show",
        "Limitations",
    ):
        assert heading in generated_report
    assert "mean f / oracle" in generated_report
    assert "DM p =" in generated_report
    assert generated_report.count("<svg viewBox=") >= 6
    assert generated_report.count("<table>") >= 6
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in generated_report
    assert re.search(
        r"\b(?:nan|inf|infinity)\b", generated_report, re.IGNORECASE
    ) is None


def test_committed_dashboard_is_present_and_self_contained():
    committed = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert committed.startswith("<!doctype html>")
    for heading in (
        "Math and metrics",
        "What the numbers show",
        "Limitations",
    ):
        assert heading in committed
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in committed
    assert re.search(
        r"\b(?:nan|inf|infinity)\b", committed, re.IGNORECASE
    ) is None
