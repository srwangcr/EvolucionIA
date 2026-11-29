from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evolucionia.validation import (
    analyze_stylized_facts,
    combined_calibration_score,
    excess_kurtosis,
    facts_from_series,
    log_returns,
    absolute_return_autocorrelation,
    BacktestMetrics,
)


def _metrics(score: float = 10.0) -> BacktestMetrics:
    return BacktestMetrics(
        aligned_points=30,
        mape_price=score,
        mean_return_gap=0.01,
        volatility_gap=0.01,
        directional_accuracy=0.5,
        ks_distance=0.1,
        composite_score=score,
    )


def test_excess_kurtosis_detects_fat_tails() -> None:
    rng = np.random.default_rng(11)
    normal = pd.Series(rng.normal(0, 0.01, 400))
    fat_tailed = pd.Series(rng.standard_t(df=3, size=400) * 0.01)

    assert excess_kurtosis(fat_tailed) > excess_kurtosis(normal) + 1.0
    assert excess_kurtosis(pd.Series([1.0, 1.0, 1.0, 1.0])) == 0.0


def test_autocorrelation_detects_volatility_clustering() -> None:
    rng = np.random.default_rng(7)
    baseline = pd.Series(rng.normal(0, 0.01, 300))
    regimes = np.where((np.arange(300) // 10) % 2 == 0, 1.0, 5.0)
    clustered = pd.Series(rng.normal(0, 0.01, 300) * regimes)

    assert absolute_return_autocorrelation(clustered) > absolute_return_autocorrelation(baseline)


def test_analyze_stylized_facts_reports_gaps_and_passes() -> None:
    rng = np.random.default_rng(3)
    simulated = pd.Series(rng.standard_t(df=3, size=200) * 0.01)
    real = pd.Series(rng.normal(0, 0.01, 200))

    facts = analyze_stylized_facts(simulated, real)
    assert facts.fat_tails is True
    assert facts.kurtosis_gap >= 0
    assert 0 <= facts.autocorrelation_gap <= 2
    assert facts.penalty >= 0
    assert set(facts.as_dict()) >= {"kurtosis_gap", "volatility_clustering", "penalty"}


def test_facts_from_series_and_combined_score() -> None:
    prices = pd.DataFrame({"close_price": np.linspace(100, 110, 30)})
    real = pd.DataFrame({"close": np.linspace(99, 111, 30)})
    facts = facts_from_series(prices, real)

    score = combined_calibration_score(_metrics(20.0), facts)
    assert score == pytest.approx(0.7 * 20.0 + 0.3 * facts.penalty, abs=1e-5)
    assert combined_calibration_score(_metrics(20.0), None) == 20.0


def test_stylized_facts_require_enough_returns() -> None:
    with pytest.raises(ValueError):
        analyze_stylized_facts(log_returns([1, 2, 3]), log_returns([1, 2, 3]))
