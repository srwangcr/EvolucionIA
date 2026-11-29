from __future__ import annotations

from pathlib import Path

import pandas as pd

from evolucionia.calibration import Calibrator
from evolucionia.config import BehaviorParams, Settings
from evolucionia.simulation import SimulationEngine


def _dataset(path: Path) -> str:
    frame = pd.DataFrame({"date": range(40), "close": [10.0 + 0.05 * (i % 7) for i in range(40)]})
    frame.to_csv(path, index=False)
    return str(path)


def test_calibration_applies_behavior_and_is_deterministic(tmp_path: Path, monkeypatch) -> None:
    dataset = _dataset(tmp_path / "reference.csv")
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'calibration.db'}",
        initial_agents=12,
        ticks=12,
        generation_length=6,
        seed=4,
        shock_profile="none",
    )

    seen: list[tuple[BehaviorParams, int]] = []
    original_run = SimulationEngine.run

    def spy_run(self, ticks=None):
        if self.settings.behavior is not None:
            seen.append((self.settings.behavior, self.settings.seed))
        return original_run(self, ticks)

    monkeypatch.setattr(SimulationEngine, "run", spy_run)

    first = Calibrator(settings, dataset, n_trials=2, study_name="spy-calibration").calibrate()
    second = Calibrator(settings, dataset, n_trials=2, study_name="spy-calibration").calibrate()

    assert first.n_trials == 2
    assert "market_maker_buy_bias" in first.best_params
    assert "price_volatility" in first.best_params
    assert first.best_score == second.best_score
    assert len(seen) == 4
    assert any(behavior.buy_threshold_base == first.best_params["buy_threshold_base"] for behavior, _ in seen)
    assert {seed for _, seed in seen} == {settings.seed}
