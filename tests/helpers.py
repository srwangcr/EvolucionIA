from __future__ import annotations

from pathlib import Path
from typing import Any

from evolucionia.config import Settings
from evolucionia.database import build_engine, session_factory
from evolucionia.export import run_fingerprint
from evolucionia.simulation import SimulationEngine

LEAN_SETTINGS_KWARGS: dict[str, Any] = {
    "initial_agents": 24,
    "ticks": 24,
    "generation_length": 8,
    "seed": 42,
    "shock_profile": "baseline",
}


def run_engine_twice(tmp_path: Path, engine_cls: type = SimulationEngine) -> tuple[str, str]:
    digests: list[str] = []
    for index in range(2):
        settings = Settings(
            database_url=f"sqlite:///{tmp_path / f'determinism_{index}.db'}",
            **LEAN_SETTINGS_KWARGS,
        )
        engine = engine_cls(settings, session_factory(build_engine(settings.database_url))())
        engine.run()
        digests.append(run_fingerprint(build_engine(settings.database_url), engine.run_id)["digest"])
    return digests[0], digests[1]
