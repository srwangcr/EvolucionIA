"""Regenera la huella determinista usada por la suite de regresión (TRL 8).

Uso: python tools/update_baseline.py --engine python --output tests/baselines/python_seed42.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from evolucionia import ENGINE_VERSION, __version__
from evolucionia.config import Settings
from evolucionia.database import build_engine, session_factory
from evolucionia.export import run_fingerprint
from evolucionia.simulation import SimulationEngine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.helpers import LEAN_SETTINGS_KWARGS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["python", "rust"], default="python")
    parser.add_argument("--output", type=Path, default=Path("tests/baselines/python_seed42.json"))
    args = parser.parse_args()

    settings = Settings(database_url="sqlite:////tmp/opencode/evolucionia_baseline.db", **LEAN_SETTINGS_KWARGS)
    if args.engine == "rust":
        from evolucionia.rust_engine import RustSimulationEngine

        simulation = RustSimulationEngine(settings, session_factory(build_engine(settings.database_url))())
    else:
        simulation = SimulationEngine(settings, session_factory(build_engine(settings.database_url))())
    simulation.run()
    fingerprint = run_fingerprint(build_engine(settings.database_url), simulation.run_id)
    payload = {
        "engine": args.engine,
        "package_version": __version__,
        "engine_version": ENGINE_VERSION,
        "settings": LEAN_SETTINGS_KWARGS,
        "digest": fingerprint["digest"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Baseline {args.engine}: {fingerprint['digest']} -> {args.output}")


if __name__ == "__main__":
    main()
