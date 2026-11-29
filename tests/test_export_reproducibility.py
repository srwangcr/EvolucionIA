from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolucionia.config import Settings
from evolucionia.database import build_engine, session_factory
from evolucionia.export import export_run, run_fingerprint
from evolucionia.simulation import SimulationEngine

from .helpers import LEAN_SETTINGS_KWARGS, run_engine_twice


def test_fingerprint_is_stable_across_runs(tmp_path: Path) -> None:
    first, second = run_engine_twice(tmp_path)
    assert first == second
    assert len(first) == 64


def test_python_engine_matches_committed_baseline(tmp_path: Path) -> None:
    baseline_path = Path(__file__).parent / "baselines" / "python_seed42.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'baseline.db'}", **LEAN_SETTINGS_KWARGS)
    engine = SimulationEngine(settings, session_factory(build_engine(settings.database_url))())
    engine.run()
    fingerprint = run_fingerprint(build_engine(settings.database_url), engine.run_id)
    assert fingerprint["digest"] == baseline["digest"]


def test_rust_engine_matches_committed_baseline(tmp_path: Path) -> None:
    pytest.importorskip("evolucionia_rust")
    from evolucionia.rust_engine import RustSimulationEngine

    baseline_path = Path(__file__).parent / "baselines" / "rust_seed42.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'rust_baseline.db'}", **LEAN_SETTINGS_KWARGS)
    engine = RustSimulationEngine(settings, session_factory(build_engine(settings.database_url))())
    engine.run()
    fingerprint = run_fingerprint(build_engine(settings.database_url), engine.run_id)
    assert fingerprint["digest"] == baseline["digest"]


def test_export_writes_manifest_with_checksums(tmp_path: Path) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'export.db'}", **LEAN_SETTINGS_KWARGS)
    engine = SimulationEngine(settings, session_factory(build_engine(settings.database_url))())
    engine.run()

    for fmt in ("parquet", "csv"):
        result = export_run(settings.database_url, engine.run_id, tmp_path / "exports", fmt=fmt)
        manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
        assert manifest["fingerprint"] == result["fingerprint"]
        assert set(manifest["files"]) == {"market_snapshots", "transactions", "agent_snapshots"}
        for entry in manifest["files"].values():
            assert Path(entry["path"]).stat().st_size > 0
            assert len(entry["sha256"]) == 64


def test_export_rejects_unknown_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export_run("sqlite://", "missing", tmp_path, fmt="hdf5")
