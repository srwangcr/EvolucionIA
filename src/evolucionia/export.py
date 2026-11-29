"""Exportación reproducible de corridas y huellas deterministas (TRL 8)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import ENGINE_VERSION, __version__
from .database import (
    build_engine,
    load_agent_snapshots,
    load_market_snapshots,
    load_simulation_runs,
    load_transactions,
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def run_fingerprint(engine, run_id: str) -> dict[str, Any]:
    """Huella estable de una corrida: ignora IDs, marcas de tiempo y orden de DB."""
    runs = load_simulation_runs(engine)
    run_row = runs[runs["run_id"] == run_id]
    if run_row.empty:
        raise ValueError(f"No existe la corrida {run_id}")
    row = run_row.iloc[0]
    market = load_market_snapshots(engine, run_id).sort_values("tick")
    canonical = {
        "engine_version": ENGINE_VERSION,
        "package_version": __version__,
        "seed": int(row["seed"]),
        "ticks": int(row["ticks"]),
        "initial_agents": int(row["initial_agents"]),
        "generation_length": int(row["generation_length"]),
        "initial_price": float(row["initial_price"]),
        "resource": str(row["resource_name"]),
        "closes": [round(float(value), 6) for value in market["close_price"]],
        "shocks": [round(float(value), 6) for value in market["shock_factor"]],
        "transactions": [int(value) for value in market.get("buyers_count", pd.Series(dtype=int))],
        "final_price": None if pd.isna(row["final_price"]) else float(row["final_price"]),
        "total_transactions": None if pd.isna(row["total_transactions"]) else int(row["total_transactions"]),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"digest": _sha256(encoded), "canonical": canonical}


def export_run(
    database_url: str,
    run_id: str,
    output_dir: str | Path,
    *,
    fmt: str = "parquet",
    dataset: str | None = None,
) -> dict[str, Any]:
    """Exporta tablas de una corrida a Parquet/CSV junto con un manifiesto con checksums."""
    if fmt not in {"parquet", "csv"}:
        raise ValueError("fmt debe ser 'parquet' o 'csv'")
    target = Path(output_dir) / run_id
    target.mkdir(parents=True, exist_ok=True)
    engine = build_engine(database_url)

    frames = {
        "market_snapshots": load_market_snapshots(engine, run_id),
        "transactions": load_transactions(engine, run_id),
        "agent_snapshots": load_agent_snapshots(engine, run_id),
    }
    files: dict[str, str] = {}
    for name, frame in frames.items():
        path = target / f"{name}.{fmt}"
        if fmt == "parquet":
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=False)
        files[name] = str(path)

    fingerprint = run_fingerprint(engine, run_id)
    manifest = {
        "schema_version": "1.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "engine_version": ENGINE_VERSION,
        "run_id": run_id,
        "dataset": dataset,
        "fingerprint": fingerprint["digest"],
        "files": {
            name: {"path": path, "sha256": _sha256(Path(path).read_bytes())}
            for name, path in files.items()
        },
    }
    manifest_path = target / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"output_dir": str(target), "manifest": str(manifest_path), "files": files, "fingerprint": fingerprint["digest"]}
