"""Cola durable de trabajos y ejecución remota de simulaciones (TRL 7)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .config import BehaviorParams, Settings
from .database import SimulationJobRow, build_engine, init_db, session_factory
from .shocks import SHOCK_PROFILES
from .validation import analyze_stylized_facts, compare_market_series, facts_from_series, load_reference_dataset

MAX_TICKS = 5_000
MAX_AGENTS = 50_000


class InvalidJobPayload(ValueError):
    pass


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    ticks = int(payload.get("ticks", 120))
    agents = int(payload.get("agents", 200))
    if ticks < 1 or ticks > MAX_TICKS:
        raise InvalidJobPayload(f"ticks debe estar entre 1 y {MAX_TICKS}")
    if agents < 1 or agents > MAX_AGENTS:
        raise InvalidJobPayload(f"agents debe estar entre 1 y {MAX_AGENTS}")
    seed = int(payload.get("seed", 42))
    engine_name = str(payload.get("engine", "python")).lower()
    if engine_name not in {"python", "rust"}:
        raise InvalidJobPayload("engine debe ser 'python' o 'rust'")
    normalized = {
        "ticks": ticks,
        "agents": agents,
        "seed": seed,
        "engine": engine_name,
        "backend": str(payload.get("backend", "serial")).lower(),
        "shock_profile": str(payload.get("shock_profile", "baseline")),
        "initial_price": float(payload.get("initial_price", 10.0)),
        "generation_length": int(payload.get("generation_length", 15)),
        "resource": str(payload.get("resource", "ore")),
        "species_cycle": payload.get("species_cycle"),
        "behavior": payload.get("behavior"),
        "dataset": payload.get("dataset"),
        "snapshot_every": max(1, int(payload.get("snapshot_every", 1))),
    }
    if normalized["shock_profile"] not in SHOCK_PROFILES:
        raise InvalidJobPayload(f"shock_profile inválido: {normalized['shock_profile']}")
    if normalized["backend"] not in {"serial", "process"}:
        raise InvalidJobPayload("backend debe ser 'serial' o 'process'")
    return normalized


def settings_from_payload(base: Settings, payload: dict[str, Any]) -> Settings:
    clean = _normalize_payload(payload)
    species_cycle = tuple(clean["species_cycle"]) if clean["species_cycle"] else base.species_cycle
    behavior = BehaviorParams.from_dict(clean["behavior"]) if clean["behavior"] else base.behavior
    return Settings(
        database_url=base.database_url,
        read_database_url=base.read_database_url,
        initial_agents=clean["agents"],
        ticks=clean["ticks"],
        generation_length=max(1, clean["generation_length"]),
        initial_price=clean["initial_price"],
        seed=clean["seed"],
        resource_name=clean["resource"],
        compute_backend=clean["backend"],
        compute_workers=base.compute_workers,
        output_dir=base.output_dir,
        shock_profile=clean["shock_profile"],
        species_cycle=species_cycle,
        behavior=behavior,
        snapshot_every=clean["snapshot_every"],
    )


def enqueue_job(session: Session, payload: dict[str, Any], priority: int = 0) -> str:
    clean = _normalize_payload(payload)
    job_id = uuid4().hex
    session.add(
        SimulationJobRow(
            job_id=job_id,
            status="queued",
            priority=int(priority),
            payload=clean,
        )
    )
    session.commit()
    return job_id


def claim_next_job(database_url: str, worker_id: str) -> dict[str, Any] | None:
    """Reclama un trabajo de forma atómica; varios workers pueden competir."""
    engine = build_engine(database_url)
    init_db(engine)
    now = datetime.now(timezone.utc)
    with engine.begin() as connection:
        row = connection.execute(
            select(SimulationJobRow)
            .where(SimulationJobRow.status == "queued")
            .order_by(SimulationJobRow.priority.desc(), SimulationJobRow.created_at)
            .limit(1)
        ).mappings().first()
        if row is None:
            return None
        claimed = connection.execute(
            update(SimulationJobRow)
            .where(
                SimulationJobRow.job_id == row["job_id"],
                SimulationJobRow.status == "queued",
            )
            .values(
                status="running",
                started_at=now,
                worker_id=worker_id,
                attempts=SimulationJobRow.attempts + 1,
            )
        )
        if claimed.rowcount == 0:
            return None
        result = dict(row)
        result["status"] = "running"
        result["started_at"] = now
        result["worker_id"] = worker_id
        return result


def complete_job(database_url: str, job_id: str, result: dict[str, Any]) -> None:
    engine = build_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            update(SimulationJobRow)
            .where(SimulationJobRow.job_id == job_id)
            .values(status="completed", result=result, completed_at=datetime.now(timezone.utc), error=None)
        )


def fail_job(database_url: str, job_id: str, error: str) -> None:
    engine = build_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            update(SimulationJobRow)
            .where(SimulationJobRow.job_id == job_id)
            .values(status="failed", error=error[:2000], completed_at=datetime.now(timezone.utc))
        )


def list_jobs(database_url: str, limit: int = 50) -> list[dict[str, Any]]:
    engine = build_engine(database_url)
    init_db(engine)
    with engine.begin() as connection:
        rows = connection.execute(
            select(SimulationJobRow).order_by(SimulationJobRow.created_at.desc()).limit(limit)
        ).mappings().all()
    return [
        {
            "job_id": row["job_id"],
            "status": row["status"],
            "priority": row["priority"],
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
            "started_at": row["started_at"].isoformat() if row["started_at"] else None,
            "completed_at": row["completed_at"].isoformat() if row["completed_at"] else None,
            "worker_id": row["worker_id"],
            "attempts": row["attempts"],
            "result": row["result"],
            "error": row["error"],
        }
        for row in rows
    ]


def get_job(database_url: str, job_id: str) -> dict[str, Any] | None:
    engine = build_engine(database_url)
    init_db(engine)
    with engine.begin() as connection:
        row = connection.execute(
            select(SimulationJobRow).where(SimulationJobRow.job_id == job_id)
        ).mappings().first()
    if row is None:
        return None
    return {
        "job_id": row["job_id"],
        "status": row["status"],
        "priority": row["priority"],
        "payload": row["payload"],
        "result": row["result"],
        "error": row["error"],
        "worker_id": row["worker_id"],
        "attempts": row["attempts"],
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        "started_at": row["started_at"].isoformat() if row["started_at"] else None,
        "completed_at": row["completed_at"].isoformat() if row["completed_at"] else None,
    }


def execute_job(base: Settings, job: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta un trabajo reclamado y devuelve el resultado serializable."""
    payload = job["payload"] if isinstance(job["payload"], dict) else _normalize_payload(job["payload"])
    settings = settings_from_payload(base, payload)
    session_factory_ = session_factory(build_engine(settings.database_url))
    session = session_factory_()
    try:
        if settings.compute_backend == "process" and settings.database_url.startswith("sqlite"):
            # ProcessPoolExecutor no puede compartir una sesión SQLite entre procesos.
            settings = Settings(**{**settings.__dict__, "compute_backend": "serial"})
        if payload["engine"] == "rust":
            from .rust_engine import RustSimulationEngine

            simulation = RustSimulationEngine(settings, session)
        else:
            from .simulation import SimulationEngine

            simulation = SimulationEngine(settings, session)
        simulation.run(settings.ticks)
        result: dict[str, Any] = {
            "summary": simulation.summary(),
            "engine": payload["engine"],
            "shock_profile": settings.shock_profile,
        }

        from .database import load_market_snapshots

        dataset = payload.get("dataset")
        if dataset:
            real = load_reference_dataset(dataset)
            simulated = load_market_snapshots(build_engine(settings.database_url), simulation.summary()["run_id"])
            aligned = min(len(simulated), len(real))
            metrics = compare_market_series(simulated, real.iloc[:aligned], normalize=True)
            facts = None
            try:
                facts = facts_from_series(simulated.iloc[:aligned], real.iloc[:aligned])
            except ValueError:
                from .validation import log_returns

                try:
                    facts = analyze_stylized_facts(
                        log_returns(simulated["close_price"].iloc[:aligned]),
                        log_returns(real.get("close", real.iloc[:, 0]).iloc[:aligned]),
                        min_points=8,
                    )
                except ValueError:
                    facts = None
            result["backtest"] = {
                "metrics": {
                    "aligned_points": metrics.aligned_points,
                    "mape_price": metrics.mape_price,
                    "directional_accuracy": metrics.directional_accuracy,
                    "volatility_gap": metrics.volatility_gap,
                    "ks_distance": metrics.ks_distance,
                    "composite_score": metrics.composite_score,
                },
                "stylized_facts": facts.as_dict() if facts else None,
            }
        return result
    finally:
        session.close()
