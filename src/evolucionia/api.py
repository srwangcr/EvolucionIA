"""API REST asíncrona para ejecutar simulaciones en un clúster de workers (TRL 7)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from . import __version__
from .config import DEFAULT_SPECIES_CYCLE, load_settings
from .database import build_engine, init_db, session_factory
from .jobs import InvalidJobPayload, enqueue_job, get_job, list_jobs
from .shocks import SHOCK_PROFILES


@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db(build_engine(_database_url()))
    yield


app = FastAPI(
    title="EvolucionIA API",
    version=__version__,
    description="Cola remota de simulaciones de mercado con agentes heterogéneos.",
    lifespan=lifespan,
)


class SimulationJobRequest(BaseModel):
    ticks: int = Field(default=120, ge=1, le=5_000)
    agents: int = Field(default=200, ge=1, le=50_000)
    seed: int = 42
    engine: str = Field(default="python", pattern="^(python|rust)$")
    backend: str = Field(default="serial", pattern="^(serial|process)$")
    shock_profile: str = Field(default="baseline")
    initial_price: float = Field(default=10.0, gt=0)
    generation_length: int = Field(default=15, ge=1)
    resource: str = "ore"
    species_cycle: list[str] = Field(default=list(DEFAULT_SPECIES_CYCLE), min_length=1)
    behavior: dict[str, float] | None = None
    snapshot_every: int = Field(default=1, ge=1)
    dataset: str | None = Field(default=None, description="Ruta accesible por el worker para backtesting")
    priority: int = Field(default=0, ge=-10, le=10)


def _database_url() -> str:
    return load_settings().database_url


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "database_url": _database_url(),
        "shock_profiles": list(SHOCK_PROFILES),
    }


@app.get("/version")
def version() -> dict[str, str]:
    return {"version": __version__}


@app.post("/runs", status_code=status.HTTP_202_ACCEPTED)
def submit_run(request: SimulationJobRequest) -> dict[str, Any]:
    if request.shock_profile not in SHOCK_PROFILES:
        raise HTTPException(status_code=422, detail=f"shock_profile inválido: {request.shock_profile}")
    settings = load_settings()
    engine = build_engine(settings.database_url)
    init_db(engine)
    session = session_factory(engine)()
    try:
        job_id = enqueue_job(session, request.model_dump(exclude={"priority"}), priority=request.priority)
    except InvalidJobPayload as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        session.close()
    return {
        "job_id": job_id,
        "status": "queued",
        "poll_url": f"/runs/{job_id}",
    }


@app.get("/runs")
def list_runs(limit: int = 50) -> dict[str, Any]:
    return {"runs": list_jobs(_database_url(), min(limit, 200))}


@app.get("/runs/{job_id}")
def get_run(job_id: str) -> dict[str, Any]:
    job = get_job(_database_url(), job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado")
    return job
