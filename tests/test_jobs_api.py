from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evolucionia.api import app
from evolucionia.cli import run_worker
from evolucionia.database import build_engine, init_db, session_factory
from evolucionia.jobs import claim_next_job, enqueue_job, get_job, list_jobs


@pytest.fixture
def database_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    url = f"sqlite:///{tmp_path / 'jobs.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    init_db(build_engine(url))
    return url


def _worker_args(max_jobs: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        worker_id="test-worker",
        poll_interval=0.01,
        max_jobs=max_jobs,
        once=True,
    )


def test_api_enqueues_and_worker_completes_job(database_url: str) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/runs",
            json={"ticks": 6, "agents": 12, "seed": 9, "shock_profile": "none"},
        )
        assert response.status_code == 202
        job_id = response.json()["job_id"]

        pending = client.get(f"/runs/{job_id}")
        assert pending.json()["status"] == "queued"

        run_worker(_worker_args())

        done = client.get(f"/runs/{job_id}")
        payload = done.json()
        assert payload["status"] == "completed"
        assert payload["result"]["summary"]["run_id"]
        assert payload["result"]["summary"]["agents"] >= 12

        assert client.get("/runs").json()["runs"][0]["job_id"] == job_id
        assert client.get("/healthz").json()["status"] == "ok"
        assert client.get("/version").json()["version"]


def test_invalid_job_payload_is_rejected(database_url: str) -> None:
    with TestClient(app) as client:
        response = client.post("/runs", json={"ticks": 0})
        assert response.status_code == 422
        response = client.post("/runs", json={"shock_profile": "unknown"})
        assert response.status_code == 422
        assert client.get("/runs/does-not-exist").status_code == 404


def test_claim_is_atomic_and_failures_are_recorded(database_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    session = session_factory(build_engine(database_url))()
    try:
        job_id = enqueue_job(session, {"ticks": 4, "agents": 8, "seed": 1})
    finally:
        session.close()

    claimed = claim_next_job(database_url, "worker-a")
    assert claimed is not None
    assert claimed["job_id"] == job_id
    assert claim_next_job(database_url, "worker-b") is None

    from sqlalchemy import update

    from evolucionia.database import SimulationJobRow

    engine = build_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            update(SimulationJobRow).where(SimulationJobRow.job_id == job_id).values(status="queued")
        )

    def boom(*args, **kwargs):
        raise RuntimeError("simulated worker failure")

    monkeypatch.setattr("evolucionia.jobs.execute_job", boom)
    import evolucionia.cli as cli

    cli.run_worker(_worker_args())

    job = get_job(database_url, job_id)
    assert job is not None
    assert job["status"] == "failed"
    assert "simulated worker failure" in job["error"]
    assert len(list_jobs(database_url)) == 1
