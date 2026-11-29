from __future__ import annotations

import argparse
import json
import os
import time
from uuid import uuid4

from .config import BehaviorParams, Settings, load_settings
from .database import (
    build_engine,
    init_db,
    load_latest_run_id,
    load_market_snapshots,
    session_factory,
)
from .export import export_run
from .validation import (
    analyze_stylized_facts,
    load_reference_dataset,
    membership_adjustment_recommendations,
    compare_market_series,
    facts_from_series,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evolucionia")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the market simulation")
    run_parser.add_argument("--ticks", type=int, default=None)
    run_parser.add_argument("--agents", type=int, default=None)
    run_parser.add_argument("--seed", type=int, default=None)
    run_parser.add_argument("--database-url", type=str, default=None)
    run_parser.add_argument("--initial-price", type=float, default=None)
    run_parser.add_argument("--compute-backend", choices=["serial", "process"], default=None)
    run_parser.add_argument("--compute-workers", type=int, default=None)
    run_parser.add_argument("--engine", choices=["python", "rust"], default="python")
    run_parser.add_argument("--shock-profile", choices=["baseline", "stable", "stress", "none"], default=None)
    run_parser.add_argument("--behavior-file", type=str, default=None, help="JSON con 'best_params' de una calibración")

    backtest_parser = subparsers.add_parser("backtest", help="Validate simulation outputs against a real market dataset")
    backtest_parser.add_argument("--dataset", type=str, required=True, help="CSV path with real market prices")
    backtest_parser.add_argument("--run-id", type=str, default=None, help="Simulation run_id to validate (latest by default)")
    backtest_parser.add_argument("--database-url", type=str, default=None)
    backtest_parser.add_argument("--output-json", type=str, default=None, help="Optional path to write metrics as JSON")
    backtest_parser.add_argument("--raw-prices", action="store_true", help="Comparar precios absolutos sin normalizar")

    calibrate_parser = subparsers.add_parser(
        "calibrate",
        help="Calibrate simulation parameters against real market data using Optuna",
    )
    calibrate_parser.add_argument("--dataset", type=str, required=True)
    calibrate_parser.add_argument("--database-url", type=str, default=None)
    calibrate_parser.add_argument("--agents", type=int, default=None)
    calibrate_parser.add_argument("--ticks", type=int, default=None)
    calibrate_parser.add_argument("--trials", type=int, default=100)
    calibrate_parser.add_argument("--study-name", type=str, default="evolucionia_calibration")
    calibrate_parser.add_argument("--output", type=str, default=None)
    calibrate_parser.add_argument("--storage", type=str, default=None, help="Optional Optuna storage URL (sqlite:///...)")
    calibrate_parser.add_argument("--engine", choices=["python", "rust"], default="python")

    export_parser = subparsers.add_parser("export", help="Export a run to Parquet/CSV with a reproducibility manifest")
    export_parser.add_argument("--run-id", type=str, default=None)
    export_parser.add_argument("--database-url", type=str, default=None)
    export_parser.add_argument("--output-dir", type=str, default="exports")
    export_parser.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    export_parser.add_argument("--dataset", type=str, default=None)

    serve_parser = subparsers.add_parser("serve", help="Start the async REST API")
    serve_parser.add_argument("--host", type=str, default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)

    worker_parser = subparsers.add_parser("worker", help="Consume simulation jobs from the durable queue")
    worker_parser.add_argument("--worker-id", type=str, default=None)
    worker_parser.add_argument("--poll-interval", type=float, default=1.0)
    worker_parser.add_argument("--max-jobs", type=int, default=0, help="0 = unlimited")
    worker_parser.add_argument("--once", action="store_true", help="Process at most one job and exit")

    benchmark_parser = subparsers.add_parser("benchmark", help="Run a large-scale scalability benchmark")
    benchmark_parser.add_argument("--agents", type=int, default=10_000)
    benchmark_parser.add_argument("--ticks", type=int, default=1_000)
    benchmark_parser.add_argument("--engine", choices=["python", "rust"], default="rust")
    benchmark_parser.add_argument("--database-url", type=str, default=None)
    benchmark_parser.add_argument("--output-json", type=str, default=None)

    return parser


def _resolve_settings(args: argparse.Namespace) -> Settings:
    base = load_settings()
    behavior = base.behavior
    behavior_file = getattr(args, "behavior_file", None)
    if behavior_file:
        with open(behavior_file, encoding="utf-8") as handle:
            payload = json.load(handle)
        values = payload.get("best_params", payload)
        behavior = BehaviorParams.from_dict(values)
    return Settings(
        database_url=args.database_url or base.database_url,
        initial_agents=args.agents or base.initial_agents,
        ticks=args.ticks or base.ticks,
        generation_length=base.generation_length,
        initial_price=args.initial_price or base.initial_price,
        seed=args.seed or base.seed,
        resource_name=base.resource_name,
        read_database_url=base.read_database_url,
        compute_backend=args.compute_backend or base.compute_backend,
        compute_workers=args.compute_workers or base.compute_workers,
        output_dir=base.output_dir,
        shock_profile=args.shock_profile or base.shock_profile,
        species_cycle=base.species_cycle,
        behavior=behavior,
        snapshot_every=base.snapshot_every,
    )


def run_simulation(args: argparse.Namespace) -> dict:
    settings = _resolve_settings(args)
    engine = build_engine(settings.database_url)
    init_db(engine)
    session = session_factory(engine)()

    try:
        if args.engine == "rust":
            try:
                from .rust_engine import RustSimulationEngine

                simulation = RustSimulationEngine(settings, session)
                print("⚡ Usando motor Rust (M3)")
            except (ImportError, RuntimeError) as exc:
                print(f"⚠️ Motor Rust no disponible: {exc}")
                print("🐍 Usando motor Python (M2)")
                from .simulation import SimulationEngine

                simulation = SimulationEngine(settings, session)
        else:
            from .simulation import SimulationEngine

            simulation = SimulationEngine(settings, session)
            print("🐍 Usando motor Python (M2)")

        simulation.run(settings.ticks)
        return simulation.summary()
    finally:
        session.close()


def run_backtest(args: argparse.Namespace) -> dict:
    base = load_settings()
    database_url = args.database_url or base.database_url
    engine = build_engine(database_url)
    init_db(engine)

    run_id = args.run_id or load_latest_run_id(engine)
    if run_id is None:
        raise ValueError("No hay corridas disponibles para validar.")

    simulated_market = load_market_snapshots(engine, run_id)
    real_market = load_reference_dataset(args.dataset)
    aligned = min(len(simulated_market), len(real_market))
    metrics = compare_market_series(simulated_market, real_market.iloc[:aligned], normalize=not args.raw_prices)
    recommendations = membership_adjustment_recommendations(metrics)
    facts = None
    try:
        facts = facts_from_series(simulated_market.iloc[:aligned], real_market.iloc[:aligned])
    except ValueError:
        try:
            from .validation import log_returns

            facts = analyze_stylized_facts(
                log_returns(simulated_market["close_price"].iloc[:aligned]),
                log_returns(real_market.get("close", real_market.iloc[:, 0]).iloc[:aligned]),
                min_points=8,
            )
        except ValueError:
            facts = None

    result = {
        "run_id": run_id,
        "dataset": args.dataset,
        "metrics": {
            "aligned_points": metrics.aligned_points,
            "mape_price": metrics.mape_price,
            "mean_return_gap": metrics.mean_return_gap,
            "volatility_gap": metrics.volatility_gap,
            "directional_accuracy": metrics.directional_accuracy,
            "ks_distance": metrics.ks_distance,
            "composite_score": metrics.composite_score,
        },
        "stylized_facts": facts.as_dict() if facts else None,
        "membership_recommendations": recommendations,
    }

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)

    return result


def run_export(args: argparse.Namespace) -> dict:
    base = load_settings()
    database_url = args.database_url or base.database_url
    engine = build_engine(database_url)
    run_id = args.run_id or load_latest_run_id(engine)
    if run_id is None:
        raise ValueError("No hay corridas disponibles para exportar.")
    return export_run(
        database_url,
        run_id,
        args.output_dir,
        fmt=args.format,
        dataset=args.dataset,
    )


def run_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("evolucionia.api:app", host=args.host, port=args.port, workers=1)


def run_worker(args: argparse.Namespace) -> None:
    from .jobs import claim_next_job, complete_job, execute_job, fail_job

    base = load_settings()
    worker_id = args.worker_id or f"worker-{os.getpid()}-{uuid4().hex[:6]}"
    processed = 0
    print(f"👷 Worker {worker_id} conectado a {base.database_url}")
    while True:
        job = claim_next_job(base.database_url, worker_id)
        if job is None:
            if args.once or (args.max_jobs and processed >= args.max_jobs):
                break
            time.sleep(max(0.05, args.poll_interval))
            continue
        try:
            print(f"▶️  Ejecutando job {job['job_id']}")
            result = execute_job(base, job)
            complete_job(base.database_url, job["job_id"], result)
            print(f"✅ Job {job['job_id']} completado")
        except Exception as exc:  # noqa: BLE001 - el worker debe sobrevivir a trabajos fallidos
            fail_job(base.database_url, job["job_id"], f"{type(exc).__name__}: {exc}")
            print(f"❌ Job {job['job_id']} falló: {exc}")
        processed += 1
        if args.once or (args.max_jobs and processed >= args.max_jobs):
            break


def run_benchmark(args: argparse.Namespace) -> dict:
    import time as time_module

    base = load_settings()
    settings = Settings(
        database_url=args.database_url or base.database_url,
        initial_agents=args.agents,
        ticks=args.ticks,
        generation_length=max(1, base.generation_length),
        seed=base.seed,
        shock_profile=base.shock_profile,
        species_cycle=base.species_cycle,
        snapshot_every=base.snapshot_every,
    )
    engine = build_engine(settings.database_url)
    init_db(engine)
    session = session_factory(engine)()
    try:
        if args.engine == "rust":
            from .rust_engine import RustSimulationEngine

            simulation = RustSimulationEngine(settings, session)
        else:
            from .simulation import SimulationEngine

            simulation = SimulationEngine(settings, session)
        started = time_module.perf_counter()
        simulation.run(settings.ticks)
        elapsed = time_module.perf_counter() - started
        summary = simulation.summary()
        result = {
            "engine": args.engine,
            "initial_agents": args.agents,
            "final_agents": summary["agents"],
            "ticks": args.ticks,
            "seconds": round(elapsed, 3),
            "ticks_per_second": round(args.ticks / elapsed, 3),
            **summary,
        }
        result.pop("agents", None)
    finally:
        session.close()
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
    return result


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "run":
        summary = run_simulation(args)
        print("\n" + "=" * 50)
        print("Simulation complete")
        print("=" * 50)
        for key, value in summary.items():
            print(f"{key}: {value}")
    elif args.command == "backtest":
        report = run_backtest(args)
        print("\n" + "=" * 50)
        print("Backtesting complete")
        print("=" * 50)
        print(f"run_id: {report['run_id']}")
        print(f"dataset: {report['dataset']}")
        for key, value in report["metrics"].items():
            print(f"{key}: {value}")
        print("stylized_facts:", report["stylized_facts"])
        print("membership_recommendations:")
        for recommendation in report["membership_recommendations"]:
            print(f"- {recommendation}")
    elif args.command == "calibrate":
        from .calibration import calibrate_from_cli

        calibrate_from_cli(args)
    elif args.command == "export":
        report = run_export(args)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.command == "serve":
        run_serve(args)
    elif args.command == "worker":
        run_worker(args)
    elif args.command == "benchmark":
        report = run_benchmark(args)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
