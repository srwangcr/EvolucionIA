"""Calibración automática de parámetros con Optuna sobre series de mercado reales."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from typing import Any

import optuna

from .config import BehaviorParams, Settings, load_settings
from .database import build_engine, init_db, load_market_snapshots, session_factory
from .simulation import SimulationEngine
from .validation import (
    analyze_stylized_facts,
    combined_calibration_score,
    compare_market_series,
    log_returns,
    load_reference_dataset,
)


@dataclass
class CalibrationResult:
    """Resultado de una corrida de calibración."""

    best_params: dict[str, Any]
    best_score: float
    study_name: str
    n_trials: int
    best_metrics: dict[str, float] | None = None
    min_score_for_acceptance: float = 25.0
    accepted: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


class Calibrator:
    """Busca parámetros de composición de agentes que reproduzcan la serie de referencia."""

    def __init__(
        self,
        settings: Settings,
        reference_dataset: str,
        n_trials: int = 100,
        study_name: str = "evolucionia_calibration",
        storage: str | None = None,
        engine: str = "python",
        min_score_for_acceptance: float = 25.0,
    ):
        self.settings = settings
        self.reference_dataset = reference_dataset
        self.n_trials = n_trials
        self.study_name = study_name
        self.storage = storage
        self.engine = engine
        self.min_score_for_acceptance = min_score_for_acceptance
        self.real_market = load_reference_dataset(reference_dataset)
        self.engine_db = build_engine(settings.database_url)
        init_db(self.engine_db)
        self.session_factory = session_factory(self.engine_db)
        self._trial_history: list[dict[str, Any]] = []
        self._best_metrics: dict[str, float] | None = None
        self._best_score = float("inf")

    @staticmethod
    def _suggest_params(trial: optuna.Trial) -> BehaviorParams:
        suggest = trial.suggest_float
        return BehaviorParams(
            buy_threshold_base=suggest("buy_threshold_base", 5.0, 15.0),
            sell_threshold_base=suggest("sell_threshold_base", 10.0, 20.0),
            miner_buy_bias=suggest("miner_buy_bias", 0.6, 1.4),
            speculator_buy_bias=suggest("speculator_buy_bias", 0.6, 1.4),
            consumer_buy_bias=suggest("consumer_buy_bias", 0.6, 1.4),
            market_maker_buy_bias=suggest("market_maker_buy_bias", 0.6, 1.4),
            arbitrageur_buy_bias=suggest("arbitrageur_buy_bias", 0.6, 1.4),
            regulator_buy_bias=suggest("regulator_buy_bias", 0.6, 1.4),
            risk_tolerance_base=suggest("risk_tolerance_base", 0.1, 1.2),
            momentum_bias_base=suggest("momentum_bias_base", 0.1, 1.2),
            reproduction_drive_base=suggest("reproduction_drive_base", 0.2, 1.2),
            price_volatility=suggest("price_volatility", 0.01, 0.15),
        )

    def _run_simulation(self, settings: Settings) -> str:
        session = self.session_factory()
        try:
            if self.engine == "rust":
                from .rust_engine import RustSimulationEngine

                simulation = RustSimulationEngine(settings, session)
            else:
                simulation = SimulationEngine(settings, session)
            simulation.run(settings.ticks)
            return simulation.summary()["run_id"]
        finally:
            session.close()

    def _objective(self, trial: optuna.Trial) -> float:
        params = self._suggest_params(trial)
        # Semilla congelada: todos los trials se comparan bajo el mismo escenario aleatorio.
        run_settings = replace(self.settings, behavior=params, seed=self.settings.seed)
        run_id = self._run_simulation(run_settings)

        simulated_market = load_market_snapshots(self.engine_db, run_id=run_id)
        aligned = min(len(simulated_market), len(self.real_market))
        metrics = compare_market_series(simulated_market, self.real_market.iloc[:aligned], normalize=True)
        facts = None
        try:
            facts = analyze_stylized_facts(
                log_returns(simulated_market.get("close_price", simulated_market.iloc[:, 0]).iloc[:aligned]),
                log_returns(self.real_market.get("close", self.real_market.iloc[:, 0]).iloc[:aligned]),
            )
        except ValueError:
            facts = None

        score = combined_calibration_score(metrics, facts)
        trial.set_user_attr("mape", metrics.mape_price)
        trial.set_user_attr("directional_accuracy", metrics.directional_accuracy)
        trial.set_user_attr("volatility_gap", metrics.volatility_gap)
        trial.set_user_attr("kurtosis_gap", None if facts is None else round(facts.kurtosis_gap, 6))
        self._trial_history.append({"trial": trial.number, "score": score, "params": params.as_dict()})
        if score < self._best_score:
            self._best_score = score
            self._best_metrics = {
                "mape_price": metrics.mape_price,
                "directional_accuracy": metrics.directional_accuracy,
                "volatility_gap": metrics.volatility_gap,
                "ks_distance": metrics.ks_distance,
                "composite_score": metrics.composite_score,
                "stylized_penalty": 0.0 if facts is None else facts.penalty,
            }
        return score

    def calibrate(self) -> CalibrationResult:
        study = optuna.create_study(
            study_name=self.study_name,
            direction="minimize",
            storage=self.storage,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=self.settings.seed),
        )
        study.optimize(self._objective, n_trials=self.n_trials)
        best_trial = study.best_trial
        if self._best_metrics is None:
            self._best_metrics = {
                "mape_price": float(best_trial.user_attrs.get("mape", 0.0)),
                "directional_accuracy": float(best_trial.user_attrs.get("directional_accuracy", 0.0)),
                "volatility_gap": float(best_trial.user_attrs.get("volatility_gap", 0.0)),
                "ks_distance": 0.0,
                "composite_score": float(best_trial.value),
                "stylized_penalty": 0.0,
            }
        score = float(best_trial.value)
        return CalibrationResult(
            best_params=dict(best_trial.params),
            best_score=score,
            study_name=self.study_name,
            n_trials=self.n_trials,
            best_metrics=self._best_metrics,
            min_score_for_acceptance=self.min_score_for_acceptance,
            accepted=score <= self.min_score_for_acceptance,
        )

    def export_results(self, result: CalibrationResult, output_path: str) -> None:
        payload = result.as_dict()
        payload["dataset"] = self.reference_dataset
        payload["engine"] = self.engine
        payload["seed"] = self.settings.seed
        payload["trial_history"] = self._trial_history
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)


def calibrate_from_cli(args: argparse.Namespace) -> CalibrationResult:
    base = load_settings()
    settings = replace(
        base,
        database_url=args.database_url or base.database_url,
        initial_agents=args.agents or base.initial_agents,
        ticks=args.ticks or base.ticks,
    )
    calibrator = Calibrator(
        settings=settings,
        reference_dataset=args.dataset,
        n_trials=args.trials or 100,
        study_name=args.study_name or "evolucionia_calibration",
        storage=args.storage,
        engine=args.engine,
    )
    result = calibrator.calibrate()

    if args.output:
        calibrator.export_results(result, args.output)

    print(f"✅ Calibración completada en {result.n_trials} trials")
    print(f"🏆 Mejor score: {result.best_score:.4f}")
    print(f"📊 Aceptado para TRL 6: {'sí' if result.accepted else 'no'} (umbral {result.min_score_for_acceptance})")
    print("📋 Mejores parámetros:")
    for key, value in result.best_params.items():
        print(f"   {key}: {value:.4f}")
    return result
