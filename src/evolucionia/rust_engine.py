"""Wrapper Python del motor Rust (M3): mismatching, evolución y persistencia."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any

from sqlalchemy.orm import Session

from .config import BehaviorParams, Settings
from .database import finalize_run, init_db, new_run_id, save_tick, start_run
from .models import Species
from .shocks import build_shock_schedule, shock_factor
from .simulation import TickResult, agent_parameters

try:
    import evolucionia_rust

    RUST_AVAILABLE = True
except ImportError:
    try:
        from ._rust import evolucionia_rust

        RUST_AVAILABLE = True
    except ImportError:
        RUST_AVAILABLE = False


class RustSimulationEngine:
    """Motor de simulación con decisiones, matching y genética en Rust."""

    def __init__(self, settings: Settings, session: Session):
        if not RUST_AVAILABLE:
            raise RuntimeError("Módulo Rust no disponible. Compila con 'maturin develop'.")

        self.settings = settings
        self.session = session
        self.tick_results: list[TickResult] = []
        self.run_id = new_run_id()
        agents_data = self._create_agents_data(settings)
        self._rust_engine = evolucionia_rust.RustSimulationEngine(
            agents_data=agents_data,
            initial_price=settings.initial_price,
            seed=settings.seed,
            generation_length=settings.generation_length,
            resource_name=settings.resource_name,
        )
        self.price = float(self._rust_engine.get_price())
        self._shock_schedule = build_shock_schedule(settings.ticks, settings.shock_profile, settings.seed)

    def _create_agents_data(self, settings: Settings) -> list[dict[str, Any]]:
        cycle = [Species(name) for name in settings.species_cycle]
        agents: list[dict[str, Any]] = []
        for agent_id in range(1, settings.initial_agents + 1):
            species = cycle[(agent_id - 1) % len(cycle)]
            payload: dict[str, Any] = {"agent_id": agent_id, "species": species.value}
            payload.update(agent_parameters(species, settings.behavior or BehaviorParams()))
            agents.append(payload)
        return agents

    def _get_agents_from_rust(self) -> list[dict[str, Any]]:
        return self._rust_engine.get_agents()

    def _agent_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "agent_id": data["agent_id"],
                "species": data["species"],
                "balance": round(data["balance"], 4),
                "inventory": data["inventory"],
                "energy": round(data["energy"], 4),
                "risk_tolerance": round(data["risk_tolerance"], 4),
                "momentum_bias": round(data["momentum_bias"], 4),
                "reproduction_drive": round(data["reproduction_drive"], 4),
                "alive": data["alive"],
                "generation": data["generation"],
            }
            for data in self._get_agents_from_rust()
        ]

    def _macro_shock(self, tick: int) -> float:
        if 1 <= tick <= len(self._shock_schedule):
            return self._shock_schedule[tick - 1]
        return shock_factor(tick, self.settings.shock_profile, self.settings.seed)

    def run(self, ticks: int | None = None) -> list[TickResult]:
        total_ticks = ticks or self.settings.ticks
        init_db(self.session.get_bind())
        start_run(
            self.session,
            run_id=self.run_id,
            seed=self.settings.seed,
            ticks=total_ticks,
            initial_agents=self.settings.initial_agents,
            generation_length=self.settings.generation_length,
            initial_price=self.settings.initial_price,
            resource_name=self.settings.resource_name,
        )
        self.session.commit()

        previous_close = self.price
        last_close = self.price

        for tick in range(1, total_ticks + 1):
            shock = self._macro_shock(tick)
            trend = previous_close - last_close
            result = self._rust_engine.run_tick(tick, shock, trend)
            self.price = float(result.price)

            transactions = [
                {
                    "buyer_id": tx[0],
                    "seller_id": tx[1],
                    "resource": self.settings.resource_name,
                    "price": round(tx[2], 4),
                    "quantity": tx[3],
                }
                for tx in result.tx_list
            ]

            open_price = previous_close
            close_price = self.price
            market_row = {
                "open_price": round(open_price, 4),
                "high_price": round(max(open_price, close_price), 4),
                "low_price": round(min(open_price, close_price), 4),
                "close_price": round(close_price, 4),
                "shock_factor": round(shock, 4),
                "buyers_count": result.buyers,
                "sellers_count": result.sellers,
                "active_agents": result.survivors,
            }

            self.tick_results.append(
                TickResult(
                    tick=tick,
                    price=close_price,
                    transactions=result.transactions,
                    buyers=result.buyers,
                    sellers=result.sellers,
                    survivors=result.survivors,
                )
            )
            agent_rows = self._agent_rows() if tick % max(1, self.settings.snapshot_every) == 0 else []
            save_tick(self.session, self.run_id, tick, market_row, transactions, agent_rows)

            last_close = previous_close
            previous_close = close_price

        summary = self.summary()
        finalize_run(self.session, self.run_id, summary)
        self.session.commit()
        return self.tick_results

    def summary(self) -> dict[str, Any]:
        alive = int(self._rust_engine.get_alive_count())
        wealths = [
            data["balance"] + data["inventory"] * self.price
            for data in self._get_agents_from_rust()
            if data["alive"]
        ]
        return {
            "run_id": self.run_id,
            "agents": len(self._get_agents_from_rust()),
            "alive": alive,
            "final_price": round(self.price, 4),
            "mean_wealth": round(mean(wealths), 4) if wealths else 0.0,
            "generations": int(self._rust_engine.get_generation()),
            "transactions": sum(result.transactions for result in self.tick_results),
        }
