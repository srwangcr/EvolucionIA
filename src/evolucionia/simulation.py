from __future__ import annotations

from dataclasses import dataclass
import random
from statistics import mean

from sqlalchemy.orm import Session

from .config import BehaviorParams, Settings
from .database import finalize_run, init_db, new_run_id, save_tick, start_run
from .genetics import build_child, build_toolbox, rank_children
from .models import Agent, Species, create_agent
from .scaling import build_decision_backend
from .matching import HybridMatcher
from .shocks import build_shock_schedule, shock_factor

# Perfil por especie: (balance, inventario, energía, producción, multiplicadores).
_SPECIES_PROFILE: dict[Species, tuple[float, int, float, int, float, float, float, float]] = {
    Species.MINER: (100.0, 10, 15.0, 3, 4.5, 0.7, 0.92, 1.21),
    Species.SPECULATOR: (150.0, 5, 12.0, 1, 5.0, 1.6, 1.5, 0.79),
    Species.CONSUMER: (80.0, 3, 18.0, 1, 5.0, 0.4, 0.58, 0.64),
    Species.MARKET_MAKER: (180.0, 8, 14.0, 1, 6.0, 0.5, 0.7, 0.86),
    Species.ARBITRAGEUR: (120.0, 6, 13.0, 1, 4.0, 0.9, 1.0, 1.14),
    Species.REGULATOR: (200.0, 12, 20.0, 1, 6.0, 0.3, 0.3, 0.57),
}


def agent_parameters(species: Species, behavior: BehaviorParams) -> dict[str, float | int]:
    """Parámetros iniciales de un agente, derivados de la configuración de calibración."""
    balance, inventory, energy, production, sell_offset, risk_mul, momentum_mul, reproduction_mul = _SPECIES_PROFILE[species]
    buy_bias_field = f"{species.value}_buy_bias"
    buy_bias = getattr(behavior, buy_bias_field, 1.0)
    return {
        "balance": balance,
        "inventory": inventory,
        "energy": energy,
        "buy_threshold": round(behavior.buy_threshold_base * buy_bias, 4),
        "sell_threshold": round(behavior.buy_threshold_base * buy_bias + sell_offset, 4),
        "production_rate": production,
        "risk_tolerance": round(min(1.5, max(0.05, behavior.risk_tolerance_base * risk_mul)), 4),
        "momentum_bias": round(min(1.5, max(0.05, behavior.momentum_bias_base * momentum_mul)), 4),
        "reproduction_drive": round(min(1.5, max(0.05, behavior.reproduction_drive_base * reproduction_mul)), 4),
    }



@dataclass
class TickResult:
    tick: int
    price: float
    transactions: int
    buyers: int
    sellers: int
    survivors: int


class SimulationEngine:
    def __init__(self, settings: Settings, session: Session):
        self.settings = settings
        self.session = session
        self.rng = random.Random(settings.seed)
        self.agents = self._create_agents(settings.initial_agents)
        self.next_agent_id = settings.initial_agents + 1
        self.price = settings.initial_price
        self.tick_results: list[TickResult] = []
        self.generation_index = 0
        self.run_id = new_run_id()
        self.toolbox = build_toolbox(settings.seed)
        self.decision_backend = build_decision_backend(settings.compute_backend, settings.compute_workers)
        self.matcher = HybridMatcher(threshold=50, seed=settings.seed, resource=settings.resource_name)
        self._shock_schedule = build_shock_schedule(settings.ticks, settings.shock_profile, settings.seed)

    def _create_agents(self, count: int) -> list[Agent]:
        behavior = self.settings.behavior or BehaviorParams()
        cycle = [Species(name) for name in self.settings.species_cycle]
        agents: list[Agent] = []
        for agent_id in range(1, count + 1):
            species = cycle[(agent_id - 1) % len(cycle)]
            agents.append(create_agent(agent_id=agent_id, species=species, **agent_parameters(species, behavior)))
        return agents

    def _macro_shock(self, tick: int) -> float:
        if 1 <= tick <= len(self._shock_schedule):
            return self._shock_schedule[tick - 1]
        return shock_factor(tick, self.settings.shock_profile, self.settings.seed)

    def _alive_agents(self) -> list[Agent]:
        return [agent for agent in self.agents if agent.alive]

    def _produce_resources(self, scarcity: float) -> None:
        for agent in self._alive_agents():
            agent.evolve(scarcity)
            if agent.species == Species.MINER and agent.energy > 0:
                produced = max(1, int(round(agent.production_rate / max(0.75, scarcity))))
                agent.inventory += produced
                agent.energy = max(0.0, agent.energy - 1.25 * scarcity)
            elif agent.species == Species.CONSUMER:
                if agent.inventory > 0:
                    agent.inventory -= 2  # ← Consumen 2 unidades
                    agent.energy = min(20.0, agent.energy + 3.0)
                else:
                    agent.energy = max(0.0, agent.energy - 3.0 * scarcity)
            elif agent.species == Species.MARKET_MAKER:
                # Cobran una comisión por dotar de liquidez al libro.
                agent.balance += 0.25 / max(0.75, scarcity)
                agent.energy = max(0.0, agent.energy - 0.9 * scarcity)
            elif agent.species == Species.ARBITRAGEUR:
                agent.energy = max(0.0, agent.energy - 0.8 * scarcity)
            else:  # SPECULATOR / REGULATOR
                agent.energy = max(0.0, agent.energy - 0.8 * scarcity)

            non_consumers = {Species.SPECULATOR, Species.MARKET_MAKER, Species.ARBITRAGEUR, Species.REGULATOR}
            if agent.energy <= 0 and agent.species not in non_consumers and agent.inventory <= 0:
                agent.alive = False

    def _intent_lists(self, price: float, trend: float) -> tuple[list[Agent], list[Agent]]:
        buyers: list[Agent] = []
        sellers: list[Agent] = []
        alive = self._alive_agents()
        decision_rows = self.decision_backend.evaluate(alive, price, trend)
        by_id = {agent.agent_id: agent for agent in alive}
        for row in decision_rows:
            agent = by_id.get(row.agent_id)
            if agent is None:
                continue
            decision = row.decision
            if decision in ("buy", "both"):
                buyers.append(agent)
            if decision in ("sell", "both"):
                sellers.append(agent)
        return buyers, sellers

    def _execute_market(self, price: float, buyers: list[Agent], sellers: list[Agent]) -> list[dict]:
        """Ejecuta matching usando Polars (vectorizado) o Python (fallback)."""
        if not buyers or not sellers:
            return []

        result = self.matcher.match(buyers, sellers, price, max_quantity=1)
        # El matcher es puro: los balances se actualizan una sola vez aquí.
        self._apply_transactions(result.transactions)
        return result.transactions

    def _apply_transactions(self, transactions: list[dict]) -> None:
        agent_map = {a.agent_id: a for a in self.agents}
        for tx in transactions:
            buyer = agent_map.get(tx["buyer_id"])
            seller = agent_map.get(tx["seller_id"])
            if buyer and seller:
                buyer.balance -= tx["price"]
                buyer.inventory += tx["quantity"]
                seller.balance += tx["price"]
                seller.inventory -= tx["quantity"]

    def _price_update(self, base_price: float, buyers: list[Agent], sellers: list[Agent], shock: float) -> float:
        pressure = len(buyers) - len(sellers)
        alive_count = max(1, len(self._alive_agents()))
        volatility = (self.settings.behavior or BehaviorParams()).price_volatility
        swing = volatility * pressure / alive_count
        updated = base_price * (1 + swing) * shock
        return max(0.75, min(250.0, updated))

    def _select_elite(self, alive_agents: list[Agent]) -> list[Agent]:
        ranked = sorted(alive_agents, key=lambda agent: agent.wealth(self.price), reverse=True)
        elite_count = max(6, len(ranked) // 3)
        return [agent for agent in ranked[:elite_count] if agent.wealth(self.price) >= 85.0]

    def _maybe_reproduce(self) -> None:
        alive = self._alive_agents()
        if len(alive) < 2:
            return

        elite = self._select_elite(alive)
        if len(elite) < 2:
            return

        pairings = rank_children(elite)
        if not pairings:
            return

        target_children = max(2, min(8, int(round(sum(agent.reproduction_drive for agent in elite) / len(elite)))))
        children: list[Agent] = []

        for index in range(target_children):
            parent_a, parent_b = pairings[index % len(pairings)]
            likelihood = min(0.95, (parent_a.reproduction_drive + parent_b.reproduction_drive) / 2.2)
            if self.rng.random() > likelihood:
                continue
            child = build_child(parent_a, parent_b, self.next_agent_id, self.toolbox, self.rng)
            self.next_agent_id += 1
            parent_a.balance *= 0.9
            parent_b.balance *= 0.95
            children.append(child)

        self.agents.extend(children)

    def _remove_extinct_agents(self) -> None:
        for agent in self.agents:
            if agent.alive and agent.balance <= 0 and agent.inventory <= 0 and agent.energy <= 0:
                agent.alive = False

    def _agent_rows(self) -> list[dict]:
        return [
            {
                "agent_id": agent.agent_id,
                "species": agent.species.value,
                "balance": round(agent.balance, 4),
                "inventory": agent.inventory,
                "energy": round(agent.energy, 4),
                "risk_tolerance": round(agent.risk_tolerance, 4),
                "momentum_bias": round(agent.momentum_bias, 4),
                "reproduction_drive": round(agent.reproduction_drive, 4),
                "alive": agent.alive,
                "generation": agent.generation,
            }
            for agent in self.agents
        ]

    def run(self, ticks: int | None = None) -> list[TickResult]:
        init_db(self.session.get_bind())
        total_ticks = ticks or self.settings.ticks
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

        try:
            for tick in range(1, total_ticks + 1):
                shock = self._macro_shock(tick)
                self._produce_resources(shock)
                alive_agents = self._alive_agents()
                trend = previous_close - last_close
                buyers, sellers = self._intent_lists(previous_close, trend)
                open_price = previous_close
                close_price = self._price_update(previous_close, buyers, sellers, shock)
                transactions = self._execute_market(close_price, buyers, sellers)
                price_candidates = [open_price, close_price, *(transaction["price"] for transaction in transactions)]
                high_price = max(price_candidates)
                low_price = min(price_candidates)
                market_row = {
                    "open_price": round(open_price, 4),
                    "high_price": round(high_price, 4),
                    "low_price": round(low_price, 4),
                    "close_price": round(close_price, 4),
                    "shock_factor": round(shock, 4),
                    "buyers_count": len(buyers),
                    "sellers_count": len(sellers),
                    "active_agents": len(alive_agents),
                }
                self.price = close_price
                self.tick_results.append(
                    TickResult(
                        tick=tick,
                        price=close_price,
                        transactions=len(transactions),
                        buyers=len(buyers),
                        sellers=len(sellers),
                        survivors=len(alive_agents),
                    )
                )
                agent_rows = self._agent_rows() if tick % max(1, self.settings.snapshot_every) == 0 else []
                save_tick(self.session, self.run_id, tick, market_row, transactions, agent_rows)

                last_close = previous_close
                previous_close = close_price

                self._remove_extinct_agents()
                if tick % self.settings.generation_length == 0:
                    self._maybe_reproduce()
                    self.generation_index += 1
        finally:
            self.decision_backend.close()

        summary = self.summary()
        finalize_run(self.session, self.run_id, summary)
        self.session.commit()
        return self.tick_results

    def summary(self) -> dict:
        alive = self._alive_agents()
        wealths = [agent.wealth(self.price) for agent in alive]
        return {
            "run_id": self.run_id,
            "agents": len(self.agents),
            "alive": len(alive),
            "final_price": round(self.price, 4),
            "mean_wealth": round(mean(wealths), 4) if wealths else 0.0,
            "generations": self.generation_index,
            "transactions": sum(result.transactions for result in self.tick_results),
        }