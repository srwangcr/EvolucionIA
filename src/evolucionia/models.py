from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal
import random


class Species(str, Enum):
    MINER = "miner"
    SPECULATOR = "speculator"
    CONSUMER = "consumer"
    MARKET_MAKER = "market_maker"
    ARBITRAGEUR = "arbitrageur"
    REGULATOR = "regulator"


Decision = Literal["buy", "sell", "both", "hold"]


def _low_membership(value: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0
    return max(0.0, min(1.0, (threshold - value) / threshold))


def _high_membership(value: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0
    return max(0.0, min(1.0, (value - threshold) / threshold))


def _trend_up(trend: float, price: float) -> float:
    if price <= 0:
        return 0.0
    return max(0.0, min(1.0, trend / price))


def _trend_down(trend: float, price: float) -> float:
    if price <= 0:
        return 0.0
    return max(0.0, min(1.0, (-trend) / price))


@dataclass
class Agent(ABC):
    agent_id: int
    species: Species
    balance: float
    inventory: int
    energy: float
    buy_threshold: float
    sell_threshold: float
    production_rate: int = 1
    risk_tolerance: float = 0.5
    momentum_bias: float = 0.5
    reproduction_drive: float = 0.5
    alive: bool = True
    generation: int = 0

    @abstractmethod
    def decide(self, price: float, trend: float) -> Decision:
        raise NotImplementedError

    @abstractmethod
    def evolve(self, scarcity: float) -> None:
        raise NotImplementedError

    def wealth(self, price: float) -> float:
        return self.balance + self.inventory * price

    def gene_vector(self) -> list[float]:
        return [
            self.buy_threshold,
            self.sell_threshold,
            float(self.production_rate),
            self.risk_tolerance,
            self.momentum_bias,
            self.reproduction_drive,
        ]

    def species_bias(self) -> float:
        biases = {
            Species.MINER: 0.8,
            Species.CONSUMER: 0.35,
            Species.SPECULATOR: 0.6,
            Species.MARKET_MAKER: 0.7,
            Species.ARBITRAGEUR: 0.65,
            Species.REGULATOR: 0.25,
        }
        return biases[self.species]

    def mutate_child(self, new_id: int, rng: random.Random | None = None) -> "Agent":
        source = rng or random

        def jitter(value: float, spread: float) -> float:
            return max(0.5, value * source.uniform(1 - spread, 1 + spread))

        return Agent(
            agent_id=new_id,
            species=self.species,
            balance=max(0.0, self.balance * 0.2),
            inventory=0,
            energy=max(5.0, self.energy * 0.75),
            buy_threshold=jitter(self.buy_threshold, 0.15),
            sell_threshold=jitter(self.sell_threshold, 0.15),
            production_rate=max(1, int(round(jitter(self.production_rate, 0.2)))),
            risk_tolerance=min(1.5, max(0.05, jitter(self.risk_tolerance, 0.2))),
            momentum_bias=min(1.5, max(0.05, jitter(self.momentum_bias, 0.2))),
            reproduction_drive=min(1.5, max(0.05, jitter(self.reproduction_drive, 0.2))),
            alive=True,
            generation=self.generation + 1,
        )


@dataclass
class MinerAgent(Agent):
    species: Species = field(default=Species.MINER, init=False)

    def decide(self, price: float, trend: float) -> Decision:
        price_low = _low_membership(price, self.buy_threshold)
        price_high = _high_membership(price, self.sell_threshold)
        stock_high = _high_membership(float(self.inventory), 2.0)
        energy_low = _low_membership(self.energy, 10.0)
        trend_up = _trend_up(trend, price)

        sell_score = 0.5 * stock_high + 0.3 * price_high + 0.2 * energy_low
        buy_score = 0.35 * price_low + 0.25 * trend_up + 0.4 * (1.0 - self.risk_tolerance)
        if sell_score >= 0.4 and self.inventory > 0:
            return "sell"
        if buy_score >= 0.55 and self.balance >= price:
            return "buy"
        return "hold"

    def evolve(self, scarcity: float) -> None:
        self.energy = max(0.0, self.energy - scarcity * 0.15)
        self.production_rate = max(1, int(round(self.production_rate / max(0.8, scarcity))))
        self.reproduction_drive = max(0.05, self.reproduction_drive * (1 + (1 - scarcity) * 0.02))


@dataclass
class SpeculatorAgent(Agent):
    species: Species = field(default=Species.SPECULATOR, init=False)

    def decide(self, price: float, trend: float) -> Decision:
        price_low = _low_membership(price, self.buy_threshold)
        price_high = _high_membership(price, self.sell_threshold)
        trend_up = _trend_up(trend, price)
        trend_down = _trend_down(trend, price)

        buy_score = 0.4 * price_low + 0.35 * trend_up * self.momentum_bias + 0.25 * (1.0 - self.risk_tolerance)
        sell_score = 0.45 * price_high + 0.35 * trend_down * (1.25 - self.momentum_bias) + 0.2 * self.risk_tolerance
        can_buy = buy_score >= 0.48 and self.balance >= price
        can_sell = sell_score >= 0.48 and self.inventory > 0
        if can_buy and can_sell:
            return "both"
        if can_buy:
            return "buy"
        if can_sell:
            return "sell"
        return "hold"

    def evolve(self, scarcity: float) -> None:
        self.buy_threshold = max(0.5, self.buy_threshold * (1 + scarcity * 0.02))
        self.sell_threshold = max(self.buy_threshold + 0.1, self.sell_threshold * (1 + scarcity * 0.01))
        self.momentum_bias = min(1.5, max(0.05, self.momentum_bias * (1 + (scarcity - 1.0) * 0.03)))


@dataclass
class ConsumerAgent(Agent):
    species: Species = field(default=Species.CONSUMER, init=False)

    def decide(self, price: float, trend: float) -> Decision:
        price_low = _low_membership(price, self.buy_threshold)
        stock_low = _low_membership(float(self.inventory), 3.0)  # ← 2.0 → 3.0
        energy_low = _low_membership(self.energy, 8.0)  # ← 10.0 → 8.0
        buy_score = 0.45 * price_low + 0.35 * stock_low + 0.2 * energy_low
        if buy_score >= 0.42 and self.balance >= price:
            return "buy"
        return "hold"

    def evolve(self, scarcity: float) -> None:
        self.energy = max(0.0, self.energy - scarcity * 0.15)
        self.risk_tolerance = max(0.05, self.risk_tolerance * (1 + scarcity * 0.01))


@dataclass
class MarketMakerAgent(Agent):
    """Agente que ofrece liquidez simultánea capturando el diferencial."""

    species: Species = field(default=Species.MARKET_MAKER, init=False)

    def decide(self, price: float, trend: float) -> Decision:
        spread = max(0.0, self.sell_threshold - self.buy_threshold)
        # Cuanto mayor es el spread capturable, más agresiva es la cotización.
        quote_strength = min(1.0, spread / 5.0)
        trend_adjustment = min(1.0, abs(trend) / max(price, 1e-9)) * self.momentum_bias
        can_buy = self.balance >= price and quote_strength + 0.25 * trend_adjustment >= 0.45
        can_sell = self.inventory > 0 and quote_strength + 0.15 * (1.0 - trend_adjustment) >= 0.45
        if can_buy and can_sell:
            return "both"
        if can_sell:
            return "sell"
        if can_buy:
            return "buy"
        return "hold"

    def evolve(self, scarcity: float) -> None:
        # El market maker estrecha sus cotizaciones bajo escasez para mantener flujo.
        compression = 1.0 - min(0.02, max(-0.02, (scarcity - 1.0) * 0.01))
        self.sell_threshold = max(self.buy_threshold + 0.5, self.sell_threshold * compression)
        self.risk_tolerance = max(0.05, min(1.5, self.risk_tolerance * (1.0 - scarcity * 0.005)))


@dataclass
class ArbitrageurAgent(Agent):
    """Agente que explota desviaciones temporales del precio respecto a su media."""

    species: Species = field(default=Species.ARBITRAGEUR, init=False)

    def decide(self, price: float, trend: float) -> Decision:
        deviation = (self.buy_threshold + self.sell_threshold) / 2.0 - price
        trend_gap = trend * self.momentum_bias
        signal = deviation + trend_gap
        can_buy = signal > 0.35 and self.balance >= price
        can_sell = signal < -0.35 and self.inventory > 0
        if can_buy and can_sell:
            return "both"
        if can_buy:
            return "buy"
        if can_sell:
            return "sell"
        return "hold"

    def evolve(self, scarcity: float) -> None:
        target = (self.buy_threshold + self.sell_threshold) / 2.0
        # Ancla la referencia al nivel de escasez observado.
        self.buy_threshold = max(0.5, self.buy_threshold * (1.0 + (scarcity - 1.0) * 0.01))
        self.sell_threshold = max(target, self.sell_threshold * (1.0 - (scarcity - 1.0) * 0.01))
        self.risk_tolerance = max(0.05, min(1.5, self.risk_tolerance * (1.0 + (1.0 - scarcity) * 0.01)))


@dataclass
class RegulatorAgent(Agent):
    """Agente estabilizador que compra por debajo y vende por encima del rango de referencia."""

    species: Species = field(default=Species.REGULATOR, init=False)

    def decide(self, price: float, trend: float) -> Decision:
        fair_price = (self.buy_threshold + self.sell_threshold) / 2.0
        band = max(0.5, (self.sell_threshold - self.buy_threshold) / 2.0)
        deviation = price - fair_price
        dampening = 1.0 + min(0.5, abs(trend) / max(price, 1e-9)) * self.risk_tolerance
        if deviation > band and self.inventory > 0:
            return "sell"
        if deviation < -band and self.balance >= price:
            return "buy"
        if abs(deviation) > band * dampening and self.inventory > 0:
            return "sell"
        return "hold"

    def evolve(self, scarcity: float) -> None:
        # El regulador mantiene su banda y sólo ajusta el apetito al riesgo.
        self.risk_tolerance = max(0.05, min(1.5, self.risk_tolerance * (1.0 + (scarcity - 1.0) * 0.02)))


def create_agent(
    *,
    agent_id: int,
    species: Species,
    balance: float,
    inventory: int,
    energy: float,
    buy_threshold: float,
    sell_threshold: float,
    production_rate: int = 1,
    risk_tolerance: float = 0.5,
    momentum_bias: float = 0.5,
    reproduction_drive: float = 0.5,
    alive: bool = True,
    generation: int = 0,
) -> Agent:
    payload = {
        "agent_id": agent_id,
        "balance": balance,
        "inventory": inventory,
        "energy": energy,
        "buy_threshold": buy_threshold,
        "sell_threshold": sell_threshold,
        "production_rate": production_rate,
        "risk_tolerance": risk_tolerance,
        "momentum_bias": momentum_bias,
        "reproduction_drive": reproduction_drive,
        "alive": alive,
        "generation": generation,
    }
    if species == Species.MINER:
        return MinerAgent(**payload)
    if species == Species.SPECULATOR:
        return SpeculatorAgent(**payload)
    if species == Species.CONSUMER:
        return ConsumerAgent(**payload)
    if species == Species.MARKET_MAKER:
        return MarketMakerAgent(**payload)
    if species == Species.ARBITRAGEUR:
        return ArbitrageurAgent(**payload)
    if species == Species.REGULATOR:
        return RegulatorAgent(**payload)
    raise ValueError(f"Especie no soportada: {species}")