from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import os
from typing import Any

from .shocks import SHOCK_PROFILES, normalize_shock_profile


@dataclass(frozen=True)
class BehaviorParams:
    """Parámetros de composición de agentes (objeto de calibración)."""

    buy_threshold_base: float = 10.0
    sell_threshold_base: float = 14.0
    miner_buy_bias: float = 0.95
    speculator_buy_bias: float = 0.85
    consumer_buy_bias: float = 1.05
    market_maker_buy_bias: float = 1.0
    arbitrageur_buy_bias: float = 0.9
    regulator_buy_bias: float = 1.0
    risk_tolerance_base: float = 0.5
    momentum_bias_base: float = 0.6
    reproduction_drive_base: float = 0.7
    price_volatility: float = 0.08

    def as_dict(self) -> dict[str, float]:
        return {
            field: float(getattr(self, field))
            for field in self.__dataclass_fields__
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "BehaviorParams":
        known = {field: values[field] for field in cls.__dataclass_fields__ if field in values}
        return cls(**{key: float(value) for key, value in known.items()})


DEFAULT_SPECIES_CYCLE = (
    "miner",
    "speculator",
    "consumer",
    "market_maker",
    "arbitrageur",
    "regulator",
)


@dataclass(frozen=True)
class Settings:
    database_url: str
    read_database_url: str | None = None
    initial_agents: int = 200
    ticks: int = 120
    generation_length: int = 15  # ← 30 → 15 (reproducción más frecuente)
    initial_price: float = 10.0
    seed: int = 42
    resource_name: str = "ore"
    compute_backend: str = "serial"
    compute_workers: int = 2
    output_dir: Path = Path(".")
    calibration_file: str | None = None
    shock_profile: str = "baseline"
    species_cycle: tuple[str, ...] = DEFAULT_SPECIES_CYCLE
    behavior: BehaviorParams | None = None
    snapshot_every: int = 1

    def with_behavior(self, behavior: BehaviorParams) -> "Settings":
        return replace(self, behavior=behavior)


def _parse_species_cycle(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_SPECIES_CYCLE
    names = tuple(name.strip().lower() for name in raw.split(",") if name.strip())
    valid = set(DEFAULT_SPECIES_CYCLE)
    unknown = [name for name in names if name not in valid]
    if unknown:
        raise ValueError(f"Especies desconocidas en SPECIES_CYCLE: {unknown}. Válidas: {sorted(valid)}")
    return names or DEFAULT_SPECIES_CYCLE


def load_settings() -> Settings:
    read_database_url = os.getenv("READ_DATABASE_URL")
    compute_workers = int(os.getenv("COMPUTE_WORKERS", "2"))
    return Settings(
        database_url=os.getenv("DATABASE_URL", "sqlite:///evolucionia_runs.db"),
        read_database_url=read_database_url or None,
        initial_agents=int(os.getenv("INITIAL_AGENTS", "200")),
        ticks=int(os.getenv("TICKS", "120")),
        generation_length=int(os.getenv("GENERATION_LENGTH", "15")),
        initial_price=float(os.getenv("INITIAL_PRICE", "10.0")),
        seed=int(os.getenv("SIMULATION_SEED", "42")),
        resource_name=os.getenv("RESOURCE_NAME", "ore"),
        compute_backend=os.getenv("COMPUTE_BACKEND", "serial").strip().lower() or "serial",
        compute_workers=max(1, compute_workers),
        shock_profile=normalize_shock_profile(os.getenv("SHOCK_PROFILE", "baseline")),
        species_cycle=_parse_species_cycle(os.getenv("SPECIES_CYCLE")),
        snapshot_every=max(1, int(os.getenv("SNAPSHOT_EVERY", "1"))),
    )


__all__ = [
    "BehaviorParams",
    "DEFAULT_SPECIES_CYCLE",
    "Settings",
    "SHOCK_PROFILES",
    "load_settings",
]
