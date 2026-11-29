"""Perfiles macroeconómicos deterministas para los shocks del mercado."""

from __future__ import annotations

from dataclasses import dataclass
import random

SHOCK_PROFILES = ("baseline", "stable", "stress", "none")


@dataclass(frozen=True)
class ShockProfile:
    name: str
    description: str


PROFILES: dict[str, ShockProfile] = {
    "baseline": ShockProfile("baseline", "Shocks periódicos de 2008-2012: expansión, contracción y rebote."),
    "stable": ShockProfile("stable", "Régimen de baja volatilidad con shocks atenuados."),
    "stress": ShockProfile("stress", "Régimen de estrés: shocks más frecuentes y severos, con ruido determinista."),
    "none": ShockProfile("none", "Sin shocks externos; sirve como control experimental."),
}


def normalize_shock_profile(profile: str | None) -> str:
    normalized = (profile or "baseline").strip().lower()
    if normalized not in SHOCK_PROFILES:
        raise ValueError(f"Perfil de shock desconocido '{profile}'. Válidos: {', '.join(SHOCK_PROFILES)}")
    return normalized


def shock_factor(tick: int, profile: str = "baseline", seed: int = 42) -> float:
    """Devuelve el multiplicador de shock de un tick (determinista)."""
    if tick <= 0:
        return 1.0
    normalized = normalize_shock_profile(profile)
    if normalized == "none":
        return 1.0
    if normalized == "stress":
        rng = random.Random(f"{seed}:{tick}:stress")
        noise = rng.uniform(-0.06, 0.06)
        if tick % 5 == 0:
            return round(1.35 + noise, 6)
        if tick % 8 == 0:
            return round(0.72 + noise, 6)
        if tick % 3 == 0:
            return round(1.12 + noise, 6)
        return round(1.0 + noise * 0.25, 6)
    if normalized == "stable":
        if tick % 20 == 0:
            return 1.05
        if tick % 15 == 0:
            return 0.96
        return 1.0
    # baseline (histórico del proyecto)
    if tick % 15 == 0:
        return 1.25
    if tick % 10 == 0:
        return 0.88
    if tick % 7 == 0:
        return 1.08
    return 1.0


def build_shock_schedule(ticks: int, profile: str = "baseline", seed: int = 42) -> list[float]:
    """Programa completa de shocks, indexada por tick-1."""
    if ticks < 0:
        raise ValueError("El número de ticks no puede ser negativo.")
    normalized = normalize_shock_profile(profile)
    return [shock_factor(tick, normalized, seed) for tick in range(1, ticks + 1)]


def describe_profile(profile: str) -> ShockProfile:
    normalized = normalize_shock_profile(profile)
    return PROFILES[normalized]
