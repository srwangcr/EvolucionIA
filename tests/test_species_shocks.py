from __future__ import annotations

import pytest

from evolucionia.config import BehaviorParams, Settings, load_settings
from evolucionia.database import build_engine, session_factory
from evolucionia.models import (
    ArbitrageurAgent,
    MarketMakerAgent,
    RegulatorAgent,
    Species,
    create_agent,
)
from evolucionia.shocks import SHOCK_PROFILES, build_shock_schedule, shock_factor
from evolucionia.simulation import SimulationEngine, agent_parameters


def _agent(agent_id: int, species: Species, **overrides) -> object:
    payload = dict(
        agent_id=agent_id,
        species=species,
        balance=200.0,
        inventory=5,
        energy=10.0,
        buy_threshold=8.0,
        sell_threshold=14.0,
        risk_tolerance=0.5,
        momentum_bias=0.6,
        reproduction_drive=0.6,
    )
    payload.update(overrides)
    return create_agent(**payload)


def test_new_species_are_heterogeneous() -> None:
    market_maker = _agent(1, Species.MARKET_MAKER, inventory=4, buy_threshold=8.0, sell_threshold=14.0)
    arbitrageur = _agent(2, Species.ARBITRAGEUR, buy_threshold=10.0, sell_threshold=14.0)
    regulator = _agent(3, Species.REGULATOR, buy_threshold=9.0, sell_threshold=13.0)

    assert isinstance(market_maker, MarketMakerAgent)
    assert isinstance(arbitrageur, ArbitrageurAgent)
    assert isinstance(regulator, RegulatorAgent)
    assert market_maker.decide(price=10.0, trend=0.0) in {"buy", "sell", "both", "hold"}
    assert arbitrageur.decide(price=20.0, trend=-1.0) == "sell"
    assert regulator.decide(price=20.0, trend=1.0) == "sell"


def test_behavior_params_change_agent_composition(tmp_path) -> None:
    db = f"sqlite:///{tmp_path / 'species.db'}"
    settings = Settings(
        database_url=db,
        initial_agents=12,
        ticks=4,
        seed=5,
        behavior=BehaviorParams(buy_threshold_base=6.0, risk_tolerance_base=1.0),
    )
    engine = SimulationEngine(settings, session_factory(build_engine(db))())
    species = {agent.species for agent in engine.agents}
    thresholds = [agent.buy_threshold for agent in engine.agents]

    assert species == set(Species)
    assert max(thresholds) <= 8.0
    assert agent_parameters(Species.SPECULATOR, BehaviorParams())["sell_threshold"] == pytest.approx(13.5)


def test_shock_profiles_are_deterministic_and_distinguishable() -> None:
    for profile in SHOCK_PROFILES:
        schedule = build_shock_schedule(30, profile, seed=42)
        assert len(schedule) == 30
        assert schedule == [shock_factor(tick, profile, 42) for tick in range(1, 31)]
        assert all(value > 0 for value in schedule)

    assert set(build_shock_schedule(30, "none")) == {1.0}
    assert max(build_shock_schedule(30, "stress")) > max(build_shock_schedule(30, "baseline"))


def test_settings_exposes_shock_profile(monkeypatch) -> None:
    monkeypatch.setenv("SHOCK_PROFILE", "stress")
    monkeypatch.setenv("SPECIES_CYCLE", "miner,market_maker")
    settings = load_settings()
    assert settings.shock_profile == "stress"
    assert settings.species_cycle == ("miner", "market_maker")


def test_matcher_is_pure_and_transactions_apply_once() -> None:
    from evolucionia.matching import HybridMatcher
    from evolucionia.models import Species

    buyers = [_agent(1, Species.CONSUMER, balance=100.0)]
    sellers = [_agent(2, Species.MINER, inventory=3)]
    before = (buyers[0].balance, sellers[0].balance, sellers[0].inventory)
    result = HybridMatcher(threshold=50, seed=1).match(buyers, sellers, price=10.0)
    assert (buyers[0].balance, sellers[0].balance, sellers[0].inventory) == before

    buyer, seller = buyers[0], sellers[0]
    for tx in result.transactions:
        buyer.balance -= tx["price"]
        seller.balance += tx["price"]
        seller.inventory -= tx["quantity"]
    assert buyer.balance == before[0] - 10.0
    assert seller.balance == before[1] + 10.0
    assert seller.inventory == before[2] - 1
