from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestMetrics:
    aligned_points: int
    mape_price: float
    mean_return_gap: float
    volatility_gap: float
    directional_accuracy: float
    ks_distance: float
    composite_score: float


def _pick_price_column(dataframe: pd.DataFrame) -> str:
    candidates = ["close", "Close", "price", "Price", "close_price"]
    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate
    raise ValueError("El dataset de referencia debe incluir una columna de precio de cierre (close/price).")


def _safe_returns(series: pd.Series) -> pd.Series:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    clean = clean[clean > 0]
    if clean.empty:
        return pd.Series(dtype=float)
    return np.log(clean).diff().dropna()


def _ks_distance(a: pd.Series, b: pd.Series) -> float:
    if a.empty or b.empty:
        return 1.0
    a_values = np.sort(a.to_numpy())
    b_values = np.sort(b.to_numpy())
    merged = np.sort(np.concatenate([a_values, b_values]))
    cdf_a = np.searchsorted(a_values, merged, side="right") / len(a_values)
    cdf_b = np.searchsorted(b_values, merged, side="right") / len(b_values)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def compare_market_series(
    simulated_market: pd.DataFrame,
    real_market: pd.DataFrame,
    *,
    normalize: bool = False,
) -> BacktestMetrics:
    """Compara series de precios.

    ``normalize=True`` reescala ambas series a su primer valor, permitiendo comparar
    un simulador con precio inicial 10 contra un activo real cotizado a 500.
    """
    if simulated_market.empty:
        raise ValueError("No hay snapshots de mercado simulados para validar.")

    sim_prices = pd.to_numeric(simulated_market["close_price"], errors="coerce").dropna().reset_index(drop=True)
    real_col = _pick_price_column(real_market)
    real_prices = pd.to_numeric(real_market[real_col], errors="coerce").dropna().reset_index(drop=True)

    if normalize:
        if sim_prices.empty or real_prices.empty or sim_prices.iloc[0] <= 0 or real_prices.iloc[0] <= 0:
            raise ValueError("No se pueden normalizar series con primer precio no positivo.")
        sim_prices = sim_prices / float(sim_prices.iloc[0])
        real_prices = real_prices / float(real_prices.iloc[0])

    aligned = int(min(len(sim_prices), len(real_prices)))
    if aligned < 8:
        raise ValueError("No hay suficientes datos alineados para backtesting (minimo recomendado: 8 puntos).")

    sim_aligned = sim_prices.iloc[:aligned]
    real_aligned = real_prices.iloc[:aligned]

    epsilon = 1e-9
    mape = float(((sim_aligned - real_aligned).abs() / (real_aligned.abs() + epsilon)).mean() * 100.0)

    sim_returns = _safe_returns(sim_aligned)
    real_returns = _safe_returns(real_aligned)
    returns_aligned = int(min(len(sim_returns), len(real_returns)))
    if returns_aligned == 0:
        raise ValueError("No se pudieron calcular retornos validos para el backtesting.")

    sim_returns = sim_returns.iloc[:returns_aligned]
    real_returns = real_returns.iloc[:returns_aligned]

    mean_gap = float(abs(sim_returns.mean() - real_returns.mean()))
    vol_gap = float(abs(sim_returns.std(ddof=0) - real_returns.std(ddof=0)))

    sim_sign = np.sign(sim_returns.to_numpy())
    real_sign = np.sign(real_returns.to_numpy())
    directional_accuracy = float(np.mean(sim_sign == real_sign))

    sim_std = (sim_returns - sim_returns.mean()) / (sim_returns.std(ddof=0) + epsilon)
    real_std = (real_returns - real_returns.mean()) / (real_returns.std(ddof=0) + epsilon)
    ks_dist = _ks_distance(sim_std, real_std)

    # Lower is better. Combines price fit and stylized-fact behavior.
    score = float((mape * 0.5) + (mean_gap * 100.0 * 0.15) + (vol_gap * 100.0 * 0.15) + ((1.0 - directional_accuracy) * 100.0 * 0.1) + (ks_dist * 100.0 * 0.1))

    return BacktestMetrics(
        aligned_points=aligned,
        mape_price=round(mape, 6),
        mean_return_gap=round(mean_gap, 8),
        volatility_gap=round(vol_gap, 8),
        directional_accuracy=round(directional_accuracy, 6),
        ks_distance=round(ks_dist, 6),
        composite_score=round(score, 6),
    )


def membership_adjustment_recommendations(metrics: BacktestMetrics) -> list[str]:
    recommendations: list[str] = []
    if metrics.volatility_gap > 0.02:
        recommendations.append(
            "Reducir momentum_bias promedio y elevar sell_threshold en especuladores para amortiguar oscilaciones."
        )
    if metrics.directional_accuracy < 0.52:
        recommendations.append(
            "Aumentar el peso de tendencia en reglas de compra/venta para mejorar coherencia direccional."
        )
    if metrics.mape_price > 12.0:
        recommendations.append(
            "Recalibrar buy_threshold/sell_threshold por especie con optimizacion por grid search usando este score compuesto."
        )
    if metrics.ks_distance > 0.25:
        recommendations.append(
            "Ajustar risk_tolerance y reproduction_drive para acercar la distribucion de retornos simulados a la real."
        )
    if not recommendations:
        recommendations.append("El modelo se encuentra razonablemente alineado con la serie de referencia para estas metricas.")
    return recommendations


def load_reference_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


# ============================================================
# Hechos estilizados (TRL 6)
# ============================================================


@dataclass(frozen=True)
class StylizedFacts:
    """Comparación de propiedades estadísticas del mercado simulado vs. real."""

    simulated_excess_kurtosis: float
    real_excess_kurtosis: float
    kurtosis_gap: float
    simulated_autocorrelation: float
    real_autocorrelation: float
    autocorrelation_gap: float
    fat_tails: bool
    volatility_clustering: bool
    penalty: float

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "simulated_excess_kurtosis": round(self.simulated_excess_kurtosis, 6),
            "real_excess_kurtosis": round(self.real_excess_kurtosis, 6),
            "kurtosis_gap": round(self.kurtosis_gap, 6),
            "simulated_autocorrelation": round(self.simulated_autocorrelation, 6),
            "real_autocorrelation": round(self.real_autocorrelation, 6),
            "autocorrelation_gap": round(self.autocorrelation_gap, 6),
            "fat_tails": self.fat_tails,
            "volatility_clustering": self.volatility_clustering,
            "penalty": round(self.penalty, 6),
        }


def log_returns(prices: pd.Series | list[float]) -> pd.Series:
    return _safe_returns(pd.Series(prices))


def excess_kurtosis(returns: pd.Series) -> float:
    """Curtosis en exceso (colas pesadas): 0 equivale a una normal."""
    values = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) < 4:
        return 0.0
    centered = values - values.mean()
    variance = float(np.mean(centered**2))
    if variance <= 1e-12:
        return 0.0
    return float(np.mean(centered**4) / variance**2 - 3.0)


def absolute_return_autocorrelation(returns: pd.Series, lag: int = 1) -> float:
    """Autocorrelación de |retornos|: mide clustering de volatilidad."""
    values = np.abs(pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float))
    if len(values) <= lag + 2:
        return 0.0
    left, right = values[:-lag], values[lag:]
    left_std, right_std = left.std(ddof=0), right.std(ddof=0)
    if left_std <= 1e-12 or right_std <= 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def analyze_stylized_facts(
    simulated_returns: pd.Series,
    real_returns: pd.Series,
    *,
    min_points: int = 20,
) -> StylizedFacts:
    """Evalúa colas pesadas y clustering de volatilidad de ambas series."""
    sim = pd.to_numeric(simulated_returns, errors="coerce").dropna()
    real = pd.to_numeric(real_returns, errors="coerce").dropna()
    if len(sim) < min_points or len(real) < min_points:
        raise ValueError(f"Se necesitan al menos {min_points} retornos para analizar hechos estilizados.")

    sim_kurtosis = excess_kurtosis(sim)
    real_kurtosis = excess_kurtosis(real)
    sim_autocorr = absolute_return_autocorrelation(sim)
    real_autocorr = absolute_return_autocorrelation(real)

    kurtosis_gap = abs(sim_kurtosis - real_kurtosis)
    autocorrelation_gap = abs(sim_autocorr - real_autocorr)
    fat_tails = sim_kurtosis >= min(1.0, max(0.0, real_kurtosis))
    volatility_clustering = sim_autocorr >= min(0.1, max(0.0, real_autocorr))
    penalty = min(100.0, kurtosis_gap * 2.5 + autocorrelation_gap * 50.0)

    return StylizedFacts(
        simulated_excess_kurtosis=sim_kurtosis,
        real_excess_kurtosis=real_kurtosis,
        kurtosis_gap=kurtosis_gap,
        simulated_autocorrelation=sim_autocorr,
        real_autocorrelation=real_autocorr,
        autocorrelation_gap=autocorrelation_gap,
        fat_tails=fat_tails,
        volatility_clustering=volatility_clustering,
        penalty=penalty,
    )


def facts_from_series(
    simulated_market: pd.DataFrame,
    real_market: pd.DataFrame,
    *,
    min_points: int = 20,
) -> StylizedFacts:
    """Atajo para calcular hechos estilizados a partir de precios OHLC."""
    sim_col = "close_price" if "close_price" in simulated_market.columns else _pick_price_column(simulated_market)
    real_col = _pick_price_column(real_market)
    aligned = min(len(simulated_market), len(real_market))
    return analyze_stylized_facts(
        log_returns(simulated_market[sim_col].iloc[:aligned]),
        log_returns(real_market[real_col].iloc[:aligned]),
        min_points=min_points,
    )


def combined_calibration_score(metrics: BacktestMetrics, facts: StylizedFacts | None) -> float:
    """Score de calibración: 70% ajuste de serie, 30% hechos estilizados."""
    if facts is None:
        return metrics.composite_score
    return round(0.7 * metrics.composite_score + 0.3 * facts.penalty, 6)
