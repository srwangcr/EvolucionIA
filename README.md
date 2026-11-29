# 🧬 EvolucionIA

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-1.70+-orange)](https://www.rust-lang.org/)
[![CI](https://github.com/tu-usuario/evolucionia/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Simulador de mercado con agentes heterogéneos, evolución genética, calibración con datos reales y ejecución remota por cola de trabajos.

**Madurez actual: TRL 8** (sistema completo y calificado por pruebas de regresión deterministas y contenedores reproducibles). El salto a TRL 9 requiere operación nominal sostenida en producción/investigación; no se reclama aquí.

---

## 🏗️ Arquitectura

| Capa | Implementación | Responsabilidad |
|------|----------------|-----------------|
| Motor M2 | Python + Polars | matching vectorizado, fallback Python, multiprocessing opcional |
| Motor M3 | Rust + PyO3 | decisiones, matching y reproducción genética sin GIL, RNG `SmallRng` con semilla congelada |
| Agentes | 6 especies | `miner`, `speculator`, `consumer`, `market_maker`, `arbitrageur`, `regulator` |
| Choques | 4 perfiles | `baseline`, `stable`, `stress`, `none` (deterministas por tick y semilla) |
| Persistencia | SQLAlchemy + SQLite/PostgreSQL | WAL, réplica de lectura opcional, migraciones Alembic |
| Calibración | Optuna + datos OHLCV reales | score compuesto + hechos estilizados (colas pesadas, clustering) |
| Distribución | FastAPI + cola durable + workers | envío de trabajos, claim atómico, resultados JSON |
| Reproducibilidad | huella SHA-256 + manifiesto | baseline por motor, export Parquet/CSV con checksums |

---

## 📦 Instalación

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

# Motor Rust (opcional pero recomendado)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
cd src/evolucionia/_rust && maturin develop --release && cd ../../..
```

Verificación rápida:

```bash
pytest -q                 # 28 pruebas
alembic upgrade head      # esquema + cola de trabajos
```

---

## 🚀 Uso (CLI)

```bash
# Simulación local con motor Rust
evolucionia run --ticks 120 --agents 200 --engine rust --shock-profile baseline

# Reproducir los parámetros calibrados
evolucionia run --engine rust --behavior-file reports/calibration_spy_2024.json

# Backtest contra serie real (normaliza escalas de precio por defecto)
evolucionia backtest --dataset data/spy_ohlcv_2024.csv --output-json backtest.json

# Calibración bayesiana (Optuna) con 20 trials
evolucionia calibrate --dataset data/spy_ohlcv_2024.csv --trials 20 \
  --engine rust --output calibration.json

# Exportar corrida + manifiesto con checksums
evolucionia export --format parquet --output-dir exports

# Benchmark a gran escala (10k agentes / 1k ticks)
SNAPSHOT_EVERY=50 evolucionia benchmark --engine rust --agents 10000 --ticks 1000
```

Variables de entorno relevantes: `DATABASE_URL`, `READ_DATABASE_URL`, `SHOCK_PROFILE`, `SPECIES_CYCLE`, `SNAPSHOT_EVERY`, `INITIAL_AGENTS`, `TICKS`, `SIMULATION_SEED`, `COMPUTE_BACKEND`.

---

## 🌐 API remota y workers

```bash
docker compose up --build --scale worker=4

curl -X POST http://localhost:8000/runs \
  -H 'Content-Type: application/json' \
  -d '{"ticks":120,"agents":200,"engine":"rust","shock_profile":"stress","priority":1}'

curl http://localhost:8000/runs/<job_id>
```

Endpoints: `GET /healthz`, `GET /version`, `POST /runs`, `GET /runs`, `GET /runs/{job_id}`.

Los workers reclaman trabajos con `UPDATE ... WHERE status='queued'` en una transacción (compatible con PostgreSQL y SQLite WAL), por lo que varios workers pueden ejecutar en paralelo sin duplicar trabajos. `evolucionia worker --once` procesa uno y sale, útil para CI y Kubernetes Jobs.

---

## 📊 Evidencia empírica (TRL 6)

- Dataset real: `data/spy_ohlcv_2024.csv` (252 sesiones de SPY en 2024, Yahoo Finance; ver `data/README.md`).
- Calibración: 20 trials, motor Rust, 60 agentes, 120 ticks → mejor score compuesto **19.24** (umbral de aceptación 25). Reporte completo en `reports/calibration_spy_2024.json`.
- Backtest de la configuración calibrada: `reports/backtest_spy_2024.json` (120 puntos alineados, MAPE normalizado 29.88, score 23.13, colas pesadas detectadas).
- Métricas: MAPE sobre series indexadas, gap de retornos/volatilidad, precisión direccional, distancia KS, curtosis en exceso y autocorrelación de retornos absolutos.

**Limitación conocida:** el clustering de volatilidad del simulador aún es inferior al del mercado real (autocorrelación -0.13 vs -0.06 en la corrida calibrada). Es el siguiente objetivo de investigación antes de reclamar TRL 9.

---

## 🧪 Calificación y reproducibilidad (TRL 8)

- Semillas congeladas: `SmallRng` en Rust, `random.Random(seed)` en Python, RNG local en DEAP (sin estado global).
- Baselines SHA-256 por motor: `tests/baselines/python_seed42.json` y `tests/baselines/rust_seed42.json`, regenerables con `python tools/update_baseline.py`.
- Suite de regresión: 28 pruebas que cubren motores, especies, choques, hechos estilizados, calibración, cola/API, exportación y determinismo.
- CI: `.github/workflows/ci.yml` ejecuta la suite en Python 3.11/3.12, compila la extensión Rust, verifica baselines y construye la imagen Docker.
- Empaquetado: `Dockerfile` multi-runtime (Python + Rust), `docker-compose.yml` con PostgreSQL, API, 2 workers y dashboard.

Escala verificada (`reports/benchmark_10k_rust.json`): **10 000 agentes iniciales / 1 000 ticks** en 175 s (~5.7 ticks/s), 1 336 470 transacciones y 66 generaciones en el motor M3.

Para regenerar huellas tras cambiar el motor:

```bash
python tools/update_baseline.py --engine python
python tools/update_baseline.py --engine rust
```

---

## 🗺️ Hoja de ruta de madurez (TRL 4 → 9)

| Nivel | Estado | Evidencia |
|-------|--------|-----------|
| TRL 4 — Validación de componentes | ✅ | Motores M2/M3, DEAP, SQLite WAL, dashboard OHLC |
| TRL 5 — Entorno relevante y expansión | ✅ | 6 especies, 4 perfiles de shock, exportación Parquet/Arrow |
| TRL 6 — Prototipo calibrado con datos empíricos | ✅ | SPY 2024, Optuna + hechos estilizados, reportes en `reports/` |
| TRL 7 — Demostración en entorno operativo | ✅ | API REST, cola durable, workers escalables, benchmark 10k/1k |
| TRL 8 — Sistema calificado y reproducible | ✅ | Semillas congeladas, baselines deterministas, CI, contenedores |
| TRL 9 — Operación nominal sostenida | ⬜ | Requiere despliegue continuo, SLOs y uso real prolongado |

---

## 📄 Licencia

MIT — ver [LICENSE](LICENSE). Los datos de mercado incluidos se usan sólo para investigación; ver `data/README.md`.

**Autor:** srwangcr
