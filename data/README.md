# Dataset de referencia

## `spy_ohlcv_2024.csv`

Serie diaria OHLCV real del ETF **SPY** (State Street SPDR S&P 500 ETF Trust) para el año natural **2024**, con 252 sesiones.

- **Fuente:** Yahoo Finance chart API (`query1.finance.yahoo.com/v8/finance/chart/SPY`, intervalo `1d`).
- **Descarga:** 2026-11-28, con `period1=1704067200`, `period2=1735689600`.
- **Columnas:** `date, open, high, low, close, adj_close, volume`. `close` se usa como serie de validación; `adj_close` se conserva para estudios de retornos totales.
- **Uso:** Dataset empírico de referencia para calibración (`evolucionia calibrate --dataset data/spy_ohlcv_2024.csv`) y backtesting (`evolucionia backtest ...`). No es un dataset sintético.
- **Licencia/attribution:** datos de mercado de Yahoo Finance; se incluye únicamente para investigación y reproducibilidad de este prototipo. No constituye asesoramiento financiero. Para uso comercial, obtener una licencia de datos equivalente.

Para regenerarlo, ver `tools/fetch_dataset.py`.
