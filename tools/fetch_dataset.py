"""Descarga la serie OHLCV de referencia (SPY, 2024) desde Yahoo Finance.

Uso: python tools/fetch_dataset.py [--output data/spy_ohlcv_2024.csv]
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
import json

URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/SPY"
    "?period1=1704067200&period2=1735689600&interval=1d&events=history"
)


def fetch(output: Path) -> int:
    request = Request(URL, headers={"User-Agent": "EvolucionIA research dataset fetch/1.0"})
    with urlopen(request, timeout=30) as response:  # noqa: S310 - URL fija y pública
        payload = json.load(response)
    result = payload["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    adjusted = result["indicators"]["adjclose"][0]["adjclose"]
    timestamps = result["timestamp"]

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "open", "high", "low", "close", "adj_close", "volume"])
        for index, timestamp in enumerate(timestamps):
            writer.writerow(
                [
                    datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat(),
                    round(quote["open"][index], 4),
                    round(quote["high"][index], 4),
                    round(quote["low"][index], 4),
                    round(quote["close"][index], 4),
                    round(adjusted[index], 4),
                    quote["volume"][index],
                ]
            )
    return len(timestamps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/spy_ohlcv_2024.csv"))
    args = parser.parse_args()
    rows = fetch(args.output)
    print(f"Descargadas {rows} filas en {args.output}")


if __name__ == "__main__":
    main()
