#!/usr/bin/env python3
"""Fetch a three-day ensemble-based daily forecast for Resistencia, Argentina."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "public" / "data" / "resistencia_forecast_latest.json"
LATITUDE = -27.4515
LONGITUDE = -58.9867
URL = "https://api.open-meteo.com/v1/forecast"


def main() -> None:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "daily": ",".join((
            "precipitation_sum", "rain_sum", "precipitation_probability_max",
            "precipitation_hours", "temperature_2m_max", "temperature_2m_min",
            "wind_speed_10m_max", "wind_gusts_10m_max",
        )),
        "timezone": "America/Argentina/Cordoba",
        "forecast_days": 5,
        "wind_speed_unit": "kmh",
    }
    request = Request(f"{URL}?{urlencode(params)}", headers={"User-Agent": "VP200-Argentina/1.0"})
    with urlopen(request, timeout=30) as response:
        raw = json.loads(response.read().decode("utf-8"))

    daily = raw["daily"]
    today = datetime.now(ZoneInfo("America/Argentina/Cordoba")).date()
    indices = [i for i, day in enumerate(daily["time"]) if date.fromisoformat(day) > today][:3]
    if len(indices) != 3:
        raise RuntimeError("La fuente no devolvió tres días completos posteriores a hoy.")

    days = []
    for i in indices:
        def value(name: str):
            values = daily.get(name)
            return values[i] if values and i < len(values) else None

        days.append({
            "date": daily["time"][i],
            "precipitationMm": value("precipitation_sum"),
            "rainMm": value("rain_sum"),
            "precipitationProbabilityMaxPct": value("precipitation_probability_max"),
            "precipitationHours": value("precipitation_hours"),
            "temperatureMinC": value("temperature_2m_min"),
            "temperatureMaxC": value("temperature_2m_max"),
            "windMaxKmh": value("wind_speed_10m_max"),
            "gustMaxKmh": value("wind_gusts_10m_max"),
        })

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "location": "Resistencia, Chaco, Argentina",
        "latitude": raw.get("latitude"),
        "longitude": raw.get("longitude"),
        "timezone": raw.get("timezone"),
        "source": "Open-Meteo Forecast API; precipitation probability from ensemble forecast",
        "sourceUrl": URL,
        "modelNote": "Pronóstico diario modelado; los acumulados y probabilidades son estimaciones, no observaciones.",
        "units": {"precipitation": "mm", "probability": "%", "temperature": "°C", "wind": "km/h"},
        "days": days,
        "context": "Los gráficos de circulación, IVT y SALLJ aportan contexto meteorológico, pero la lluvia y su probabilidad provienen del pronóstico numérico de precipitación y del conjunto de modelos.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Pronóstico Resistencia guardado: {OUTPUT}")
    print(f"Días: {days[0]['date']} a {days[-1]['date']}; fuente: Open-Meteo")


if __name__ == "__main__":
    main()
