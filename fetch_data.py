"""Pull hourly air-quality and weather data for 12 Indian cities from Open-Meteo.

Free, no API key. Writes data/raw/{aq,wx}_<City>.json (skips files already there).
"""
import json
import time
from pathlib import Path

import urllib.request

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"

CITIES = {
    "Delhi": (28.6139, 77.2090), "Mumbai": (19.0760, 72.8777), "Kolkata": (22.5726, 88.3639),
    "Bengaluru": (12.9716, 77.5946), "Chennai": (13.0827, 80.2707), "Hyderabad": (17.3850, 78.4867),
    "Lucknow": (26.8467, 80.9462), "Patna": (25.5941, 85.1376), "Ahmedabad": (23.0225, 72.5714),
    "Jaipur": (26.9124, 75.7873), "Chandigarh": (30.7333, 76.7794), "Kanpur": (26.4499, 80.3319),
}
AQ_VARS = "pm2_5,pm10,nitrogen_dioxide,ozone,sulphur_dioxide,carbon_monoxide,us_aqi"
WX_VARS = ("temperature_2m,relative_humidity_2m,dew_point_2m,precipitation,wind_speed_10m,"
           "wind_direction_10m,surface_pressure,cloud_cover,boundary_layer_height")
PAST_DAYS, FORECAST_DAYS = 92, 2


def get(url: str, path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = json.loads(r.read().decode())
            path.write_text(json.dumps(data))
            return data
        except Exception as exc:  # noqa: BLE001 - transient network errors only
            print(f"retry {path.name}: {exc}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for city, (lat, lon) in CITIES.items():
        aq_url = (f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}"
                  f"&hourly={AQ_VARS}&past_days={PAST_DAYS}&forecast_days={FORECAST_DAYS}"
                  f"&timezone=Asia%2FKolkata")
        wx_url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                  f"&hourly={WX_VARS}&past_days={PAST_DAYS}&forecast_days={FORECAST_DAYS}"
                  f"&timezone=Asia%2FKolkata")
        aq = get(aq_url, RAW / f"aq_{city}.json")
        wx = get(wx_url, RAW / f"wx_{city}.json")
        print(f"{city:<11} {len(aq['hourly']['time'])} hours, last {aq['hourly']['time'][-1]}")


if __name__ == "__main__":
    main()
