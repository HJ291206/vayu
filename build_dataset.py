"""Build a tidy hourly dataset (air quality + weather) for 12 Indian cities.

Input : data/raw/{aq,wx}_<City>.json   (produced by src/fetch_data.py)
Output: data/processed/hourly.csv.gz   (one row per city-hour, with features)
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CITIES = ["Delhi", "Mumbai", "Kolkata", "Bengaluru", "Chennai", "Hyderabad",
          "Lucknow", "Patna", "Ahmedabad", "Jaipur", "Chandigarh", "Kanpur"]

LAGS = [1, 2, 3, 6, 12, 24, 25, 48]
ROLLS = [6, 12, 24, 48]


def read_raw(name: str) -> dict:
    plain, gz = ROOT / f"data/raw/{name}.json", ROOT / f"data/raw/{name}.json.gz"
    if plain.exists():
        return json.loads(plain.read_text())
    with gzip.open(gz, "rt") as fh:
        return json.load(fh)


def load_city(city: str) -> pd.DataFrame:
    aq = read_raw(f"aq_{city}")["hourly"]
    wx = read_raw(f"wx_{city}")["hourly"]
    df = pd.DataFrame(aq).merge(pd.DataFrame(wx), on="time", how="inner")
    df["city"] = city
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["city", "time"]).reset_index(drop=True)
    g = df.groupby("city", sort=False)

    # Wind as vector components so direction is continuous.
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_u"] = -df["wind_speed_10m"] * np.sin(rad)
    df["wind_v"] = -df["wind_speed_10m"] * np.cos(rad)

    # Recent pollution history: the strongest signal for the next 24 hours.
    for lag in LAGS:
        df[f"pm25_lag{lag}"] = g["pm2_5"].shift(lag)
    for w in ROLLS:
        df[f"pm25_mean{w}"] = g["pm2_5"].transform(lambda s: s.rolling(w, min_periods=w // 2).mean())
    df["pm25_std24"] = g["pm2_5"].transform(lambda s: s.rolling(24, min_periods=12).std())
    df["pm25_max24"] = g["pm2_5"].transform(lambda s: s.rolling(24, min_periods=12).max())
    df["pm25_delta6"] = df["pm2_5"] - g["pm2_5"].shift(6)
    df["pm10_lag1"] = g["pm10"].shift(1)
    df["pm_ratio"] = df["pm2_5"] / df["pm10"].replace(0, np.nan)
    for v in ["nitrogen_dioxide", "ozone", "carbon_monoxide", "sulphur_dioxide"]:
        df[f"{v}_lag1"] = g[v].shift(1)

    # Weather context: dispersion (wind, mixing height) and washout (rain).
    df["precip_24h"] = g["precipitation"].transform(lambda s: s.rolling(24, min_periods=6).sum())
    df["temp_mean24"] = g["temperature_2m"].transform(lambda s: s.rolling(24, min_periods=12).mean())
    df["rh_mean24"] = g["relative_humidity_2m"].transform(lambda s: s.rolling(24, min_periods=12).mean())

    ts = pd.to_datetime(df["time"])
    df["hour"] = ts.dt.hour
    df["dow"] = ts.dt.dayofweek
    df["doy_sin"] = np.sin(2 * np.pi * ts.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * ts.dt.dayofyear / 365.25)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    return df


def main() -> None:
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    frames = [add_features(load_city(c)) for c in CITIES]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(ROOT / "data/processed/hourly.csv.gz", index=False, compression="gzip")
    print(f"{len(df):,} rows x {df.shape[1]} cols, {df.city.nunique()} cities")
    print("time range:", df.time.min(), "->", df.time.max())
    print("missing pm2_5:", int(df.pm2_5.isna().sum()))


if __name__ == "__main__":
    main()
