"""Descriptive analytics: where and when the air is worst, and what it tracks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WHO_24H = 15.0     # WHO 2021 air quality guideline, 24-hour PM2.5 (ug/m3)
NAAQS_24H = 60.0   # India's national 24-hour standard for PM2.5 (ug/m3)


def main() -> None:
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data/processed/hourly.csv.gz", parse_dates=["time"])
    df = df.sort_values(["city", "time"])
    last30 = df[df.time >= df.time.max() - pd.Timedelta(days=30)]
    out = {"who_24h": WHO_24H, "naaqs_24h": NAAQS_24H,
           "window_start": str(df.time.min()), "window_end": str(df.time.max())}

    # City summary over the last 30 days.
    rows = []
    for city, g in last30.groupby("city"):
        daily = g.set_index("time")["pm2_5"].resample("D").mean()
        rows.append({"city": city,
                     "mean": round(float(g.pm2_5.mean()), 1),
                     "p95": round(float(g.pm2_5.quantile(0.95)), 1),
                     "max": round(float(g.pm2_5.max()), 1),
                     "days_above_who": int((daily > WHO_24H).sum()),
                     "days_above_naaqs": int((daily > NAAQS_24H).sum()),
                     "days": int(daily.notna().sum()),
                     "cleanest_hour": int(g.groupby(g.time.dt.hour).pm2_5.mean().idxmin()),
                     "dirtiest_hour": int(g.groupby(g.time.dt.hour).pm2_5.mean().idxmax())})
    out["city_summary"] = sorted(rows, key=lambda r: r["mean"], reverse=True)

    # National daily series.
    daily_all = df.set_index("time").groupby("city").pm2_5.resample("D").mean().reset_index()
    nat = daily_all.groupby("time").pm2_5.mean().round(1)
    out["daily_national"] = [{"date": str(d.date()), "pm25": float(v)} for d, v in nat.items()]

    # Diurnal shape: Delhi vs the all-city average.
    prof = df.assign(hour=df.time.dt.hour).groupby(["city", "hour"]).pm2_5.mean().round(1)
    out["diurnal"] = {city: [float(prof.loc[(city, h)]) for h in range(24)] for city in sorted(df.city.unique())}
    out["diurnal_all"] = [round(float(df[df.time.dt.hour == h].pm2_5.mean()), 1) for h in range(24)]

    # Weekday shape (pooled, city-demeaned so big cities don't dominate).
    df["pm_demeaned"] = df.pm2_5 - df.groupby("city").pm2_5.transform("mean")
    wk = df.assign(dow=df.time.dt.dayofweek).groupby("dow").pm_demeaned.mean()
    out["weekday"] = [round(float(v), 2) for v in wk]

    # What the air tracks: pooled vs within-city (demeaned) correlations.
    pairs = {"wind_speed_10m": "wind speed", "boundary_layer_height": "mixing-layer height",
             "precip_24h": "rain, last 24 h", "relative_humidity_2m": "humidity",
             "temperature_2m": "temperature"}
    corr = {}
    for col, label in pairs.items():
        sub = df.dropna(subset=[col, "pm_demeaned"])
        corr[col] = {"label": label,
                     "pooled": round(float(sub.pm2_5.corr(sub[col])), 3),
                     "within_city": round(float(sub.pm_demeaned.corr(
                         sub[col] - sub.groupby("city")[col].transform("mean"))), 3)}
    out["correlations"] = corr

    # Binned means: PM2.5 against wind speed and mixing-layer height.
    for col, bins in (("wind_speed_10m", [0, 2, 4, 6, 8, 10, 12, 40]),
                      ("boundary_layer_height", [0, 200, 400, 600, 800, 1000, 1500, 5000])):
        s = df.dropna(subset=[col, "pm_demeaned"]).copy()
        s["bin"] = pd.cut(s[col], bins=bins, right=False)
        agg = s.groupby("bin", observed=True).agg(pm25=("pm2_5", "mean"), n=("pm2_5", "size"),
                                                  rel=("pm_demeaned", "mean"))
        out[f"binned_{col}"] = [{"label": f"{round(i.left)}-{round(i.right)}", "pm25": round(float(r.pm25), 1),
                                 "relative": round(float(r.rel), 1), "n": int(r.n)}
                                for i, r in agg.iterrows()]

    # Worst city-days.
    eps = (df.set_index("time").groupby("city").pm2_5.resample("D").mean()
           .reset_index().dropna().sort_values("pm2_5", ascending=False).head(8))
    out["worst_days"] = [{"city": r.city, "date": str(r.time.date()), "pm25": round(float(r.pm2_5), 1)}
                         for r in eps.itertuples()]

    (ROOT / "results/analytics.json").write_text(json.dumps(out, indent=2))
    print("city ranking (last 30 days, mean PM2.5 ug/m3):")
    for r in out["city_summary"]:
        print(f"  {r['city']:<11} {r['mean']:>6}  days>WHO {r['days_above_who']:>2}/{r['days']}  "
              f"peak hour {r['dirtiest_hour']:>2}:00")
    print("correlations:", {k: (v["pooled"], v["within_city"]) for k, v in corr.items()})


if __name__ == "__main__":
    main()
