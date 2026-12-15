"""Train and evaluate PM2.5 forecast models for 12 Indian cities.

Three-way time split (no shuffling, no leakage):
    train : everything before TEST_DAYS + DEV_DAYS ago
    dev   : DEV_DAYS window, used for model selection only
    test  : last TEST_DAYS days, reported and never used for tuning

Baselines to beat: persistence (the air stays as it is now) and, for the
24-hour product, "tomorrow looks like today".
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent
TEST_DAYS, DEV_DAYS = 14, 14
SKILL_HORIZONS = list(range(1, 13)) + [18, 24]
LAGS = (1, 2, 3, 6, 12, 24, 25, 48)

FEATURES = (
    [f"pm25_lag{l}" for l in LAGS]
    + [f"pm25_mean{w}" for w in (6, 12, 24, 48)]
    + ["pm25_std24", "pm25_max24", "pm25_delta6", "pm10_lag1", "pm_ratio"]
    + [f"{v}_lag1" for v in ("nitrogen_dioxide", "ozone", "carbon_monoxide", "sulphur_dioxide")]
    + ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
       "cloud_cover", "boundary_layer_height", "wind_u", "wind_v", "precip_24h",
       "temp_mean24", "rh_mean24"]
    + ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend"]
)
COLS = FEATURES + ["city"]
HGB_KW = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
              min_samples_leaf=40, l2_regularization=5.0, random_state=0)


def scores(y, p):
    e = np.asarray(p) - np.asarray(y)
    return {"mae": round(float(np.mean(np.abs(e))), 2),
            "rmse": round(float(np.sqrt(np.mean(e ** 2))), 2),
            "bias": round(float(np.mean(e)), 2),
            "within_10": round(float(np.mean(np.abs(e) <= 10)), 3)}


def load():
    df = pd.read_csv(ROOT / "data/processed/hourly.csv.gz", parse_dates=["time"])
    return df.sort_values(["city", "time"]).reset_index(drop=True)


def with_target(df, horizon):
    d = df.copy()
    if isinstance(horizon, int):
        d["target"] = d.groupby("city")["pm2_5"].shift(-horizon)
        d["anchor"] = d["pm2_5"]
    else:  # "next24": mean of the next 24 hours, every one of them in the future
        g = d.groupby("city", sort=False)["pm2_5"]
        d["target"] = g.transform(lambda s: s.shift(-1).rolling(24, min_periods=20).mean().shift(-23))
        d["anchor"] = g.transform(lambda s: s.rolling(24, min_periods=20).mean())
    return d.dropna(subset=["target", "pm25_lag1", "pm25_lag24", "pm25_lag48"])


def split(d, dev_start, test_start):
    return (d[d.time < dev_start],
            d[(d.time >= dev_start) & (d.time < test_start)],
            d[d.time >= test_start])


def ridge_delta():
    return Pipeline([("prep", ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), FEATURES),
        ("city", OneHotEncoder(handle_unknown="ignore"), ["city"])])),
        ("m", Ridge(alpha=10.0))])


def hgb(loss="absolute_error"):
    return HistGradientBoostingRegressor(categorical_features=["city"], loss=loss, **HGB_KW)


def main() -> None:
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    df = load()
    last = df.time.max().normalize()
    test_start = last - pd.Timedelta(days=TEST_DAYS)
    dev_start = test_start - pd.Timedelta(days=DEV_DAYS)
    out = {"generated_at": str(pd.Timestamp.now().round("s")), "test_days": TEST_DAYS,
           "dev_days": DEV_DAYS, "data_start": str(df.time.min()), "data_end": str(df.time.max()),
           "n_rows": int(len(df)), "cities": sorted(df.city.unique().tolist()),
           "test_start": str(test_start.date())}

    # ---- model selection on the dev window (level vs delta, losses, ridge) ----
    selection = {}
    for h in (1, 6, 24, "next24"):
        tr, dv, _ = split(with_target(df, h), dev_start, test_start)
        cands = {}
        for loss in ("squared_error", "absolute_error"):
            m = hgb(loss).fit(tr[COLS], tr.target - tr.anchor)
            cands[f"delta_hgb_{loss}"] = float(np.mean(np.abs(dv.anchor + m.predict(dv[COLS]) - dv.target)))
            ml = hgb(loss).fit(tr[COLS], tr.target)
            cands[f"level_hgb_{loss}"] = float(np.mean(np.abs(ml.predict(dv[COLS]) - dv.target)))
        r = ridge_delta().fit(tr[COLS], tr.target - tr.anchor)
        cands["delta_ridge"] = float(np.mean(np.abs(dv.anchor + r.predict(dv[COLS]) - dv.target)))
        selection[str(h)] = {k: round(v, 2) for k, v in sorted(cands.items(), key=lambda kv: kv[1])}
    out["model_selection_dev"] = selection

    # ---- skill curve with the winning setup, scored on the test window ----
    curve, test_preds, models_1_12 = [], {}, {}
    for h in SKILL_HORIZONS + ["next24"]:
        tr, dv, te = split(with_target(df, h), dev_start, test_start)
        m = hgb("absolute_error").fit(tr[COLS], tr.target - tr.anchor)
        pred = te.anchor + m.predict(te[COLS])
        row = {"horizon": str(h), "model": scores(te.target, pred),
               "persistence": scores(te.target, te.anchor),
               "n_test": int(len(te))}
        row["skill_vs_persistence"] = round(1 - row["model"]["mae"] / row["persistence"]["mae"], 3)
        curve.append(row)
        if isinstance(h, int):
            if h in (6, 24):
                test_preds[h] = te.assign(pred=pred)[["time", "city", "pm2_5", "target", "anchor", "pred"]]
                joblib.dump(m, ROOT / f"results/model_h{h}.joblib")
            if h <= 12:
                models_1_12[str(h)] = m
    out["skill"] = {r["horizon"]: r for r in curve}

    # ---- per-city error at the horizons people actually use ----
    per_city = {}
    for h, te in test_preds.items():
        rows = []
        for city, g in te.groupby("city"):
            m, b = scores(g.target, g.pred), scores(g.target, g.anchor)
            rows.append({"city": city, "mae": m["mae"], "persistence_mae": b["mae"],
                         "skill": round(1 - m["mae"] / b["mae"], 3),
                         "mean_pm25": round(float(g.target.mean()), 1)})
        per_city[str(h)] = sorted(rows, key=lambda r: r["mean_pm25"], reverse=True)
        te.to_csv(ROOT / f"results/holdout_h{h}.csv", index=False)
    out["per_city"] = per_city

    # ---- what the 6-hour model leans on ----
    d = with_target(df, 6)
    tr, dv, te = split(d, dev_start, test_start)
    m6 = hgb("absolute_error").fit(tr[COLS], tr.target - tr.anchor)
    pi = permutation_importance(m6, te[COLS], te.target - te.anchor,
                               scoring="neg_mean_absolute_error", n_repeats=5, random_state=0)
    order = np.argsort(pi.importances_mean)[::-1][:12]
    out["importance_h6"] = [{"feature": COLS[i], "delta_mae": round(float(pi.importances_mean[i]), 2)}
                            for i in order]

    # ---- live 12-hour nowcast from each city's newest complete row ----
    live = df.dropna(subset=["pm25_lag48"]).groupby("city").tail(1).set_index("city")
    forecasts = {}
    for city, row in live.iterrows():
        record = row.to_dict()
        record["city"] = city
        frame = pd.DataFrame([record])[COLS]
        forecasts[city] = {"as_of": str(row["time"]), "now": round(float(row["pm2_5"]), 1),
                           "steps": {h: round(float(row["pm2_5"] + m.predict(frame)[0]), 1)
                                     for h, m in models_1_12.items()}}
    out["live_forecast"] = forecasts
    joblib.dump(models_1_12, ROOT / "results/models_1_to_12h.joblib")
    (ROOT / "results/metrics.json").write_text(json.dumps(out, indent=2))

    print("horizon   model_MAE  persistence_MAE   skill")
    for r in curve:
        print(f"{r['horizon']:>7}   {r['model']['mae']:>9}  {r['persistence']['mae']:>15}   "
              f"{r['skill_vs_persistence']:+.1%}")
    print("\ndev selection (h=6):", selection["6"])
    print("top features (h=6):", ", ".join(f"{f['feature']}" for f in out["importance_h6"][:6]))


if __name__ == "__main__":
    main()
