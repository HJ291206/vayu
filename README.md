# vayu

PM2.5 forecasting for twelve Indian cities, and a measurement of how far ahead the forecast is worth
anything at all.

The model beats persistence (the assumption that the air stays exactly as it is) by 30 to 37 percent from
one to twelve hours out. It stops beating it somewhere between eighteen and twenty-four hours, and it
never gets that edge back. That crossing is the point of the project.

**[Read the report](https://hj291206.github.io/vayu/)** · 92 days · 27,072 city-hours · 12 cities · one
held-out test window · free data, no API key

## Results

| Horizon | Model MAE | Persistence MAE | Skill |
|---|---|---|---|
| 1 h | 3.5 | 5.0 | +30% |
| 3 h | 9.1 | 13.4 | +32% |
| 6 h | 14.1 | 22.4 | +37% |
| 12 h | 20.3 | 29.3 | +31% |
| 18 h | 20.6 | 28.3 | +27% |
| 24 h | 21.6 | 21.5 | -1% |
| next 24 h mean | 15.1 | 16.9 | +11% |

MAE in µg/m³, measured on the last 14 days of the window, which the model never saw. Skill is the
reduction in MAE against persistence.

Other things the data says:

- Delhi and Lucknow averaged 111 µg/m³ over the last 30 days. Every day of the last 30 was above the WHO
  guideline in both cities. All twelve cities averaged above the WHO guideline over the month, and seven
  averaged above India's 24-hour standard of 60.
- Within a city, PM2.5 falls with wind speed (r = -0.32), mixing-layer height (-0.25), temperature
  (-0.42) and rain (-0.25). Cold, still, shallow air is dirty air.
- The daily cycle has two peaks: sunrise, while the boundary layer is still shallow, and after sunset
  when traffic returns and the layer collapses.

## Running it

```bash
pip install -r requirements.txt
python fetch_data.py      # 12 cities x 92 days from Open-Meteo, no key needed
python build_dataset.py   # tidy hourly table and features
python train.py           # model selection, held-out evaluation, live nowcast
python analytics.py       # city rankings, diurnal and weekday profiles, driver statistics
python report.py          # charts and the self-contained index.html
```

About a minute end to end on a laptop. Outputs land in `results/`, `img/` and `index.html`.

## Data

Hourly air quality (PM2.5, PM10, NO₂, O₃, CO, SO₂) and weather (temperature, humidity, wind, pressure,
cloud, rain, mixing-layer height) from [Open-Meteo](https://open-meteo.com/): CAMS modelled air-quality
fields and ERA5/IFS weather. Free, no key, CC-BY-4.0. Cities: Delhi, Mumbai, Kolkata, Bengaluru, Chennai,
Hyderabad, Lucknow, Patna, Ahmedabad, Jaipur, Chandigarh, Kanpur.

## Method

- **Target.** PM2.5 at +1 to +24 hours, plus the mean of the next 24 hours. The model learns the change
  from the current reading, which beat learning the level directly on every horizon I tried.
- **Features.** Pollution lags from 1 to 48 hours, rolling means and variability, the PM2.5/PM10 ratio,
  gas lags, wind as vector components, 24-hour rainfall, mixing-layer height, time of day, time of year,
  city.
- **Split.** By time only. Train up to 28 days before the end of the window, 14 days for model selection,
  final 14 days held out and reported. No shuffling, no leakage, every feature available at forecast
  time.
- **Baselines.** Persistence (current reading, or last 24-hour mean for the daily product) and
  same-hour-yesterday.
- **Metric.** MAE in µg/m³, with RMSE and bias in `metrics.json`.

## What this cannot tell you

The air-quality inputs are modelled gridded fields, not ground monitors, so this measures how well the
atmosphere's own state can be extrapolated, not how well a station reading can. The window is one winter,
so the model has never seen a monsoon. There is no emissions inventory, no fire count and no station
calibration in the pipeline. Treat the numbers as a baseline for what a local model can do with free
data, not as a health advisory.

## Files

```
fetch_data.py       pull raw JSON from Open-Meteo
build_dataset.py    merge, engineer features, write data/processed/hourly.csv.gz
train.py            model selection, held-out evaluation, live nowcast, metrics.json
analytics.py        city rankings, diurnal and weekday profiles, driver statistics
report.py           matplotlib charts and the self-contained report
index.html          the published report, charts inlined
results/            metrics, holdout predictions, fitted models
```

## Licence

MIT. Data belongs to Open-Meteo and its upstream providers (CAMS, ECMWF).

Built with AI pair-programming assistance (Instinct) for code and analysis, with the design choices,
evaluation and write-up reviewed by hand.
