# vayu

**How far ahead can you actually see the air?** A 12-hour PM2.5 nowcast for 12 Indian cities, with an
honest measure of when it stops being useful.

[Live report](https://hj291206.github.io/vayu/) · 92 days · 27,072 city-hours · 12 cities · one held-out test window

## What it finds

- A gradient-boosted model cuts PM2.5 forecast error by **30-37%** against persistence from 1 to 12 hours
  ahead (MAE 3.5 vs 5.0 µg/m³ at one hour, 20.3 vs 29.3 at twelve).
- **By 24 hours it has no edge at all** (-0.7%): "the air stays as it is" is as good as the model. Skill
  decays smoothly and dies somewhere between 18 and 24 hours.
- For tomorrow's daily mean the model is **10.8%** better than assuming today repeats.
- Every city except Bengaluru and Chennai was above the WHO guideline on nearly every day of the last
  month. Delhi and Lucknow averaged **111 µg/m³**, seven times the guideline.
- Within a city, PM2.5 falls with wind speed (r = -0.32), mixing-layer height (-0.25) and temperature
  (-0.42), and with rain (-0.25). Cold, still, shallow air is dirty air.

## Quickstart

```bash
pip install -r requirements.txt
python fetch_data.py      # 12 cities x 92 days from Open-Meteo (no API key)
python build_dataset.py   # tidy hourly table + features
python train.py           # model selection, evaluation, live nowcast
python analytics.py       # descriptive statistics
python report.py          # charts + the self-contained index.html
```

Runs end to end in about a minute on a laptop. Outputs land in `results/`, `img/` and `index.html`.

## Data

Hourly air quality (PM2.5, PM10, NO₂, O₃, CO, SO₂) and weather (temperature, humidity, wind, pressure,
cloud, precipitation, mixing-layer height) from [Open-Meteo](https://open-meteo.com/): CAMS modelled
air-quality fields and ERA5/IFS weather. Free, no key, CC-BY-4.0. 12 cities: Delhi, Mumbai, Kolkata,
Bengaluru, Chennai, Hyderabad, Lucknow, Patna, Ahmedabad, Jaipur, Chandigarh, Kanpur.

## Method

- **Target:** PM2.5 at +1 to +24 hours, and the mean of the next 24 hours. The model learns the *change*
  from the current reading, which beat learning the level directly on every horizon tested.
- **Features:** pollution lags (1-48 h), rolling means and variability, PM2.5/PM10 ratio, gas lags, wind
  as vector components, 24-hour rainfall, mixing-layer height, time of day, time of year, city.
- **Split:** strictly by time. Train up to 28 days before the end, 14 days for model selection, final 14
  days held out and reported. No shuffling, no leakage: every feature is available at forecast time.
- **Baselines:** persistence (current reading, or last 24-hour mean for the daily product) and
  same-hour-yesterday.
- **Metric:** MAE in µg/m³, with RMSE and bias in `results/metrics.json`.

## Limitations

The air-quality inputs are modelled gridded fields, not ground monitors, so this measures how well the
atmosphere's own state can be extrapolated, not how well a station reading can. The window is one winter,
so the model has never seen a monsoon. No emissions inventory, no fire counts, no station calibration.
Treat the numbers as a baseline for what a local model can do with free data, not as a health advisory.

## Layout

```
fetch_data.py       pull raw JSON from Open-Meteo
build_dataset.py    merge, engineer features, write data/processed/hourly.csv.gz
train.py            model selection, held-out evaluation, live nowcast, metrics.json
analytics.py        city rankings, diurnal and weekday profiles, driver correlations
report.py           matplotlib charts and the self-contained report
index.html          the published report (GitHub Pages), charts inlined
results/            metrics, holdout predictions, fitted models
```

## Built with

Python, pandas, scikit-learn, matplotlib, Open-Meteo. Built with AI pair-programming assistance
(Instinct) for code and analysis, with the design choices, evaluation and write-up reviewed by hand.

## License

MIT. Data belongs to Open-Meteo and its upstream providers (CAMS, ECMWF).
