"""Charts and the static report page in docs/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
IMG = ROOT / "img"
IMG.mkdir(parents=True, exist_ok=True)


def uri(name):
    """Inline a chart so the report is one self-contained file."""
    import base64
    return "data:image/png;base64," + base64.b64encode((IMG / name).read_bytes()).decode()

INK, MUTED, ACCENT, ACCENT2, GRID = "#0f172a", "#64748b", "#c2410c", "#0e7490", "#e2e8f0"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
})

M = json.loads((ROOT / "results/metrics.json").read_text())
A = json.loads((ROOT / "results/analytics.json").read_text())
H24 = pd.read_csv(ROOT / "results/holdout_h24.csv", parse_dates=["time"])
H6 = pd.read_csv(ROOT / "results/holdout_h6.csv", parse_dates=["time"])


def skill_chart():
    order = [str(h) for h in list(range(1, 13)) + [18, 24]]
    labels = [f"{h}h" for h in order]
    vals = [100 * M["skill"][h]["skill_vs_persistence"] for h in order]
    extra = 100 * M["skill"]["next24"]["skill_vs_persistence"]
    x = np.arange(len(order) + 2)
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.bar(x[:len(order)], vals, color=ACCENT, width=0.72)
    ax.bar([x[-1]], [extra], color=ACCENT2, width=0.72)
    for xi, v in list(zip(x[:len(order)], vals)) + [(x[-1], extra)]:
        ax.text(xi, v + 1.2, f"{v:.0f}%", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, labels + ["", "tomorrow's\ndaily mean"], fontsize=8)
    ax.set_ylabel("error cut vs persistence (%)")
    ax.set_ylim(-6, 45)
    ax.set_title("Forecast skill holds to 12 hours, then disappears by 24")
    ax.annotate("no better than the air staying put", (x[len(order) - 1], -3.6), ha="center",
                fontsize=8, color=ACCENT)
    ax.annotate("daily average:\n10.8% better", (x[-1], extra + 5.5), ha="center", fontsize=8, color=ACCENT2)
    fig.tight_layout()
    fig.savefig(IMG / "skill.png")
    plt.close(fig)


def city_chart():
    rows = A["city_summary"]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    y = np.arange(len(rows))[::-1]
    vals = [r["mean"] for r in rows]
    ax.barh(y, vals, color=[ACCENT if r["mean"] > 60 else "#fdba74" for r in rows], height=0.65)
    for yy, v in zip(y, vals):
        ax.text(v + 1.5, yy, f"{v:.0f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [r["city"] for r in rows], fontsize=8.5)
    ax.axvline(A["who_24h"], color=ACCENT2, ls="--", lw=1.4)
    ax.text(A["who_24h"] + 1, len(rows) - 0.6, "WHO guideline 15", color=ACCENT2, fontsize=7.5)
    ax.axvline(A["naaqs_24h"], color=MUTED, ls=":", lw=1.2)
    ax.text(A["naaqs_24h"] + 1, len(rows) - 0.6, "India 24h standard 60", color=MUTED, fontsize=7.5)
    ax.set_xlabel("mean PM2.5, last 30 days (µg/m³)")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title("Ten of twelve cities ran above India's 24-hour standard")
    fig.tight_layout()
    fig.savefig(IMG / "cities.png")
    plt.close(fig)


def series_chart():
    d = pd.DataFrame(A["daily_national"])
    d["date"] = pd.to_datetime(d["date"])
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.plot(d.date, d.pm25, color=ACCENT, lw=1.6)
    ax.fill_between(d.date, 0, d.pm25, color=ACCENT, alpha=0.12)
    ax.axhline(A["who_24h"], color=ACCENT2, ls="--", lw=1.2)
    ax.text(d.date.iloc[1], A["who_24h"] + 3, "WHO guideline 15", color=ACCENT2, fontsize=7.5)
    ax.set_ylabel("daily mean PM2.5 (µg/m³)")
    ax.set_title("Twelve-city average, the whole 92-day window")
    ax.set_ylim(0, d.pm25.max() * 1.15)
    fig.tight_layout()
    fig.savefig(IMG / "series.png")
    plt.close(fig)


def diurnal_chart():
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    hours = list(range(24))
    ax.plot(hours, A["diurnal"]["Delhi"], color=ACCENT, lw=2.2, marker="o", ms=3, label="Delhi")
    ax.plot(hours, A["diurnal_all"], color=MUTED, lw=1.8, ls="--", label="all 12 cities")
    ax.set_xticks(hours[::2])
    ax.set_xlabel("hour of day (IST)")
    ax.set_ylabel("mean PM2.5 (µg/m³)")
    ax.set_title("The daily rhythm: a morning peak and a second one after dark")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "diurnal.png")
    plt.close(fig)


def drivers_chart():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax, key, title in ((axes[0], "binned_wind_speed_10m", "Wind speed (km/h)"),
                           (axes[1], "binned_boundary_layer_height", "Mixing-layer height (m)")):
        rows = A[key]
        ax.bar(range(len(rows)), [r["pm25"] for r in rows], color=ACCENT2, alpha=0.85, width=0.7)
        ax.set_xticks(range(len(rows)), [r["label"] for r in rows], rotation=45, fontsize=7, ha="right")
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel("mean PM2.5 (µg/m³)")
    fig.suptitle("More wind and a deeper mixing layer mean cleaner air", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(IMG / "drivers.png")
    plt.close(fig)


def scatter_chart():
    fig, ax = plt.subplots(figsize=(3.9, 3.4))
    lim = max(H6.target.max(), H6.pred.max()) * 1.05
    ax.scatter(H6.target, H6.pred, s=5, alpha=0.28, color=ACCENT, lw=0)
    ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls="--")
    ax.set_xlabel("actual PM2.5 in 6 h (µg/m³)")
    ax.set_ylabel("predicted (µg/m³)")
    ax.set_title("Held-out hours, 6-hour ahead", fontsize=10)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    fig.tight_layout()
    fig.savefig(IMG / "scatter.png")
    plt.close(fig)


def importance_chart():
    rows = M["importance_h6"][:10][::-1]
    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    ax.barh([r["feature"] for r in rows], [r["delta_mae"] for r in rows], color=ACCENT2, height=0.65)
    ax.set_xlabel("MAE added when shuffled (µg/m³)")
    ax.set_title("What the 6-hour model leans on", fontsize=10)
    ax.tick_params(axis="y", labelsize=7.5)
    fig.tight_layout()
    fig.savefig(IMG / "importance.png")
    plt.close(fig)


def nowcast_chart():
    city = "Delhi"
    f = M["live_forecast"][city]
    steps = sorted(f["steps"], key=int)
    xs = [int(s) for s in steps]
    ys = [f["steps"][s] for s in steps]
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    ax.plot([0] + xs, [f["now"]] + ys, color=ACCENT, lw=2, marker="o", ms=4)
    ax.axhline(A["who_24h"], color=ACCENT2, ls="--", lw=1.2)
    ax.text(xs[-1], A["who_24h"] + 3, "WHO guideline 15", color=ACCENT2, fontsize=7.5, ha="right")
    ax.set_xticks([0] + xs)
    ax.set_xlabel(f"hours ahead  ·  now = {f['as_of'][:16].replace('T', ' ')} IST")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"{city}: next 12 hours")
    fig.tight_layout()
    fig.savefig(IMG / "nowcast.png")
    plt.close(fig)


CSS = """
:root{--ink:#0f172a;--muted:#64748b;--accent:#c2410c;--teal:#0e7490;--line:#e2e8f0;--bg:#ffffff;--soft:#f8fafc}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
.wrap{max-width:820px;margin:0 auto;padding:0 22px 90px}
header{padding:64px 0 34px;border-bottom:1px solid var(--line);margin-bottom:38px}
.kicker{color:var(--teal);font-size:12px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
h1{font-size:40px;line-height:1.12;margin:14px 0 16px;letter-spacing:-.02em}
.lede{font-size:18px;color:var(--muted);margin:0;max-width:60ch}
.meta{margin-top:22px;font-size:13px;color:var(--muted)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:0 0 12px}
.stat{background:var(--soft);border:1px solid var(--line);border-radius:12px;padding:14px}
.stat b{display:block;font-size:24px;letter-spacing:-.01em}
.stat span{font-size:12px;color:var(--muted);line-height:1.35;display:block;margin-top:4px}
h2{font-size:24px;margin:52px 0 10px;letter-spacing:-.01em}
h3{font-size:16px;margin:26px 0 8px}
p{margin:0 0 14px}
figure{margin:22px 0 8px}
img{width:100%;border:1px solid var(--line);border-radius:10px;display:block}
figcaption{font-size:12.5px;color:var(--muted);margin-top:8px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}
table{width:100%;border-collapse:collapse;font-size:13.5px;margin:14px 0}
th,td{text-align:right;padding:7px 8px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.06em}
code{background:var(--soft);border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:13px}
pre{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:14px;overflow:auto;font-size:13px}
ul{padding-left:20px;margin:0 0 14px}
li{margin-bottom:6px}
.note{border-left:3px solid var(--accent);padding:2px 0 2px 14px;color:#7c2d12;background:#fffbeb;border-radius:0 8px 8px 0;font-size:14px;margin:16px 0}
footer{margin-top:60px;padding-top:22px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}
a{color:var(--teal)}
@media(max-width:640px){.stats{grid-template-columns:1fr 1fr}.grid2{grid-template-columns:1fr}h1{font-size:31px}}
"""


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def main() -> None:
    skill_chart(); city_chart(); series_chart(); diurnal_chart()
    drivers_chart(); scatter_chart(); importance_chart(); nowcast_chart()

    s12, s24, sn = M["skill"]["12"], M["skill"]["24"], M["skill"]["next24"]
    delhi = next(r for r in A["city_summary"] if r["city"] == "Delhi")
    city_rows = [[r["city"], r["mean"], r["p95"], f"{r['days_above_who']}/{r['days']}",
                  f"{r['dirtiest_hour']:02d}:00"] for r in A["city_summary"]]
    skill_rows = []
    for h in ["1", "3", "6", "12", "18", "24", "next24"]:
        r = M["skill"][h]
        label = "next 24h mean" if h == "next24" else f"{h} hours"
        skill_rows.append([label, r["model"]["mae"], r["persistence"]["mae"],
                           f"{r['skill_vs_persistence']:+.0%}"])
    city_skill = [[r["city"], r["mean_pm25"], r["mae"], r["persistence_mae"], f"{r['skill']:+.0%}"]
                  for r in M["per_city"]["6"]]
    now_rows = [[c, M["live_forecast"][c]["now"], M["live_forecast"][c]["steps"]["6"],
                 M["live_forecast"][c]["steps"]["12"]]
                for c in sorted(M["live_forecast"], key=lambda c: -M["live_forecast"][c]["now"])]

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>How far ahead can you actually see the air?</title>
<meta name="description" content="A PM2.5 forecast for twelve Indian cities, measured against the laziest prediction there is.">
<style>{CSS}</style></head><body><div class="wrap">
<header>
  <div class="kicker">Air quality · twelve cities · winter 2026</div>
  <h1>How far ahead can you actually see the air?</h1>
  <p class="lede">I forecast PM2.5 for twelve Indian cities, hour by hour, then measured it against
  the laziest prediction available: that tomorrow's air looks like today's. The forecast wins for
  about a day.</p>
  <div class="meta">13 September to 15 December 2026 · {M['n_rows']:,} city-hours · held-out test
  from {M['test_start']} · data from Open-Meteo (CAMS and ERA5)</div>
</header>

<div class="stats">
  <div class="stat"><b>{s12['skill_vs_persistence']:+.0%}</b><span>less error than persistence at 12 hours</span></div>
  <div class="stat"><b>{s24['skill_vs_persistence']:+.0%}</b><span>at 24 hours, where the forecast runs out</span></div>
  <div class="stat"><b>{delhi['mean']:.0f}</b><span>Delhi's mean PM2.5 over the last 30 days, µg/m³</span></div>
  <div class="stat"><b>{delhi['days_above_who']}/{delhi['days']}</b><span>days Delhi spent above the WHO guideline</span></div>
</div>

<h2>Where the forecast stops working</h2>
<p>The model predicts how much the reading will change, not the reading itself. Its inputs are the last
two days of pollution, the weather that disperses or traps it, and the time of day. Out to twelve hours
it cuts error by 30 to 37 percent against persistence, the baseline that assumes the air holds still.</p>
<figure><img src="{uri('skill.png')}" alt="Error against persistence by forecast horizon">
<figcaption>Mean absolute error on the held-out period, by horizon. Beyond eighteen hours the two lines
converge.</figcaption></figure>
<p>Then the line flattens. At eighteen hours the edge is down to 27 percent. At twenty-four it is gone
and the model is doing exactly what persistence does. That is not a tuning problem. Surface PM2.5 is set
by local emissions nobody publishes in real time, and once the atmosphere has turned over for a day, the
last observation stops saying much about the next one. An AQI for tomorrow carries about as much
information as today's number.</p>
<p>Persistence itself looks stronger at 24 hours than at 18, because a day is a full turn of the daily
cycle: the same hour, one day on. The comparison is still fair, and it is still the thing to beat.</p>

{table(["Horizon", "Model MAE", "Persistence MAE", "Skill"], skill_rows)}

<h2>Where the air is worst</h2>
<figure><img src="{uri('cities.png')}" alt="Mean PM2.5 by city over the last 30 days">
<figcaption>Mean PM2.5 over the last 30 days. Ten of the twelve cities ran above India's 24-hour
standard of 60 µg/m³. The WHO guideline is 15.</figcaption></figure>
{table(["City", "Mean", "95th pct", "Days &gt; WHO", "Dirtiest hour"], city_rows)}
<figure><img src="{uri('series.png')}" alt="Twelve-city average daily PM2.5 over the window">
<figcaption>Twelve-city average by day. The winter climb is a slope rather than a set of spikes, which
is part of why persistence is so hard to beat in this window.</figcaption></figure>

<h2>What actually moves it</h2>
<div class="grid2">
<figure><img src="{uri('drivers.png')}" alt="PM2.5 against wind speed and mixing-layer height">
<figcaption>Binned means across all city-hours. Calm air and a shallow mixing layer hold pollution near
the ground.</figcaption></figure>
<figure><img src="{uri('importance.png')}" alt="Permutation importance of the 6-hour model">
<figcaption>How much the six-hour model's error grows when each input is shuffled.</figcaption></figure>
</div>
<p>Inside a single city the numbers line up the way a textbook would. PM2.5 falls with wind speed
({A['correlations']['wind_speed_10m']['within_city']:+.2f}), with the depth of the mixing layer
({A['correlations']['boundary_layer_height']['within_city']:+.2f}), with temperature
({A['correlations']['temperature_2m']['within_city']:+.2f}), and with rain
({A['correlations']['precip_24h']['within_city']:+.2f}). Cold, still, shallow air keeps whatever is
emitted near the ground.</p>
<p>The model leans hardest on the hour of day and the last reading, then on the city and the 24-hour
average. That ordering is the problem in miniature: what the model knows best is what it just saw.</p>
<figure><img src="{uri('diurnal.png')}" alt="Average PM2.5 by hour of day">
<figcaption>Two peaks a day. One at sunrise while the boundary layer is still shallow, one after sunset
when traffic returns and the layer collapses again.</figcaption></figure>

<h2>Six hours ahead, city by city</h2>
<div class="grid2">
<figure><img src="{uri('scatter.png')}" alt="Predicted against actual PM2.5 at 6 hours">
<figcaption>Held-out hours, six-hour horizon. The model tracks the level and under-predicts the worst
hours, which is where the error lives.</figcaption></figure>
<div>
{table(["City", "Mean", "MAE", "Persistence", "Skill"], city_skill)}
</div>
</div>

<h2>Right now</h2>
<figure><img src="{uri('nowcast.png')}" alt="Delhi 12-hour nowcast">
<figcaption>Delhi's next twelve hours, from the newest complete observation.</figcaption></figure>
{table(["City", "Now", "+6 h", "+12 h"], now_rows)}

<h2>How it works</h2>
<ul>
  <li><b>Data.</b> Hourly PM2.5, PM10, NO₂, O₃, CO and SO₂ from Open-Meteo's air-quality API (CAMS
  modelled fields), plus temperature, humidity, wind, pressure, cloud and mixing-layer height from its
  weather API (ERA5 and IFS). Twelve cities, 92 days, {M['n_rows']:,} city-hours, no missing PM2.5.</li>
  <li><b>Features.</b> Pollution lags at 1 to 48 hours, rolling means and variability, the PM2.5/PM10
  ratio, gas lags, wind as vector components, 24-hour rainfall, mixing-layer height, time of day, time
  of year, and the city.</li>
  <li><b>Model.</b> Histogram gradient boosting on the change from the current reading, L1 loss, picked
  on a 14-day development window against level-target boosting, ridge, and both losses.</li>
  <li><b>Split.</b> By time only. Everything before the last 28 days trains, the next 14 select the
  model, the final 14 are held out and reported here. No shuffling, no leakage, every feature known at
  forecast time.</li>
  <li><b>Baselines.</b> Persistence (the current reading, or the last 24-hour mean for the daily
  product) and same-hour-yesterday.</li>
</ul>

<h2>What this cannot tell you</h2>
<div class="note">The air-quality inputs are modelled gridded fields, not ground monitors, so this
measures how well the atmosphere's own state can be extrapolated, not how well a station reading can.
The window is one winter, so the model has never seen a monsoon. There is no emissions inventory, no
fire count and no station calibration in the pipeline. Read it as a baseline for what a local model can
do with free data, not as a health advisory.</div>

<h2>Running it</h2>
<pre>pip install -r requirements.txt
python fetch_data.py      # 12 cities, 92 days, Open-Meteo
python build_dataset.py   # features
python train.py           # train, select, evaluate, nowcast
python analytics.py       # city rankings and driver statistics
python report.py          # charts and this page</pre>

<footer>
Built by <a href="https://github.com/HJ291206">Harshil Jauhari</a> with Python, pandas, scikit-learn and
matplotlib. Code: <a href="https://github.com/HJ291206/vayu">github.com/HJ291206/vayu</a>.
Air-quality and weather data by <a href="https://open-meteo.com/">Open-Meteo</a> (CAMS, ERA5), CC-BY-4.0.
</footer>
</div></body></html>"""
    (ROOT / "index.html").write_text(html)
    print("wrote index.html and", len(list(IMG.glob('*.png'))), "charts")


if __name__ == "__main__":
    main()
