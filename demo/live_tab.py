"""'Today (live data)' tab: forecast from the latest NOAA GFS analysis (via Open-Meteo), 3 days ahead.

Experimental and outside the validated 2015-2018 evaluation (the model was trained on ERA5). A bias
correction (demo/gfs_era5_bias.npz, built by scripts/mtech/build_gfs_bias.py) removes the systematic
GFS - ERA5 difference from the input; the tab shows the recent real-time verification with and without it.
"""

import csv
import datetime as dt
import os

import numpy as np
import pandas as pd
import streamlit as st

import location as L
from climax_hazards import realtime as R
from climax_hazards.demo_backend import WEATHER_VARS
from climax_hazards.viz import DIV, NICE, SEQ, WARM, draw_map, plt

LOG = os.path.join("outputs", "realtime", "forecast_log_v2.csv")  # v2 adds the bias_corrected column
BIAS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gfs_era5_bias.npz")


@st.cache_data(ttl=3600, show_spinner="Downloading GFS data from Open-Meteo ...")
def _fetch(lat: tuple, lon: tuple, start: dt.date, end: dt.date):
    return R.fetch(np.array(lat), np.array(lon), start, end)


@st.cache_resource
def _bias():
    return R.BiasCorrection.load(BIAS_FILE) if os.path.exists(BIAS_FILE) else None


def _fields(b, data, day):
    return R.fields_at(data, f"{day}T00:00", b.variables, (len(b.lat), len(b.lon)))


HISTORY_DAYS = 60   # analyses before the issue day used by the decaying-average correction (warm-up)
SCORED = 28         # forecasts scored in the verification table


@st.cache_data(ttl=6 * 3600, show_spinner="Verifying the last 4 weeks of real-time forecasts ...")
def _recent_skill(_b, today: dt.date):
    n_days = HISTORY_DAYS + 1
    start = today - dt.timedelta(days=n_days - 1)
    days = [start + dt.timedelta(days=i) for i in range(n_days)]
    data = _fetch(tuple(_b.lat), tuple(_b.lon), start, today)
    X = np.stack([_fields(_b, data, d) for d in days])
    sk = _b.realtime_skill(X, list(WEATHER_VARS), bias=_bias(), months=[d.month for d in days], score_last=SCORED)
    return sk, today - dt.timedelta(days=SCORED + _b.cfg.lead_days - 1)


def _corrected_forecast(b, bias, issue: dt.date, data):
    """Corrected forecast issued on ``issue`` (V, H, W, GFS space), using the analyses of the HISTORY_DAYS before it."""
    days = [issue - dt.timedelta(days=HISTORY_DAYS - i) for i in range(HISTORY_DAYS + 1)]
    X = np.stack([_fields(b, data, d) for d in days])
    lead = b.cfg.lead_days
    ser = b.corrected_series(X, [d.month for d in days], [(d + dt.timedelta(days=lead)).month for d in days], bias)
    return ser[-1]


def _log(repo, row):
    p = os.path.join(repo, LOG)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    new = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def render(b, repo, have_models, loc=None):
    st.subheader("Forecast from today's atmosphere (real-time, experimental)")
    st.warning("**Experimental.** Input: NOAA GFS 00 UTC analysis via Open-Meteo, at the 36 grid-cell centres. "
               "The model was trained on ERA5, so this is a domain shift: the validated scores are the 2015-2018 test results. "
               "Only the trained 3-day lead is offered. Needs internet.")
    if not have_models:
        st.info("Live mode needs the model checkpoints.")
        return
    bias = _bias()
    now = dt.datetime.now(dt.timezone.utc)
    today = now.date()
    c_a, c_b = st.columns([1, 1])
    issue = c_a.date_input("Issue day (00 UTC)", value=today, min_value=today - dt.timedelta(days=30), max_value=today,
                           help="Today = a real forecast of the future. An earlier day lets you check the forecast against what happened.")
    use_bias = c_b.toggle("GFS → ERA5 correction", value=bias is not None, disabled=bias is None,
                          help="Removes the systematic GFS - ERA5 difference from the surface inputs, then post-processes the forecast "
                               "with regression MOS (fitted on 2024) and an online decaying-average bias (from the last 60 days).")
    target = issue + dt.timedelta(days=b.cfg.lead_days)
    try:
        data = _fetch(tuple(b.lat), tuple(b.lon), issue - dt.timedelta(days=HISTORY_DAYS), target)
        x = _fields(b, data, issue)
        ref = _fields(b, data, target)
    except Exception as e:  # network, service or parsing problem: explain, never crash the demo
        st.error(f"Could not get real-time data ({type(e).__name__}: {e}). The 2015-2018 tabs still work offline.")
        return
    out = b.forecast_from_fields(x, np.datetime64(target), bias=bias if use_bias else None, issue_month=issue.month)
    if use_bias and bias is not None and bias.reg is not None:
        out["weather_pred"] = b._fields(_corrected_forecast(b, bias, issue, data))
    verified = target <= today
    outl = [(loc["i"], loc["j"])] if loc else None
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast issued (00 UTC)", str(issue))
    c2.metric("Valid for", str(target))
    c3.metric("Inference (CPU)", f"{out['seconds']:.2f} s")
    c4.metric("Reference for the target day", "GFS analysis" if verified else "GFS forecast")

    x_model = bias.to_era5(x, issue.month, b.variables) if (bias is not None and use_bias) else x
    z = R.standardised_anomaly(x_model, b.mu, b.sd, b.variables)
    outside = [v for v in b.variables if z[v] > b.era5_zmax[v]]
    label = ("Input check: all 17 variables within the range of the ERA5 data" if not outside
             else f"Input check: {len(outside)} variable(s) outside the ERA5 range")
    with st.expander(label):
        st.dataframe(pd.DataFrame({"today max |z|": z, "ERA5 2015-2018 max |z|": b.era5_zmax}).round(1).T, use_container_width=True)
        st.caption("|z| = |value − training mean| / training std, largest over the 36 cells (after the bias correction when it is on).")

    # ---- location report ----
    if loc:
        st.markdown(f"#### {loc['name']} on {target}")
        st.dataframe(L.hazard_report(b, loc, out["prob"], alerts=out["alerts"], applicable=out["applicable"]),
                     hide_index=True, use_container_width=True)
        i_, j_ = loc["i"], loc["j"]
        rows = []
        for v in ("2m_temperature", "temperature_850", "10m_u_component_of_wind", "10m_v_component_of_wind"):
            k = b.variables.index(v)
            n, unit = WEATHER_VARS[v]
            off, unit = (273.15, "°C") if unit == "K" else (0.0, unit)
            rows.append({"Variable": f"{n} ({unit})", f"Now ({issue})": round(float(x[k, i_, j_]) - off, 1),
                         "ClimaX forecast": round(float(out["weather_pred"][v][i_, j_]) - off, 1),
                         ("GFS analysis" if verified else "GFS forecast"): round(float(ref[k, i_, j_]) - off, 1)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Box average over {loc['lat_range'][0]:.1f}–{loc['lat_range'][1]:.1f}°N, "
                   f"{loc['lon_range'][0]:.1f}–{loc['lon_range'][1]:.1f}°E (about 625 km wide) at 00 UTC (05:30 IST), "
                   "not a point forecast. Wind: positive u = from the west, positive v = from the south.")

    # ---- hazards ----
    st.markdown(f"#### Hazard probabilities for {target}")
    fig, axes = plt.subplots(1, len(b.hazards), figsize=(11, 3.4), constrained_layout=True)
    im = None
    for ax, (k, h) in zip(axes, enumerate(b.hazards)):
        if not out["applicable"][h]:
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"{NICE[h]}\nnot defined in {target:%B}\n(heatwave season: March-June)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            continue
        im = draw_map(ax, out["prob"][k], b.lat, b.lon, SEQ, 0, 1, alerts=out["alerts"][k], outline=outl)
        ax.set_title(f"{NICE[h]} (alert ≥ {b.thresholds[h]:.2f})")
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.85, label="probability")
    st.pyplot(fig)
    plt.close(fig)
    n_alerts = {h: int(out["alerts"][k].sum()) for k, h in enumerate(b.hazards)}
    if sum(n_alerts.values()):
        rows = [{"hazard": NICE[h], **R.describe_box(i, j, b.lat, b.lon), "probability": round(float(out["prob"][k, i, j]), 3)}
                for k, h in enumerate(b.hazards) for i, j in zip(*np.nonzero(out["alerts"][k]))]
        st.error(f"{len(rows)} alert(s) for {target}.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.success(f"No alerts for {target}: every probability is below its alert threshold.")

    # ---- weather ----
    st.markdown(f"#### 72 h weather forecast for {target} 00 UTC")
    var = st.selectbox("Variable", list(WEATHER_VARS), key="live_var", index=list(WEATHER_VARS).index("2m_temperature"),
                       format_func=lambda v: f"{WEATHER_VARS[v][0]} ({WEATHER_VARS[v][1]})")
    name, unit = WEATHER_VARS[var]
    i = b.variables.index(var)
    x0, pr, rf = x[i], out["weather_pred"][var], ref[i]
    lo, hi = float(np.min([x0, pr, rf])), float(np.max([x0, pr, rf]))
    fmt = "{:.0f}" if abs(hi) >= 1000 else "{:.1f}"
    cmap = WARM if "temperature" in var else SEQ
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), constrained_layout=True)
    ref_name = "GFS analysis (what happened)" if verified else "GFS's own 3-day forecast"
    for ax, f, t in zip(axes[:3], (x0, pr, rf), (f"input {issue}", "ClimaX forecast" + (" (corrected)" if out["corrected"] else ""), ref_name)):
        im = draw_map(ax, f, b.lat, b.lon, cmap, lo, hi, fmt=fmt, outline=outl)
        ax.set_title(t)
    fig.colorbar(im, ax=axes[:3], shrink=0.85, label=unit)
    d = pr - rf
    m = float(np.max(np.abs(d))) or 1.0
    im = draw_map(axes[3], d, b.lat, b.lon, DIV, -m, m, fmt="{:+.1f}" if m < 1000 else "{:+.0f}", outline=outl)
    axes[3].set_title("ClimaX − " + ("analysis" if verified else "GFS forecast"))
    fig.colorbar(im, ax=axes[3], shrink=0.85, label=unit)
    st.pyplot(fig)
    plt.close(fig)
    if verified:
        w = np.cos(np.deg2rad(b.lat))[:, None] * np.ones_like(rf)
        rmse = lambda a: float(np.sqrt((w * (a - rf) ** 2).sum() / w.sum()))
        m1, m2 = st.columns(2)
        m1.metric("ClimaX RMSE vs what happened", f"{rmse(pr):.2f} {unit}")
        m2.metric("Persistence RMSE", f"{rmse(x0):.2f} {unit}")
    else:
        st.caption(f"{target} is in the future: the right-hand maps compare ClimaX with NOAA's operational GFS forecast "
                   "(not with the truth). Pick an issue day at least 3 days ago to verify.")

    # ---- recent real-time verification ----
    with st.expander("How good is the real-time mode? Verification over the last 4 weeks", expanded=False):
        try:
            sk, start = _recent_skill(b, today)
            sk = sk.assign(variable=[WEATHER_VARS[v][0] for v in sk.variable])
            col = "improvement corrected_%" if "improvement corrected_%" in sk else "improvement_%"
            better = ", ".join(sk.loc[sk[col] > 0, "variable"]) or "none"
            worse = ", ".join(sk.loc[sk[col] <= 0, "variable"]) or "none"
            st.dataframe(sk.round(2), hide_index=True, use_container_width=True)
            st.caption(f"3-day forecasts issued {start} to {today - dt.timedelta(days=b.cfg.lead_days)}, verified against the GFS analysis "
                       f"(RMSE, lower is better; improvement = relative to persistence). "
                       f"{'With' if col != 'improvement_%' else 'Without'} the bias correction, better than persistence: {better}; "
                       f"not better: {worse}. The bias and regression were fitted on 2024 and the online weight chosen on 2025; "
                       f"the online part only uses analyses available on each issue day, so these weeks are an independent test.")
        except Exception as e:
            st.info(f"Verification unavailable ({type(e).__name__}).")

    logged = st.session_state.setdefault("live_logged", set())
    key = f"{issue}|{use_bias}"
    if key in logged:   # Streamlit reruns the script on every click: log each issue day once per session
        return
    logged.add(key)
    _log(repo, {"logged_utc": now.strftime("%Y-%m-%d %H:%M"), "issue_day": str(issue), "target_day": str(target),
                "bias_corrected": bool(out["corrected"]),
                **{f"max_prob_{h}": (round(float(np.nanmax(out["prob"][k])), 4) if out["applicable"][h] else "") for k, h in enumerate(b.hazards)},
                **{f"alerts_{h}": n_alerts[h] for h in b.hazards}})
