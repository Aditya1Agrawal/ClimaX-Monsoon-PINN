"""Location picker and per-location views for the demo.

A city or a latitude/longitude is mapped to the 5.625-degree grid box that contains it. Forecasts are
box averages (about 625 km x 625 km), so the box, not the point, is always shown.
"""

import numpy as np
import pandas as pd
import streamlit as st

from climax_hazards import hazard_model as hm
from climax_hazards import realtime as R
from climax_hazards.viz import C_CLIMAX, C_LOGISTIC, C_REF, GRID, MUTED, NICE, plt


def sidebar_picker(b):
    """Sidebar controls; returns a location dict (name, point, box) or None for the whole region."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("Location")
    how = st.sidebar.radio("Select by", ["City", "Latitude / longitude", "Whole region"], index=0, key="loc_mode",
                           horizontal=True)
    if how == "Whole region":
        return None
    if how == "City":
        name = st.sidebar.selectbox("City", sorted(R.CITIES), index=sorted(R.CITIES).index("Hyderabad"), key="loc_city")
        la, lo = R.CITIES[name]
    else:
        c1, c2 = st.sidebar.columns(2)
        la = c1.number_input("Latitude °N", min_value=5.0, max_value=40.0, value=17.39, step=0.25, key="loc_lat")
        lo = c2.number_input("Longitude °E", min_value=64.0, max_value=99.0, value=78.49, step=0.25, key="loc_lon")
        name = f"{la:.2f}°N, {lo:.2f}°E"
    box = R.locate(la, lo, b.lat, b.lon)
    if box is None:
        st.sidebar.error("Outside the model region (5.6–39.4°N, 64.7–98.4°E).")
        return None
    defined = b.defined_cells()[:, box["i"], box["j"]]
    st.sidebar.caption(
        f"**{name}** falls in the grid box *{R.describe_box(box['i'], box['j'], b.lat, b.lon)['region']}* centred at {box['lat_c']:.2f}°N, {box['lon_c']:.2f}°E "
        f"({box['lat_range'][0]:.1f}–{box['lat_range'][1]:.1f}°N, {box['lon_range'][0]:.1f}–{box['lon_range'][1]:.1f}°E, "
        f"about 625 km wide). Forecasts are averages over this box.")
    missing = [NICE[h] for h, ok in zip(b.hazards, defined) if not ok]
    if missing:
        st.sidebar.caption("Not defined in this box: " + ", ".join(missing) +
                           " (heatwave: land boxes only; rainfall: boxes with enough IMD rain-gauge coverage).")
    return {"name": name, "lat": la, "lon": lo, **box, "defined": dict(zip(b.hazards, map(bool, defined)))}


def hazard_report(b, loc, prob, observed=None, alerts=None, applicable=None) -> pd.DataFrame:
    """One row per hazard for the location's grid box."""
    i, j = loc["i"], loc["j"]
    rows = []
    blank = {"Alert threshold": "", "Alert": ""} | ({"Observed": ""} if observed is not None else {})
    for k, h in enumerate(b.hazards):
        if not loc["defined"][h]:
            rows.append({"Hazard": NICE[h], "Probability": "not defined here", **blank})
            continue
        if applicable is not None and not applicable[h]:
            rows.append({"Hazard": NICE[h], "Probability": "out of season (March–June only)", **blank})
            continue
        p = float(prob[k, i, j])
        row = {"Hazard": NICE[h], "Probability": f"{p:.0%}", "Alert threshold": f"{b.thresholds[h]:.0%}",
               "Alert": "YES" if (alerts[k, i, j] if alerts is not None else p >= b.thresholds[h]) else "no"}
        if observed is not None:
            o = observed[k, i, j]
            row["Observed"] = "event" if o == 1 else ("no event" if o == 0 else "n/a")
        rows.append(row)
    return pd.DataFrame(rows)


def history(b, loc):
    """How the model did for this grid box over the test years 2015-2018 (saved, calibrated probabilities)."""
    i, j = loc["i"], loc["j"]
    st.subheader(f"Track record for {loc['name']} (box {loc['lat_c']:.2f}°N, {loc['lon_c']:.2f}°E), 2015–2018")
    defined = [h for h in b.hazards if loc["defined"][h]]
    if not defined:
        st.info("No hazard is defined in this grid box.")
        return
    c1, c2 = st.columns([1, 1])
    h = c1.selectbox("Hazard", defined, format_func=lambda x: NICE[x], key="hist_hazard")
    year = c2.selectbox("Year", [2015, 2016, 2017, 2018], key="hist_year")
    k = b.hazards.index(h)
    days = b.target_days
    p_c, p_l = b.saved["test"][:, k, i, j], b.logistic["test"][:, k, i, j]
    y = b.y["test"][:, k, i, j]
    thr = b.thresholds[h]

    # whole test period summary for this box
    v = np.isfinite(y)
    ev, al = (y == 1) & v, (p_c >= thr) & v
    n_ev = int(ev.sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Event days 2015–18", n_ev, help="Days with the hazard in this box (target days)")
    m2.metric("Caught (3 days ahead)", f"{int((al & ev).sum())} of {n_ev}" if n_ev else "–")
    m3.metric("False alarms", int((al & ~ev & v).sum()))
    if n_ev >= 10:
        ap_c, ap_l = hm.average_precision(p_c, y), hm.average_precision(p_l, y)
        m4.metric("PR-AUC ClimaX vs logistic", f"{ap_c:.2f} vs {ap_l:.2f}", help=f"No-skill level = event rate {n_ev / v.sum():.3f}")
    else:
        m4.metric("PR-AUC", "too few events", help="Needs at least 10 events in this box")

    # one year, day by day
    sel = (days >= np.datetime64(f"{year}-01-01")) & (days <= np.datetime64(f"{year}-12-31")) & v
    if not sel.any():
        st.info(f"No valid days for {NICE[h]} in {year} in this box (heatwaves are only defined March–June).")
        return
    x = days[sel]
    fig, ax = plt.subplots(figsize=(12, 3.2), constrained_layout=True)
    for d in x[y[sel] == 1]:
        ax.axvspan(d - np.timedelta64(12, "h"), d + np.timedelta64(12, "h"), color="#e6e5e1", lw=0)
    ax.plot(x, p_c[sel], color=C_CLIMAX, lw=1.6, label="ClimaX")
    ax.plot(x, p_l[sel], color=C_LOGISTIC, lw=1.2, alpha=0.8, label="logistic")
    ax.plot(x, b.clim["test"][:, k, i, j][sel], color=C_REF, lw=1, ls=(0, (3, 3)), label="climatology")
    ax.axhline(thr, color=C_CLIMAX, lw=0.8, ls=":")
    ax.set_ylim(0, 1); ax.set_ylabel("probability (issued 3 days before)")
    ax.set_title(f"{NICE[h]}, {year}", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.text(0.99, 0.97, "grey = observed event day   dotted = alert threshold", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=MUTED)
    st.pyplot(fig)
    plt.close(fig)
    ys = y[sel] == 1
    st.caption(f"{year}: {int(ys.sum())} event days in this box; ClimaX alerted on {int((p_c[sel] >= thr).sum())} days, "
               f"{int(((p_c[sel] >= thr) & ys).sum())} of them on event days.")
