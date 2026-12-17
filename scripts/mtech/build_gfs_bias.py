"""Build the GFS -> ERA5 correction for the real-time mode (per calendar month, variable and grid box).

The model was trained on ERA5; live inputs come from NOAA GFS (Open-Meteo). Two corrections, both
estimated on 2024 only, so recent real-time forecasts remain an independent test:

1. **Input bias, surface variables (t2m, u10, v10)**: paired bias = mean over the same 2024 dates of
   GFS - ERA5 at 00 UTC (Open-Meteo archived GFS vs the Open-Meteo ERA5 archive, model-grid values).
   Day-to-day weather cancels; only the systematic difference remains. It is subtracted from the GFS
   input before the model runs and added back to the forecast.
2. **Model output statistics (MOS), temperature variables only**: the mean error of the corrected
   72 h forecast against the GFS analysis 3 days later, over every day of 2024, by target month.
   It is subtracted from new forecasts.

Tested and not adopted (last 31 days, see docs): a climatological bias for pressure levels (GFS 2024
monthly mean minus ERA5 2011-2018) improved 850/925 hPa temperature slightly but worsened 500 hPa
geopotential (302 -> 336 m2/s2), because it also removes a decade of real change; MOS for
geopotential and wind carried 2024's weather patterns and also worsened them.

    python scripts/mtech/build_gfs_bias.py --data_dir regional_climax_dataset_6x6_corrected

Downloads are cached in outputs/realtime/bias_cache/ (git-ignored). Output: demo/gfs_era5_bias.npz.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
from datetime import date, timedelta

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from climax_hazards import realtime as R  # noqa: E402


def month_days(y: int, m: int):
    d = date(y, m, 1)
    out = []
    while d.month == m:
        out.append(d)
        d += timedelta(days=1)
    return out


def cached_fetch(cache_dir, name, lat, lon, start, end, api, hourly, extra, pause=30, tries=8):
    """Download once and cache. Open-Meteo's free tier counts ~100-200 calls per request here
    (36 locations, >10 variables, a month of hours), so uncached requests are spaced out and a
    429 (rate limit) is retried after a wait."""
    path = os.path.join(cache_dir, name + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    for attempt in range(tries):
        try:
            data = R.fetch(lat, lon, start, end, timeout=300, api=api, hourly=hourly, extra=extra)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            print(f"  rate limited on {name}; waiting 90 s", flush=True)
            time.sleep(90)
    with open(path, "w") as f:
        json.dump(data, f)
    time.sleep(pause)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--repo", default=".")
    p.add_argument("--config", default="configs/regional_india.yaml")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--alpha_year", type=int, default=2025, help="independent year for choosing the decaying-average weight")
    p.add_argument("--cache", default="outputs/realtime/bias_cache")
    p.add_argument("--out", default="demo/gfs_era5_bias.npz")
    p.add_argument("--no_mos", action="store_true", help="input bias only (no model needed)")
    a = p.parse_args()
    os.makedirs(a.cache, exist_ok=True)

    variables = list(yaml.safe_load(open(a.config))["data"]["variables"])
    lat, lon = np.load(os.path.join(a.data_dir, "lat.npy")), np.load(os.path.join(a.data_dir, "lon.npy"))
    shape = (len(lat), len(lon))
    surf = [variables.index(v) for v in R.SURFACE_VARS]

    days, G_all, diff_by_month = [], [], {m: [] for m in range(1, 13)}
    for m in range(1, 13):
        md = month_days(a.year, m)
        g = cached_fetch(a.cache, f"gfs_{a.year}-{m:02d}", lat, lon, md[0], md[-1], R.HIST_GFS_API,
                         R.openmeteo_hourly_names(), {"models": "gfs_seamless"})
        e = cached_fetch(a.cache, f"era5_{a.year}-{m:02d}", lat, lon, md[0], md[-1], R.ERA5_API,
                         R.SURFACE_NAMES, {"models": "era5"})
        G = R.daily_00utc(g, md, variables, shape)
        E = R.daily_00utc(e, md, variables, shape, allow_missing=True)
        ok = np.isfinite(G).all(axis=(1, 2, 3)) & np.isfinite(E[:, surf]).all(axis=(1, 2, 3))
        diff_by_month[m].append((G - E)[ok][:, surf])
        days += md
        G_all.append(G)
        print(f"{a.year}-{m:02d}: {ok.sum()} paired days", flush=True)
    G_all = np.concatenate(G_all).astype(np.float32)

    bias = np.zeros((12, len(variables)) + shape, np.float32)
    for m in range(1, 13):
        bias[m - 1][surf] = np.concatenate(diff_by_month[m]).mean(0)
    methods = {v: ("paired" if v in R.SURFACE_VARS else "none") for v in variables}
    info = {"year": a.year, "time": "00 UTC", "input_bias": "surface variables, paired GFS - ERA5 on the same dates",
            "source": "Open-Meteo historical-forecast API (gfs_seamless) and archive API (era5), elevation=nan"}

    reg, alpha = None, None
    if not a.no_mos:
        from climax_hazards.demo_backend import DemoBackend, DemoConfig

        b = DemoBackend(DemoConfig(repo=a.repo, data_dir=a.data_dir))
        b.load_models()
        bc = R.BiasCorrection(bias, variables, methods)
        Lh = b.cfg.lead_days
        n = len(days) - Lh
        Xc = np.stack([bc.to_era5(G_all[k], days[k].month, variables) for k in range(n)])
        _, W = b.predict_live(Xc)
        W = np.stack([bc.to_gfs(W[k], days[k + Lh].month, variables) for k in range(n)])
        tm = np.array([d.month for d in days[Lh:]])
        P, T = G_all[:n], G_all[Lh:]
        # (2) regression MOS per variable and grid box: T = mT + b (W - mW) + c (P - mP)
        reg = R.fit_regression_mos(W, P, T, tm)
        # (3) decaying-average weight chosen on a DIFFERENT year (out of sample, as in real use), never on the
        #     test period; 0 = no decaying average is one of the options
        vdays, VX = [], []
        for m in range(1, 13):
            md = month_days(a.alpha_year, m)
            g = cached_fetch(a.cache, f"gfs_{a.alpha_year}-{m:02d}", lat, lon, md[0], md[-1], R.HIST_GFS_API,
                             R.openmeteo_hourly_names(), {"models": "gfs_seamless"})
            VX.append(R.daily_00utc(g, md, variables, shape))
            vdays += md
            print(f"{a.alpha_year}-{m:02d}: fetched for the alpha selection", flush=True)
        VX = np.concatenate(VX).astype(np.float32)
        bc = R.BiasCorrection(bias, variables, methods, reg=reg)
        tmv = [d.month for d in vdays[Lh:]] + [vdays[-1].month] * Lh
        Vser = b.corrected_series(VX, [d.month for d in vdays], tmv, bc)       # regression MOS, no decaying average
        nv = len(vdays) - Lh
        key = [variables.index(v) for v in ("2m_temperature", "temperature_850", "temperature_925", "temperature_500",
                                            "geopotential_500", "10m_u_component_of_wind", "10m_v_component_of_wind")]
        w = np.cos(np.deg2rad(lat))[:, None] * np.ones(shape)
        rm = lambda e: np.sqrt((w * e ** 2).sum((-2, -1)).mean(0) / w.sum())        # per variable
        Tv, Pv = VX[Lh:], VX[:nv]
        pers = rm(Pv - Tv)
        scores = {0.0: float(np.mean(rm(Vser[:nv] - Tv)[key] / pers[key]))}
        for cand in (0.02, 0.05, 0.1, 0.2):
            Wd = R.decaying_average(Vser, VX, Lh, cand)[:nv]
            scores[cand] = float(np.mean(rm(Wd - Tv)[key] / pers[key]))
        alpha = min(scores, key=scores.get)
        print(f"{a.alpha_year} mean RMSE / persistence (key variables):", {k: round(v, 4) for k, v in sorted(scores.items())},
              "-> alpha", alpha)
        info["regression_mos"] = f"all variables, per grid box, fitted on {n} forecasts of {a.year} (monthly means + 2 weights)"
        info["decaying_average_alpha"] = alpha
        info[f"alpha_selection_{a.alpha_year}"] = {str(k): v for k, v in scores.items()}
        methods = {v: (methods[v] + "+" if methods[v] != "none" else "") + "regression MOS"
                   + ("+decaying average" if alpha else "") for v in variables}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    R.BiasCorrection(bias, variables, methods, info, reg=reg, alpha=alpha).save(a.out)
    print("\ninput bias (mean |.| over boxes and months) and mean regression weights:")
    for k, v in enumerate(variables):
        msg = f"  {v:26s} input bias {np.abs(bias[:, k]).mean():7.2f}"
        if reg is not None:
            msg += f"   weight ClimaX {reg['reg_coef'][k, ..., 0].mean():5.2f}   weight persistence {reg['reg_coef'][k, ..., 1].mean():5.2f}"
        print(msg)
    print("saved", a.out)


if __name__ == "__main__":
    main()
