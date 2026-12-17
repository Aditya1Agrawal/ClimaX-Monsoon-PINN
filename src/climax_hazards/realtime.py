"""Real-time inputs for the demo: today's atmosphere from NOAA GFS via the Open-Meteo API.

The model was trained on WeatherBench ERA5 at 5.625 degrees. WeatherBench produced that grid by
bilinear interpolation of 0.25-degree ERA5, so the value of a coarse cell equals the field at its
centre; here the same 17 variables are read from GFS at the 36 cell centres (Open-Meteo returns the
nearest 0.25-degree GFS point). Units are converted to the training units:

    temperature  degC -> K
    geopotential geopotential height (gpm) * g0 -> m^2/s^2
    10 m wind    speed + meteorological direction (blowing from) -> u, v components

Caveats (shown in the app): GFS is not ERA5 (small distribution shift), only the trained 72 h lead
is supported, and real-time forecasts are not part of the validated 2015-2018 results.
Only grid coordinates and dates are sent to the service; no user data.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from datetime import date, timedelta
from typing import Dict, List, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

API = "https://api.open-meteo.com/v1/gfs"                               # current GFS
HIST_GFS_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"  # archived GFS (models=gfs_seamless)
ERA5_API = "https://archive-api.open-meteo.com/v1/archive"                 # ERA5 reanalysis (surface variables only)
G0 = 9.80665
LEVELS = (50, 250, 500, 600, 700, 850, 925)
SURFACE_NAMES = ["temperature_2m", "wind_speed_10m", "wind_direction_10m"]
SURFACE_VARS = ("2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind")


def openmeteo_hourly_names() -> List[str]:
    names = list(SURFACE_NAMES)
    for p in LEVELS:
        names += [f"temperature_{p}hPa", f"geopotential_height_{p}hPa"]
    return names


def build_url(lat: np.ndarray, lon: np.ndarray, start: date, end: date, api: str = API,
              hourly: Sequence[str] = None, extra: Dict[str, str] = None) -> str:
    """One request for all cell centres (lat-major order), hourly, UTC, wind in m/s."""
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    q = {"latitude": ",".join(f"{v:.4f}" for v in la.ravel()), "longitude": ",".join(f"{v:.4f}" for v in lo.ravel()),
         "hourly": ",".join(hourly or openmeteo_hourly_names()), "start_date": start.isoformat(), "end_date": end.isoformat(),
         "timezone": "UTC", "wind_speed_unit": "ms",
         # elevation=nan: no statistical downscaling to a high-resolution terrain model; return the model
         # grid value, as ERA5/WeatherBench (model-grid values, interpolated) does. One value per point.
         "elevation": ",".join(["nan"] * la.size)}
    q.update(extra or {})
    return api + "?" + urllib.parse.urlencode(q)


def _ssl_context():
    """Verify certificates with the operating system's trust store (as browsers and curl do) when
    ``truststore`` is installed; otherwise Python's default. Verification is never disabled."""
    import ssl

    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def fetch(lat: np.ndarray, lon: np.ndarray, start: date, end: date, timeout: float = 120.0, api: str = API,
          hourly: Sequence[str] = None, extra: Dict[str, str] = None) -> list:
    """Raw Open-Meteo response: a list with one object per cell centre."""
    url = build_url(lat, lon, start, end, api, hourly, extra)
    req = urllib.request.Request(url, headers={"User-Agent": "climax-hazard-demo"})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as r:
        data = json.loads(r.read().decode())
    if isinstance(data, dict):
        if data.get("error"):
            raise RuntimeError(f"Open-Meteo error: {data.get('reason')}")
        data = [data]
    if len(data) != lat.size * lon.size:
        raise RuntimeError(f"expected {lat.size * lon.size} points, got {len(data)}")
    return data


def wind_uv(speed, direction_deg) -> Tuple[np.ndarray, np.ndarray]:
    """Meteorological direction (where the wind blows FROM, degrees clockwise from north) -> (u east, v north)."""
    r = np.deg2rad(np.asarray(direction_deg, dtype=np.float64))
    s = np.asarray(speed, dtype=np.float64)
    return -s * np.sin(r), -s * np.cos(r)


def fields_at(data: list, when: str, variables: Sequence[str], shape: Tuple[int, int], allow_missing: bool = False) -> np.ndarray:
    """Physical (V, H, W) array in training units for the hour ``when`` ('YYYY-MM-DDTHH:MM').

    With ``allow_missing``, variables the response does not contain (e.g. pressure levels in the
    ERA5 archive, which serves surface variables only) are NaN instead of an error."""
    H, W = shape
    out = np.full((len(variables), H * W), np.nan, dtype=np.float64)
    for n, pt in enumerate(data):
        h = pt["hourly"]
        if when not in h["time"]:
            raise KeyError(f"{when} not in the Open-Meteo response")
        i = h["time"].index(when)
        val = {k: (np.nan if h[k][i] is None else float(h[k][i])) for k in h if k != "time"}
        have_wind = "wind_speed_10m" in val and "wind_direction_10m" in val
        u, v = wind_uv(val["wind_speed_10m"], val["wind_direction_10m"]) if have_wind else (np.nan, np.nan)
        for c, var in enumerate(variables):
            if var == "2m_temperature":
                key, f = "temperature_2m", lambda x: x + 273.15
            elif var in ("10m_u_component_of_wind", "10m_v_component_of_wind"):
                if not have_wind and not allow_missing:
                    raise KeyError("wind_speed_10m / wind_direction_10m missing")
                out[c, n] = u if var.startswith("10m_u") else v
                continue
            elif var.startswith("temperature_"):
                key, f = f"temperature_{var.split('_')[-1]}hPa", lambda x: x + 273.15
            elif var.startswith("geopotential_"):
                key, f = f"geopotential_height_{var.split('_')[-1]}hPa", lambda x: x * G0
            else:
                raise KeyError(f"no real-time source for {var}")
            if key not in val:
                if allow_missing:
                    continue
                raise KeyError(f"{key} missing from the Open-Meteo response")
            out[c, n] = f(val[key])
    return out.reshape(len(variables), H, W).astype(np.float32)


def daily_00utc(data: list, days: Sequence[date], variables: Sequence[str], shape: Tuple[int, int],
                allow_missing: bool = False) -> np.ndarray:
    """(N, V, H, W) fields at 00 UTC of each day."""
    return np.stack([fields_at(data, f"{d.isoformat()}T00:00", variables, shape, allow_missing) for d in days])


class BiasCorrection:
    """Systematic GFS - ERA5 difference per calendar month, variable and grid cell (training units).

    The model was trained on ERA5; live inputs come from GFS. ``to_era5`` subtracts the bias from a
    GFS input so it looks like ERA5; ``to_gfs`` adds it back to a forecast so it can be compared with
    GFS fields. How each variable's bias was estimated is stored in ``methods`` (see
    scripts/mtech/build_gfs_bias.py): 'paired' = mean of GFS - ERA5 on the same dates (surface
    variables, from the ERA5 archive); 'climatological' = GFS monthly mean - ERA5 monthly mean of
    different years (pressure levels, which the ERA5 archive does not serve).
    """

    REG_KEYS = ("reg_mT", "reg_mW", "reg_mP", "reg_coef")

    def __init__(self, bias: np.ndarray, variables: Sequence[str], methods: Dict[str, str], info: Dict = None,
                 mos: np.ndarray = None, reg: Dict[str, np.ndarray] = None, alpha: float = None):
        if bias.shape[:2] != (12, len(variables)):
            raise ValueError(f"bias must be (12, {len(variables)}, H, W), got {bias.shape}")
        if mos is not None and mos.shape != bias.shape:
            raise ValueError("mos must have the same shape as bias")
        self.bias, self.variables, self.methods, self.info = bias.astype(np.float32), list(variables), dict(methods), dict(info or {})
        self.mos = None if mos is None else mos.astype(np.float32)
        self.reg = None if reg is None else {k: np.asarray(reg[k], np.float32) for k in self.REG_KEYS}
        self.alpha = None if alpha is None else float(alpha)

    @classmethod
    def load(cls, path: str) -> "BiasCorrection":
        with np.load(path, allow_pickle=False) as z:
            variables = [str(v) for v in z["variables"]]
            methods = dict(zip(variables, [str(m) for m in z["methods"]]))
            info = json.loads(str(z["info"])) if "info" in z else {}
            reg = {k: z[k] for k in cls.REG_KEYS} if all(k in z for k in cls.REG_KEYS) else None
            alpha = float(z["alpha"]) if "alpha" in z else None
            return cls(z["bias"], variables, methods, info, z["mos"] if "mos" in z else None, reg, alpha)

    def save(self, path: str) -> None:
        extra = {} if self.mos is None else {"mos": self.mos}
        if self.reg is not None:
            extra.update(self.reg)
        if self.alpha is not None:
            extra["alpha"] = np.array(self.alpha)
        np.savez_compressed(path, bias=self.bias, variables=np.array(self.variables), info=json.dumps(self.info),
                            methods=np.array([self.methods[v] for v in self.variables]), **extra)

    def regress(self, w_gfs: np.ndarray, persistence: np.ndarray, month: int) -> np.ndarray:
        """Regression MOS on all variables (V, H, W): mT + b (W - mW) + c (P - mP), per variable and grid box,
        with month-specific means; W = forecast in GFS space, P = today's analysis (persistence). Identity
        when no regression was fitted."""
        if self.reg is None:
            return w_gfs
        m = month - 1
        r = self.reg
        y = r["reg_mT"][m] + r["reg_coef"][..., 0] * (w_gfs - r["reg_mW"][m]) + r["reg_coef"][..., 1] * (persistence - r["reg_mP"][m])
        return y.astype(np.float32)

    def _pick(self, arr, month: int, variables: Sequence[str]) -> np.ndarray:
        if not 1 <= month <= 12:
            raise ValueError(f"month must be 1..12, got {month}")
        return arr[month - 1, [self.variables.index(v) for v in variables]]

    def to_era5(self, x: np.ndarray, month: int, variables: Sequence[str]) -> np.ndarray:
        """GFS input -> ERA5-like input (subtract the input bias of ``month``)."""
        return (x - self._pick(self.bias, month, variables)).astype(np.float32)

    def to_gfs(self, x: np.ndarray, month: int, variables: Sequence[str]) -> np.ndarray:
        """Model forecast -> GFS space: add the input bias back and, if present, subtract the
        model-output-statistics (MOS) error of ``month`` learned on past real-time forecasts."""
        y = x + self._pick(self.bias, month, variables)
        if self.mos is not None:
            y = y - self._pick(self.mos, month, variables)
        return y.astype(np.float32)


def fit_regression_mos(W: np.ndarray, P: np.ndarray, T: np.ndarray, months: np.ndarray, ridge: float = 1e-3) -> Dict[str, np.ndarray]:
    """Fit per variable and grid box: (T - mT) = b (W - mW) + c (P - mP), with monthly means m*.

    W = forecasts in GFS space, P = persistence (analysis on the issue day), T = analysis on the target
    day, all (N, V, H, W); ``months`` = calendar month of each target day. A tiny ridge keeps the
    2 x 2 solve stable. Every calendar month must occur in ``months``."""
    months = np.asarray(months)
    if set(months.tolist()) != set(range(1, 13)):
        raise ValueError("training data must cover all 12 months")
    mT = np.stack([T[months == m].mean(0) for m in range(1, 13)])
    mW = np.stack([W[months == m].mean(0) for m in range(1, 13)])
    mP = np.stack([P[months == m].mean(0) for m in range(1, 13)])
    a1, a2, y = W - mW[months - 1], P - mP[months - 1], T - mT[months - 1]
    s11, s12, s22 = (a1 * a1).sum(0), (a1 * a2).sum(0), (a2 * a2).sum(0)
    r1, r2 = (a1 * y).sum(0), (a2 * y).sum(0)
    lam = ridge * (s11 + s22) / 2
    s11, s22 = s11 + lam, s22 + lam
    det = s11 * s22 - s12 ** 2
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    b = (s22 * r1 - s12 * r2) / det
    c = (s11 * r2 - s12 * r1) / det
    return {"reg_mT": mT, "reg_mW": mW, "reg_mP": mP, "reg_coef": np.stack([b, c], -1)}


def decaying_average(pred: np.ndarray, analyses: np.ndarray, lead: int, alpha: float) -> np.ndarray:
    """Online bias correction (decaying average) of daily forecasts.

    ``pred[n]`` is the forecast issued on day n for day n + lead; ``analyses[n]`` is the analysis of day n
    (NaN or absent past the end). The forecast issued on day n is corrected by a running bias built only
    from forecasts whose target day is <= n, i.e. from information available at issue time:
    bias <- (1 - alpha) bias + alpha (forecast - analysis)."""
    pred = np.asarray(pred, np.float64)
    out = np.empty_like(pred)
    bias = np.zeros(pred.shape[1:])
    for n in range(len(pred)):
        out[n] = pred[n] - bias
        m = n - lead + 1                       # its target day n + 1 is the next issue day
        if m >= 0 and n + 1 < len(analyses):
            e = pred[m] - analyses[n + 1]
            if np.all(np.isfinite(e)):
                bias = (1 - alpha) * bias + alpha * e
    return out.astype(np.float32)


# ---------------------------------------------------------------- locations
# Approximate city-centre coordinates (degrees N, degrees E). A location is mapped to the 5.625-degree
# grid box that contains it; forecasts are box averages (about 625 km), not point forecasts.
CITIES = {
    "Ahmedabad": (23.02, 72.57), "Bengaluru": (12.97, 77.59), "Bhopal": (23.26, 77.41), "Bhubaneswar": (20.30, 85.82),
    "Chandigarh": (30.73, 76.78), "Chennai": (13.08, 80.27), "Delhi": (28.61, 77.21), "Guwahati": (26.14, 91.74),
    "Hyderabad": (17.39, 78.49), "Indore": (22.72, 75.86), "Jaipur": (26.91, 75.79), "Kochi": (9.93, 76.27),
    "Kolkata": (22.57, 88.36), "Lucknow": (26.85, 80.95), "Mumbai": (19.08, 72.88), "Nagpur": (21.15, 79.09),
    "Patna": (25.59, 85.14), "Pune": (18.52, 73.86), "Raipur": (21.25, 81.63), "Ranchi": (23.34, 85.31),
    "Srinagar": (34.08, 74.80), "Thiruvananthapuram": (8.52, 76.94), "Tiruchirappalli": (10.79, 78.70),
    "Varanasi": (25.32, 82.97), "Visakhapatnam": (17.69, 83.22),
}


def locate(lat_pt: float, lon_pt: float, lat: np.ndarray, lon: np.ndarray):
    """Grid box (i, j) containing a point, with the box edges; None if the point is outside the grid."""
    dlat, dlon = float(np.diff(lat).mean()), float(np.diff(lon).mean())
    i = int(np.floor((lat_pt - (lat[0] - dlat / 2)) / dlat))
    j = int(np.floor((lon_pt - (lon[0] - dlon / 2)) / dlon))
    if not (0 <= i < len(lat) and 0 <= j < len(lon)):
        return None
    return {"i": i, "j": j, "lat_c": float(lat[i]), "lon_c": float(lon[j]),
            "lat_range": (float(lat[i] - dlat / 2), float(lat[i] + dlat / 2)),
            "lon_range": (float(lon[j] - dlon / 2), float(lon[j] + dlon / 2))}



# Approximate region names of the 36 boxes of the 5.625 deg India grid, keyed by the box centre (lat, lon).
# Hand-written for readability on the demo; the box edges are the exact description.
BOX_REGIONS = {
    (36.5625, 67.5): "N Afghanistan / Tajikistan", (36.5625, 73.125): "Kashmir / Gilgit-Baltistan",
    (36.5625, 78.75): "Ladakh / W Tibet", (36.5625, 84.375): "N Tibetan Plateau",
    (36.5625, 90.0): "N Tibetan Plateau", (36.5625, 95.625): "NE Tibetan Plateau (Qinghai)",
    (30.9375, 67.5): "S Afghanistan / W Pakistan", (30.9375, 73.125): "Punjab (Pakistan/India) / N Rajasthan",
    (30.9375, 78.75): "Delhi / Haryana / Uttarakhand", (30.9375, 84.375): "Nepal Himalaya / SW Tibet",
    (30.9375, 90.0): "E Nepal / Sikkim / Bhutan / S Tibet", (30.9375, 95.625): "Arunachal Pradesh / SE Tibet",
    (25.3125, 67.5): "Sindh / Balochistan (Pakistan)", (25.3125, 73.125): "Rajasthan / Gujarat / W Madhya Pradesh",
    (25.3125, 78.75): "Uttar Pradesh / Madhya Pradesh", (25.3125, 84.375): "Bihar / Jharkhand / E Uttar Pradesh",
    (25.3125, 90.0): "West Bengal / Bangladesh / Assam", (25.3125, 95.625): "NE India / N Myanmar",
    (19.6875, 67.5): "Arabian Sea", (19.6875, 73.125): "Maharashtra / Konkan coast",
    (19.6875, 78.75): "Telangana / Vidarbha", (19.6875, 84.375): "Odisha / Chhattisgarh / N Andhra Pradesh",
    (19.6875, 90.0): "N Bay of Bengal", (19.6875, 95.625): "Myanmar",
    (14.0625, 67.5): "Arabian Sea", (14.0625, 73.125): "Arabian Sea / Goa-coastal Karnataka",
    (14.0625, 78.75): "Karnataka / Tamil Nadu / S Andhra Pradesh", (14.0625, 84.375): "Bay of Bengal",
    (14.0625, 90.0): "Bay of Bengal (Andaman Islands to the E)", (14.0625, 95.625): "Andaman Sea / S Myanmar",
    (8.4375, 67.5): "Arabian Sea", (8.4375, 73.125): "Arabian Sea / Lakshadweep",
    (8.4375, 78.75): "Kerala / S Tamil Nadu / Sri Lanka", (8.4375, 84.375): "Indian Ocean E of Sri Lanka",
    (8.4375, 90.0): "S Bay of Bengal", (8.4375, 95.625): "Nicobar Islands / Andaman Sea",
}


def describe_box(i: int, j: int, lat: np.ndarray, lon: np.ndarray) -> Dict[str, str]:
    """Human-readable description of grid box (i, j): approximate region name, the listed cities inside it
    (CITIES) and its exact edges."""
    dlat, dlon = float(np.diff(lat).mean()), float(np.diff(lon).mean())
    la, lo = float(lat[i]), float(lon[j])
    cities = [c for c, (a, o) in CITIES.items()
              if (r := locate(a, o, lat, lon)) is not None and (r["i"], r["j"]) == (i, j)]
    region = next((n for (ca, co), n in BOX_REGIONS.items() if abs(ca - la) < 0.01 and abs(co - lo) < 0.01),
                  f"{la:.1f}N {lo:.1f}E")
    return {"region": region, "cities": ", ".join(sorted(cities)) or "-",
            "box": f"{la - dlat / 2:.1f}-{la + dlat / 2:.1f}N, {lo - dlon / 2:.1f}-{lo + dlon / 2:.1f}E"}

def standardised_anomaly(x_phys: np.ndarray, mu: np.ndarray, sd: np.ndarray, variables: Sequence[str]) -> Dict[str, float]:
    """Max |z| per variable against the training normalisation: a quick check that the inputs look like ERA5."""
    z = (x_phys[None] - mu) / sd
    return {v: float(np.nanmax(np.abs(z[0, i]))) for i, v in enumerate(variables)}


def issue_window(issue: date, lead_days: int) -> Tuple[date, date]:
    return issue, issue + timedelta(days=lead_days)
