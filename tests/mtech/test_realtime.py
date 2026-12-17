"""Real-time input conversion (no network: the Open-Meteo response is faked)."""

from datetime import date
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from climax_hazards import realtime as R

VARS = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "geopotential_500", "temperature_850"]


def test_wind_uv_meteorological_convention():
    u, v = R.wind_uv([10, 10, 10, 10], [0, 90, 180, 270])     # from N, E, S, W
    assert np.allclose(u, [0, -10, 0, 10], atol=1e-9)
    assert np.allclose(v, [-10, 0, 10, 0], atol=1e-9)


def _fake(n_points, t="2026-11-23T00:00"):
    hourly = {"time": ["2026-11-22T23:00", t]}
    for k in R.openmeteo_hourly_names():
        hourly[k] = [0.0, 1.0]
    hourly["temperature_2m"] = [0.0, 25.0]
    hourly["temperature_850hPa"] = [0.0, 15.0]
    hourly["geopotential_height_500hPa"] = [0.0, 5880.0]
    hourly["wind_speed_10m"] = [0.0, 5.0]
    hourly["wind_direction_10m"] = [0.0, 270.0]                 # westerly
    return [{"hourly": hourly} for _ in range(n_points)]


def test_fields_units_and_shape():
    x = R.fields_at(_fake(4), "2026-11-23T00:00", VARS, (2, 2))
    assert x.shape == (5, 2, 2)
    assert np.allclose(x[0], 298.15) and np.allclose(x[4], 288.15)       # degC -> K
    assert np.allclose(x[3], 5880.0 * R.G0, rtol=1e-6)                  # gpm -> m^2/s^2
    assert np.allclose(x[1], 5.0) and np.allclose(x[2], 0.0, atol=1e-6)  # westerly -> u > 0
    with pytest.raises(KeyError):
        R.fields_at(_fake(4), "2026-11-24T00:00", VARS, (2, 2))


def test_url_contains_all_cells_and_variables():
    lat, lon = np.array([8.4375, 14.0625]), np.array([67.5, 73.125, 78.75])
    q = parse_qs(urlparse(R.build_url(lat, lon, date(2026, 11, 23), date(2026, 11, 26))).query)
    assert len(q["latitude"][0].split(",")) == 6 == len(q["longitude"][0].split(","))
    assert set(q["hourly"][0].split(",")) == set(R.openmeteo_hourly_names())
    assert q["timezone"] == ["UTC"] and q["wind_speed_unit"] == ["ms"]
    assert q["elevation"][0].split(",") == ["nan"] * 6        # model-grid values, no terrain downscaling


def test_standardised_anomaly():
    mu = np.zeros((1, 2, 1, 1), np.float32)
    sd = np.ones((1, 2, 1, 1), np.float32)
    x = np.zeros((2, 2, 2), np.float32)
    x[1, 0, 0] = 5
    z = R.standardised_anomaly(x, mu, sd, ["a", "b"])
    assert z == {"a": 0.0, "b": 5.0}


LAT = np.array([8.4375, 14.0625, 19.6875, 25.3125, 30.9375, 36.5625])
LON = np.array([67.5, 73.125, 78.75, 84.375, 90.0, 95.625])


def test_locate_cities_and_edges():
    box = R.locate(*R.CITIES["Chennai"], LAT, LON)                 # 13.08 N, 80.27 E
    assert (box["i"], box["j"]) == (1, 2) and box["lat_range"] == (11.25, 16.875)
    assert R.locate(*R.CITIES["Delhi"], LAT, LON)["i"] == 4        # 28.6 N lies in the 30.94 N box
    assert R.locate(11.26, 75.94, LAT, LON)["j"] == 2               # just inside the 78.75 E box
    assert R.locate(3.0, 80.0, LAT, LON) is None                    # south of the grid
    assert R.locate(20.0, 100.0, LAT, LON) is None                  # east of the grid
    assert all(R.locate(la, lo, LAT, LON) is not None for la, lo in R.CITIES.values())


def test_bias_correction_round_trip_and_month(tmp_path):
    variables = ["2m_temperature", "geopotential_500"]
    bias = np.zeros((12, 2, 2, 2), np.float32)
    bias[0, 0] = 1.5                                                # January t2m: GFS 1.5 K warmer
    bias[6, 1] = 30.0                                               # July z500
    bc = R.BiasCorrection(bias, variables, {"2m_temperature": "paired", "geopotential_500": "climatological"}, {"a": 1})
    x = np.ones((2, 2, 2), np.float32) * 300
    assert np.allclose(bc.to_era5(x, 1, variables)[0], 298.5) and np.allclose(bc.to_era5(x, 1, variables)[1], 300)
    assert np.allclose(bc.to_gfs(bc.to_era5(x, 7, variables), 7, variables), x)
    assert np.allclose(bc.to_era5(x, 7, ["geopotential_500"])[0], 270)   # variable subset in another order
    p = str(tmp_path / "b.npz")
    bc.save(p)
    bc2 = R.BiasCorrection.load(p)
    assert bc2.variables == variables and bc2.methods == bc.methods and bc2.info == {"a": 1} and np.allclose(bc2.bias, bias)
    with pytest.raises(ValueError):
        bc.to_era5(x, 13, variables)


def test_fields_allow_missing_for_surface_only_archive():
    hourly = {"time": ["2026-11-23T00:00"], "temperature_2m": [20.0], "wind_speed_10m": [5.0], "wind_direction_10m": [270.0]}
    data = [{"hourly": hourly} for _ in range(4)]
    x = R.fields_at(data, "2026-11-23T00:00", VARS, (2, 2), allow_missing=True)
    assert np.allclose(x[0], 293.15) and np.allclose(x[1], 5.0) and np.isnan(x[3]).all() and np.isnan(x[4]).all()
    with pytest.raises(KeyError):
        R.fields_at(data, "2026-11-23T00:00", VARS, (2, 2))


def test_regression_mos_recovers_known_weights():
    rng = np.random.default_rng(0)
    n = 24 * 12
    months = np.tile(np.arange(1, 13), n // 12)
    W = rng.normal(size=(n, 1, 2, 2)).astype(np.float32)
    P = rng.normal(size=(n, 1, 2, 2)).astype(np.float32)
    offset = months[:, None, None, None] * 0.5                       # month-specific mean
    T = (offset + 0.6 * W + 0.3 * P).astype(np.float32)
    reg = R.fit_regression_mos(W, P, T, months, ridge=0.0)
    assert np.allclose(reg["reg_coef"][..., 0], 0.6, atol=1e-3) and np.allclose(reg["reg_coef"][..., 1], 0.3, atol=1e-3)
    bc = R.BiasCorrection(np.zeros((12, 1, 2, 2), np.float32), ["2m_temperature"], {"2m_temperature": "none"}, reg=reg)
    assert np.allclose(bc.regress(W[5], P[5], months[5]), T[5], atol=1e-3)
    with pytest.raises(ValueError):
        R.fit_regression_mos(W[:5], P[:5], T[:5], months[:5])         # not all months covered


def test_decaying_average_uses_only_past_information():
    rng = np.random.default_rng(1)
    lead, n = 3, 40
    analyses = rng.normal(size=(n, 2)).astype(np.float32)
    pred = (np.roll(analyses, -lead, axis=0) + 1.5).astype(np.float32)   # forecast for day n+lead, biased by +1.5
    out = R.decaying_average(pred, analyses, lead, alpha=0.2)
    # changing analyses after day k must not change the corrected forecasts issued up to day k
    k = 20
    a2 = analyses.copy()
    a2[k + 1:] += 100.0
    out2 = R.decaying_average(pred, a2, lead, alpha=0.2)
    assert np.allclose(out[:k + 1], out2[:k + 1])
    # and the constant bias is learned: late forecasts are much closer to the truth than the raw ones
    truth = analyses[lead + 25:n]
    assert np.abs(out[25:n - lead] - truth).mean() < 0.3 * np.abs(pred[25:n - lead] - truth).mean()


def test_describe_box_names_every_box():
    d = R.describe_box(4, 3, LAT, LON)                              # the 30.94 N, 84.38 E alert box
    assert d["region"] == "Nepal Himalaya / SW Tibet" and d["cities"] == "-" and d["box"] == "28.1-33.8N, 81.6-87.2E"
    assert R.describe_box(1, 2, LAT, LON)["cities"] == "Bengaluru, Chennai"
    names = {R.describe_box(i, j, LAT, LON)["region"] for i in range(6) for j in range(6)}
    assert not any(n[0].isdigit() for n in names)                  # every box has a hand-written name
