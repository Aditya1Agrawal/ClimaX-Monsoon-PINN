"""Demo backend tests.

The integration tests run only where the real data and the notebook-07 outputs exist (they are
git-ignored), and check that live inference reproduces the saved Kaggle predictions.
"""

import os

import numpy as np
import pytest

pytest.importorskip("sklearn")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HAVE_DATA = all(os.path.exists(os.path.join(REPO, p)) for p in (
    "regional_climax_dataset_6x6_corrected/lat.npy",
    "outputs/kaggle_v3/stageB/preds/targets.npz",
    "docs/mtech/results/analysis/calibration.csv"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="demo data / notebook-07 outputs not present")


@pytest.fixture(scope="module")
def backend():
    from climax_hazards.demo_backend import DemoBackend, DemoConfig

    return DemoBackend(DemoConfig(repo=REPO))


@needs_data
def test_saved_mode_forecast_and_tables(backend):
    fc = backend.forecast("2015-05-22", live=False)
    assert str(fc.target_day) == "2015-05-25" and not fc.live
    assert fc.prob.shape == fc.observed.shape == fc.alerts.shape == (len(backend.hazards), 6, 6)
    assert not fc.alerts[~np.isfinite(fc.observed)].any()          # never alert where the hazard is undefined
    v = backend.verification(fc)
    assert (v["hits"] + v["misses"] == v["observed event cells"]).all()
    assert (v["hits"] + v["false alarms"] == v["alerts"]).all()
    t = backend.alert_table(fc)
    assert len(t) == int(fc.alerts.sum()) and (t["probability"] >= t["threshold"]).all()
    assert t["region"].str.len().gt(0).all() and t["box"].str.contains("N, ").all()


@needs_data
def test_calibration_matches_analysis_and_is_monotonic(backend):
    import pandas as pd

    from climax_hazards import hazard_model as hm

    ov = pd.read_csv(os.path.join(REPO, "docs/mtech/results/analysis/overall_test.csv")).set_index(["source", "hazard"])
    for k, h in enumerate(backend.hazards):
        ap = hm.average_precision(backend.saved["test"][:, k], backend.y["test"][:, k])
        assert abs(ap - ov.loc[("ClimaX (calibrated)", h), "pr_auc"]) < 1e-6
    p = np.linspace(0.01, 0.99, 50)[:, None, None, None] * np.ones((1, len(backend.hazards), 1, 1))
    c = backend.calibrate(p, "ClimaX")
    assert np.all(np.diff(c[:, :, 0, 0], axis=0) > 0)


@needs_data
def test_unknown_day_raises(backend):
    with pytest.raises(KeyError):
        backend.forecast("2012-01-01", live=False)


@needs_data
def test_event_window(backend):
    from climax_hazards.analysis import CASES

    ser = backend.event(CASES[0])
    assert (ser["target_day"] - ser["issue_day"] == np.timedelta64(3, "D")).all()
    assert (ser["observed"] == 1).sum() > 0


@needs_data
@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, "outputs/kaggle_v3/stageA/A_multi_s0/best_encoder.ckpt")),
                    reason="checkpoints not present")
def test_live_inference_reproduces_saved_predictions(backend):
    pytest.importorskip("timm")
    fc = backend.forecast("2015-05-22", live=True)
    assert fc.live and fc.max_abs_diff_vs_saved < 1e-4
    assert fc.weather_pred is not None and fc.weather_true is not None
    pe = backend.physics_errors("2015-05-22")
    assert set(pe["model"]) == {"multi-layer physics", "no physics"} and len(pe) == 12


@needs_data
@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, "outputs/kaggle_v3/stageA/A_multi_s0/best_encoder.ckpt")),
                    reason="checkpoints not present")
def test_realtime_path_equals_validated_path(backend):
    """forecast_from_fields (used for live GFS inputs) gives the same probabilities as the validated path on an ERA5 input."""
    pytest.importorskip("timm")
    d = np.datetime64("2015-05-22")
    x = backend.x_phys[backend._day_index[d]]
    out = backend.forecast_from_fields(x, d + np.timedelta64(3, "D"))
    fc = backend.forecast(d, live=False)
    defined = backend.defined_cells()
    assert np.allclose(out["prob"][defined], fc.prob[defined], atol=1e-4)
    assert all(out["applicable"].values())                      # May: heatwave season
    nov = backend.forecast_from_fields(x, np.datetime64("2015-11-25"))
    assert not nov["applicable"]["heatwave"] and not nov["alerts"][backend.hazards.index("heatwave")].any()
    with pytest.raises(ValueError):
        backend.forecast_from_fields(x * np.nan, d)
    sk = backend.realtime_skill(backend.x_phys[:10], ["geopotential_500"])
    assert sk.loc[0, "forecasts"] == 7 and sk.loc[0, "ClimaX"] < sk.loc[0, "persistence"]


@needs_data
@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, "outputs/kaggle_v3/stageA/A_multi_s0/best_encoder.ckpt")),
                    reason="checkpoints not present")
def test_zero_bias_correction_changes_nothing(backend):
    pytest.importorskip("timm")
    from climax_hazards import realtime as R

    d = np.datetime64("2015-05-22")
    x = backend.x_phys[backend._day_index[d]]
    zero = R.BiasCorrection(np.zeros((12, len(backend.variables), 6, 6), np.float32), backend.variables,
                            {v: "none" for v in backend.variables})
    a = backend.forecast_from_fields(x, d + np.timedelta64(3, "D"))
    c = backend.forecast_from_fields(x, d + np.timedelta64(3, "D"), bias=zero, issue_month=5)
    assert c["corrected"] and not a["corrected"]
    assert np.allclose(a["prob"], c["prob"], equal_nan=True)
    assert all(np.allclose(a["weather_pred"][v], c["weather_pred"][v]) for v in a["weather_pred"])
    sk = backend.realtime_skill(backend.x_phys[:8], ["2m_temperature"], bias=zero, months=[1] * 8)
    assert abs(sk.loc[0, "ClimaX"] - sk.loc[0, "ClimaX corrected"]) < 1e-4


@needs_data
@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, "outputs/kaggle_v3/stageA/A_multi_s0/best_encoder.ckpt")),
                    reason="checkpoints not present")
def test_explanation_of_a_real_hit(backend, tmp_path):
    """The explained probability equals the displayed one; attributions add up; occlusion broadly agrees."""
    pytest.importorskip("timm")
    from climax_hazards.explain import HazardExplainer, deletion_check, rank_agreement

    fc = backend.forecast("2015-05-22", live=True)
    k = backend.hazards.index("heatwave")
    i, j = [(int(a), int(c)) for a, c in zip(*np.nonzero(fc.alerts[k] & (fc.observed[k] == 1)))][0]
    ex = HazardExplainer(backend)
    x = backend.x_phys[backend._day_index[np.datetime64("2015-05-22")]]
    r = ex.explain(x, 5, "heatwave", i, j, steps=16)
    assert abs(r["p"] - fc.prob[k, i, j]) < 1e-3                       # same probability as the demo shows
    assert r["p"] > r["p_base"] and abs(r["gap"]) < 0.25 * (r["p"] - r["p_base"])
    assert rank_agreement(r["table"]["contribution"], r["table"]["occlusion_drop"]) > 0.5
    d = deletion_check(ex, r, x, 5, "heatwave", i, j, n_random=5)
    assert d["drop_top"] > d["drop_random"]
