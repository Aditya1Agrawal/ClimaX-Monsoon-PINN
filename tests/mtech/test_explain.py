"""Explainability: Integrated Gradients properties on toy functions, helpers, and (with data) the real model."""

import numpy as np
import pandas as pd
import pytest
import torch

from climax_hazards import explain as X


def test_ig_exact_for_linear_function():
    w = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
    f = lambda z: (z * w).sum((1, 2))                                   # noqa: E731
    x, b = np.array([[1.0, 2.0], [3.0, -1.0]], np.float32), np.zeros((2, 2), np.float32)
    attr, fx, fb = X.integrated_gradients(f, x, b, steps=4)
    assert np.allclose(attr, x * w.numpy()) and np.isclose(fx, float((x * w.numpy()).sum())) and fb == 0


def test_ig_completeness_for_nonlinear_function():
    f = lambda z: torch.sigmoid((z ** 2).sum(1) - 1.0)                  # noqa: E731
    x, b = np.array([1.2, -0.7, 0.3], np.float32), np.array([0.1, 0.2, -0.1], np.float32)
    attr, fx, fb = X.integrated_gradients(f, x, b, steps=64)
    assert abs(attr.sum() - (fx - fb)) < 1e-3                           # attributions add up to the change
    assert attr[2] < attr[0]                                            # the larger move matters more
    with pytest.raises(ValueError):
        X.integrated_gradients(f, x, b[:2])


def test_names_groups_rings_and_ranks():
    assert X.pretty_name("temperature_850") == "Temperature 850 hPa" and X.pretty_name("2m_temperature") == "2 m temperature"
    assert X.group_of("geopotential_500") == "geopotential (levels)" and X.group_of("10m_v_component_of_wind") == "surface wind"
    m = np.zeros((6, 6))
    m[2, 3], m[3, 3], m[0, 0] = 2.0, -1.0, 1.0
    r = X.ring_shares(m, 2, 3)
    assert np.isclose(r["target box"], 0.5) and np.isclose(r["neighbours"], 0.25) and np.isclose(r["further"], 0.25)
    assert X.ring_shares(np.zeros((6, 6)), 0, 0)["target box"] == 0.0
    assert np.isclose(X.rank_agreement([1, 2, 3], [10, 20, 30]), 1.0)
    c = X.offset_composite(np.arange(36.0).reshape(6, 6), 0, 0)
    assert c[5, 5] == 0 and c[10, 10] == 35 and np.isnan(c[0, 0])
    t = pd.DataFrame({"group": ["a", "b", "a"], "contribution": [1.0, 2.0, 3.0], "occlusion_drop": [0.0, 1.0, 1.0]})
    assert X.group_table(t).set_index("group").loc["a", "contribution"] == 4.0
