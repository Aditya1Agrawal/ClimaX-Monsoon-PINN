"""Why did the model raise a warning? Integrated Gradients attribution for the hazard probabilities.

For one hazard at one grid box, the explained quantity is the **calibrated ClimaX probability** shown in the demo
(mean over the 3 encoders x 3 head seeds, then the validation Platt map). Integrated Gradients (Sundararajan et al.,
2017) attributes the difference

    p(today's inputs) - p(baseline inputs)

to every input value (17 variables x 36 grid boxes). The baseline is the **monthly climatology** of the 00 UTC training
inputs (1979-2014 years of the training split), i.e. "a normal day for this month". The attributions add up to that
difference (completeness), so each number reads as "percentage points of warning probability contributed by this
variable at this box". Positive = pushed the probability up.

A second, model-agnostic check is **occlusion**: replace one variable (all 36 boxes) by its climatology and
measure how much the probability falls. If the two methods rank the variables alike, the explanation is faithful
to the model, not an artefact of the gradient method.
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRETTY = {"2m_temperature": "2 m temperature", "10m_u_component_of_wind": "10 m wind u (W-E)",
          "10m_v_component_of_wind": "10 m wind v (S-N)"}


def pretty_name(v: str) -> str:
    """'temperature_850' -> 'Temperature 850 hPa', 'geopotential_500' -> 'Geopotential 500 hPa'."""
    if v in PRETTY:
        return PRETTY[v]
    name, _, lev = v.rpartition("_")
    return f"{name.capitalize()} {lev} hPa" if lev.isdigit() else v


def group_of(v: str) -> str:
    if v == "2m_temperature":
        return "surface temperature"
    if v.startswith("10m_"):
        return "surface wind"
    return "temperature (levels)" if v.startswith("temperature") else "geopotential (levels)"


def integrated_gradients(f: Callable, x: np.ndarray, baseline: np.ndarray, steps: int = 32, batch: int = 16):
    """Integrated Gradients of a scalar model output.

    f: torch (B, ...) -> (B,) differentiable; x, baseline: arrays of the same shape (no batch dim).
    Returns (attribution like x, f(x), f(baseline)). Riemann midpoint rule with ``steps`` points.
    """
    import torch

    if x.shape != baseline.shape:
        raise ValueError(f"x {x.shape} and baseline {baseline.shape} differ")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    xt, bt = torch.from_numpy(np.asarray(x, np.float32)), torch.from_numpy(np.asarray(baseline, np.float32))
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    grad_sum = torch.zeros_like(xt)
    for a in alphas.split(batch):
        path = (bt + a.view(-1, *[1] * xt.dim()) * (xt - bt)).requires_grad_(True)
        out = f(path)
        (g,) = torch.autograd.grad(out.sum(), path)
        grad_sum += g.sum(0)
    with torch.no_grad():
        fx, fb = f(torch.stack([xt, bt])).tolist()
    return ((xt - bt) * grad_sum / steps).numpy(), float(fx), float(fb)


class HazardExplainer:
    """Attribution for the demo backend (``DemoBackend`` with models loaded)."""

    def __init__(self, backend, baseline_file: str | None = None):
        self.b = backend
        self.baseline_file = baseline_file or backend.cfg.path("docs/mtech/results/explain/monthly_baseline.npz")
        self._clim = None

    # ---------- baseline ----------
    def monthly_baseline(self) -> np.ndarray:
        """(12, V, H, W) mean 00 UTC input per calendar month over the training split (cached to a small npz)."""
        if self._clim is not None:
            return self._clim
        if os.path.exists(self.baseline_file):
            d = np.load(self.baseline_file)
            if list(d["variables"]) == list(self.b.variables):
                self._clim = d["clim"]
                return self._clim
        from climax_hazards import hazard_data as hd

        logger.info("computing the monthly training climatology (one-off)")
        times, x = hd.load_inputs(self.b.cfg.path(self.b.cfg.data_dir), "train", self.b.variables, (0,))
        months = times.astype("datetime64[M]").astype(int) % 12
        clim = np.stack([x[months == m].mean(0) for m in range(12)]).astype(np.float32)
        os.makedirs(os.path.dirname(self.baseline_file), exist_ok=True)
        np.savez_compressed(self.baseline_file, clim=clim, variables=np.array(self.b.variables),
                            years=np.array([str(times[0])[:4], str(times[-1])[:4]]))
        self._clim = clim
        return clim

    # ---------- the explained function ----------
    def score_fn(self, hazard: str, i: int, j: int) -> Callable:
        """Normalised inputs (B, V, H, W) -> calibrated probability of ``hazard`` at box (i, j), differentiable."""
        import torch

        b = self.b
        b.load_models()
        k = b.hazards.index(hazard)
        a, c = b.platt[("ClimaX", hazard)]

        def f(xn):
            lt = torch.full((len(xn),), b.lead_hours / 100.0)
            probs = []
            for _, net, heads in b.models:
                tok = net.forward_encoder(xn, lt, tuple(b.variables))
                probs += [torch.sigmoid(h(tok)[:, k, i, j]) for h in heads]
            p = torch.stack(probs).mean(0).clamp(1e-6, 1 - 1e-6)
            return torch.sigmoid(a * torch.log(p / (1 - p)) + c)

        return f

    # ---------- main entry ----------
    def explain(self, x_phys: np.ndarray, month: int, hazard: str, i: int, j: int, steps: int = 32,
                occlusion: bool = True) -> Dict:
        """Attribution of the warning for ``hazard`` at box (i, j) given one day's inputs ``x_phys`` (V, H, W).

        Returns dict: attr (V, H, W) in probability units, p (today), p_base (climatology day), gap
        (completeness error), table (per-variable DataFrame), map (H, W) sum over variables, and, with
        ``occlusion``, the per-variable probability drop when that variable is set to climatology.
        """
        import torch

        if x_phys.shape != (len(self.b.variables), len(self.b.lat), len(self.b.lon)):
            raise ValueError(f"x_phys must be (V, H, W), got {x_phys.shape}")
        if not 1 <= month <= 12:
            raise ValueError(f"month {month}")
        mu, sd = self.b.mu[0], self.b.sd[0]
        xn = ((x_phys - mu) / sd).astype(np.float32)
        bn = ((self.monthly_baseline()[month - 1] - mu) / sd).astype(np.float32)
        f = self.score_fn(hazard, i, j)
        attr, p, p0 = integrated_gradients(f, xn, bn, steps=steps)
        out = {"variables": list(self.b.variables), "attr": attr, "p": p, "p_base": p0, "gap": float(attr.sum() - (p - p0)), "map": attr.sum(0)}
        tab = pd.DataFrame({"variable": self.b.variables, "name": [pretty_name(v) for v in self.b.variables],
                            "group": [group_of(v) for v in self.b.variables],
                            "contribution": attr.sum((1, 2)),
                            "in_target_box": attr[:, i, j]})
        if occlusion:
            V = len(self.b.variables)
            xo = np.repeat(xn[None], V, 0)
            xo[np.arange(V), np.arange(V)] = bn
            with torch.no_grad():
                po = f(torch.from_numpy(xo)).numpy()
            tab["occlusion_drop"] = p - po
        out["table"] = tab.sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)
        return out


def group_table(table: pd.DataFrame) -> pd.DataFrame:
    """Sum the per-variable contributions into the 4 variable groups."""
    cols = [c for c in ("contribution", "occlusion_drop") if c in table]
    return table.groupby("group", sort=False)[cols].sum().reset_index()


def ring_shares(attr_map: np.ndarray, i: int, j: int) -> Dict[str, float]:
    """Share of the total |attribution| in the target box, its 8 neighbours, and further away."""
    H, W = attr_map.shape
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    d = np.maximum(np.abs(ii - i), np.abs(jj - j))
    tot = np.abs(attr_map).sum()
    if tot == 0:
        return {"target box": 0.0, "neighbours": 0.0, "further": 0.0}
    return {"target box": float(np.abs(attr_map[d == 0]).sum() / tot),
            "neighbours": float(np.abs(attr_map[d == 1]).sum() / tot),
            "further": float(np.abs(attr_map[d >= 2]).sum() / tot)}


def rank_agreement(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation (no scipy needed)."""
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def deletion_check(explainer: "HazardExplainer", res: Dict, x_phys: np.ndarray, month: int, hazard: str, i: int, j: int,
                   k: int = 3, n_random: int = 20, seed: int = 0) -> Dict[str, float]:
    """Faithfulness test: set the ``k`` variables with the largest positive contribution to climatology and compare the
    probability drop with setting ``k`` random variables to climatology (mean over ``n_random`` draws)."""
    import torch

    b = explainer.b
    V = len(b.variables)
    if not 1 <= k < V:
        raise ValueError(f"k must be in 1..{V - 1}")
    mu, sd = b.mu[0], b.sd[0]
    xn = ((x_phys - mu) / sd).astype(np.float32)
    bn = ((explainer.monthly_baseline()[month - 1] - mu) / sd).astype(np.float32)
    contrib = res["attr"].sum((1, 2))
    top = np.argsort(-contrib)[:k]
    rng = np.random.default_rng(seed)
    sets = [top] + [rng.choice(V, k, replace=False) for _ in range(n_random)]
    xs = np.repeat(xn[None], len(sets), 0)
    for n, s in enumerate(sets):
        xs[n, s] = bn[s]
    with torch.no_grad():
        p = explainer.score_fn(hazard, i, j)(torch.from_numpy(xs)).numpy()
    return {"drop_top": float(res["p"] - p[0]), "drop_random": float(res["p"] - p[1:].mean())}


def offset_composite(attr_map: np.ndarray, i: int, j: int, radius: int = 5) -> np.ndarray:
    """Place a (H, W) map on a (2r+1, 2r+1) grid centred on the target box (NaN outside the domain)."""
    H, W = attr_map.shape
    out = np.full((2 * radius + 1, 2 * radius + 1), np.nan)
    for a in range(H):
        for c in range(W):
            out[a - i + radius, c - j + radius] = attr_map[a, c]
    return out
