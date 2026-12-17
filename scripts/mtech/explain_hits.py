"""Explainability over the test period: Integrated Gradients for many correct warnings (hits) of each hazard.

For each hazard, up to --per_hazard test hits (alert issued AND event observed, 2015-2018) are explained:
  * which variables drive the warning on average (mean contribution, percentage points of probability),
  * where the evidence comes from relative to the warning box (offset composite map; target / neighbours / further),
  * faithfulness: rank agreement with occlusion, and a deletion test (top-3 variables vs 3 random variables
    set to climatology),
  * one figure per preset event (the strongest hit in its window), as shown in the demo.

    python scripts/mtech/explain_hits.py            (about 10-15 min on CPU)

Outputs: docs/mtech/results/explain/*.csv, docs/mtech/figures/explain_*.png
"""

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from climax_hazards import analysis as A  # noqa: E402
from climax_hazards import realtime as R  # noqa: E402
from climax_hazards.demo_backend import DemoBackend, DemoConfig  # noqa: E402
from climax_hazards.explain import (HazardExplainer, deletion_check, group_of, offset_composite, pretty_name,  # noqa: E402
                                    rank_agreement, ring_shares)
from climax_hazards.viz import DIV, GROUP_COLORS, GRID, MUTED, NICE, apply_style, explanation_figure, plt  # noqa: E402


def test_hits(b):
    """(issue_day, hazard, i, j, prob) of every test hit, from the saved (= live) calibrated probabilities."""
    out = []
    for k, h in enumerate(b.hazards):
        p, y = b.saved["test"][:, k], b.y["test"][:, k]
        for n, i, j in zip(*np.nonzero((p >= b.thresholds[h]) & (y == 1))):
            out.append((b.issue_days[n], h, int(i), int(j), float(p[n, i, j])))
    return pd.DataFrame(out, columns=["issue_day", "hazard", "i", "j", "prob"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--per_hazard", type=int, default=30)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--out", default="docs/mtech/results/explain")
    ap.add_argument("--fig", default="docs/mtech/figures")
    ap.add_argument("--cases_only", action="store_true", help="only redraw the preset-event figures")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)

    b = DemoBackend(DemoConfig(repo=a.repo))
    b.load_models()
    ex = HazardExplainer(b)
    ex.monthly_baseline()
    hits = test_hits(b)
    print("test hits per hazard:", hits.groupby("hazard").size().to_dict(), flush=True)
    if a.cases_only:
        case_figures(a, b, ex, hits)
        return
    rng = np.random.default_rng(0)
    sample = pd.concat([g.iloc[np.sort(rng.choice(len(g), min(a.per_hazard, len(g)), replace=False))]
                        for _, g in hits.groupby("hazard", sort=False)])

    rows, var_rows, comps = [], [], {h: [] for h in b.hazards}
    for n, r in enumerate(sample.itertuples()):
        x = b.x_phys[b._day_index[r.issue_day]]
        month = int(str(r.issue_day)[5:7])
        res = ex.explain(x, month, r.hazard, r.i, r.j, steps=a.steps)
        dl = deletion_check(ex, res, x, month, r.hazard, r.i, r.j)
        t = res["table"]
        rows.append({"issue_day": str(r.issue_day), "hazard": r.hazard, "i": r.i, "j": r.j,
                     "region": R.describe_box(r.i, r.j, b.lat, b.lon)["region"], "p": res["p"], "p_normal": res["p_base"],
                     "completeness_gap": res["gap"], "rank_rho_occlusion": rank_agreement(t["contribution"], t["occlusion_drop"]),
                     "top_variable": t.iloc[0]["name"], **ring_shares(res["map"], r.i, r.j), **dl})
        for v, c, o in zip(t["variable"], t["contribution"], t["occlusion_drop"]):
            var_rows.append({"hazard": r.hazard, "variable": v, "contribution": c, "occlusion_drop": o})
        comps[r.hazard].append(offset_composite(res["map"], r.i, r.j))
        print(f"[{n + 1}/{len(sample)}] {r.hazard} {r.issue_day} box ({r.i},{r.j}) p={res['p']:.2f} "
              f"top={t.iloc[0]['name']} rho={rows[-1]['rank_rho_occlusion']:.2f}", flush=True)

    per_hit = pd.DataFrame(rows)
    per_hit.to_csv(os.path.join(a.out, "per_hit.csv"), index=False)
    vr = pd.DataFrame(var_rows)
    by_var = vr.groupby(["hazard", "variable"], sort=False).agg(
        mean_contribution=("contribution", "mean"), mean_abs=("contribution", lambda s: s.abs().mean()),
        share_positive=("contribution", lambda s: (s > 0).mean()), mean_occlusion_drop=("occlusion_drop", "mean")).reset_index()
    by_var["name"] = by_var["variable"].map(pretty_name)
    by_var["group"] = by_var["variable"].map(group_of)
    by_var.to_csv(os.path.join(a.out, "by_variable.csv"), index=False)
    summ = per_hit.groupby("hazard", sort=False).agg(
        hits_explained=("p", "size"), mean_p=("p", "mean"), mean_p_normal=("p_normal", "mean"),
        median_abs_completeness_gap=("completeness_gap", lambda s: s.abs().median()),
        mean_rank_rho=("rank_rho_occlusion", "mean"), drop_top3=("drop_top", "mean"), drop_random3=("drop_random", "mean"),
        share_target_box=("target box", "mean"), share_neighbours=("neighbours", "mean"), share_further=("further", "mean")).reset_index()
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    print(summ.round(3).to_string(), flush=True)

    # ---- figure: mean contribution per variable, per hazard ----
    apply_style()
    fig, axes = plt.subplots(1, len(b.hazards), figsize=(4.4 * len(b.hazards), 4.6), constrained_layout=True, sharey=True)
    order = list(b.variables)
    for ax, h in zip(np.atleast_1d(axes), b.hazards):
        d = by_var[by_var["hazard"] == h].set_index("variable").reindex(order)
        y = np.arange(len(order))[::-1]
        ax.barh(y, d["mean_contribution"] * 100, color=[GROUP_COLORS[group_of(v)] for v in order])
        ax.scatter(d["mean_occlusion_drop"] * 100, y, s=10, color="#0b0b0b", zorder=3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_yticks(y, [pretty_name(v) for v in order])
        n = int((per_hit["hazard"] == h).sum())
        ax.set_title(f"{NICE[h]} ({n} hits)")
        ax.set_xlabel("mean contribution (points)")
    fig.suptitle("What drives correct warnings, test 2015-2018 (bars: Integrated Gradients; dots: occlusion)",
                 fontsize=10, fontweight="bold")
    fig.savefig(os.path.join(a.fig, "explain_variables.png"), dpi=200)
    plt.close(fig)

    # ---- figure: where the evidence comes from, relative to the warning box ----
    fig, axes = plt.subplots(1, len(b.hazards), figsize=(4.2 * len(b.hazards), 3.9), constrained_layout=True)
    for ax, h in zip(np.atleast_1d(axes), b.hazards):
        if not comps[h]:
            ax.set_axis_off()
            continue
        c = np.nanmean(np.stack(comps[h]), 0) * 100
        v = float(np.nanmax(np.abs(c)))
        im = ax.imshow(c, origin="lower", cmap=DIV, vmin=-v, vmax=v, extent=(-5.5, 5.5, -5.5, 5.5))
        ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="#0b0b0b", lw=1.4))
        ax.set_xlabel("boxes east of the warning box")
        ax.set_ylabel("boxes north")
        ax.set_title(NICE[h])
        fig.colorbar(im, ax=ax, shrink=0.8, label="mean contribution (points)")
    fig.suptitle("Where the evidence comes from (average over hits, centred on the warning box)", fontsize=10, fontweight="bold")
    fig.savefig(os.path.join(a.fig, "explain_where.png"), dpi=200)
    plt.close(fig)

    case_figures(a, b, ex, hits)
    print("done", flush=True)


def case_figures(a, b, ex, hits):
    """One figure per preset event: the strongest hit in its window."""
    for case in A.CASES:
        h = case["hazard"]
        cells = set(A.nearest_cells(b.lat, b.lon, case["points"]))
        cand = hits[(hits["hazard"] == h) & hits.apply(lambda r: (r.i, r.j) in cells, axis=1)
                    & (hits["issue_day"] + np.timedelta64(b.cfg.lead_days, "D") >= np.datetime64(case["start"]))
                    & (hits["issue_day"] + np.timedelta64(b.cfg.lead_days, "D") <= np.datetime64(case["end"]))]
        if cand.empty:
            print(f"{case['title']}: no hit in the window (missed), no figure", flush=True)
            continue
        r = cand.sort_values("prob").iloc[-1]
        x = b.x_phys[b._day_index[r.issue_day]]
        res = ex.explain(x, int(str(r.issue_day)[5:7]), h, r.i, r.j, steps=a.steps)
        box = R.describe_box(r.i, r.j, b.lat, b.lon)
        tgt = str(np.datetime64(r.issue_day, "D") + np.timedelta64(b.cfg.lead_days, "D"))
        fig = explanation_figure(res, b.lat, b.lon, r.i, r.j,
                                 f"{case['title']}: {NICE[h]} warning for {tgt}, {box['region']} "
                                 f"(p = {res['p']:.2f}, normal day {res['p_base']:.2f})")
        fig.savefig(os.path.join(a.fig, f"explain_{case['name']}.png"), dpi=200)
        plt.close(fig)
        print(f"{case['title']}: figure for {tgt}, box ({r.i},{r.j}), p={res['p']:.2f}", flush=True)


if __name__ == "__main__":
    main()
