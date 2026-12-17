"""'Why this warning?' tab: Integrated Gradients attribution of one warning to input variables and grid boxes."""

from __future__ import annotations

import numpy as np
import streamlit as st

from climax_hazards import realtime as R
from climax_hazards.explain import HazardExplainer, group_table, rank_agreement, ring_shares
from climax_hazards.viz import NICE, explanation_figure, plt

G0 = 9.80665


@st.cache_resource(show_spinner=False)
def _explainer(_b):
    return HazardExplainer(_b)


def _anomaly_text(var: str, today: float, normal: float) -> str:
    d = today - normal
    if var.startswith("geopotential"):
        return f"{d / G0:+.0f} m height vs normal"
    if "wind" in var:
        return f"{today:+.1f} m/s (normal {normal:+.1f})"
    return f"{d:+.1f} K vs normal"


def _choices(b, fc, loc):
    """Alerts of this forecast (hits first), then the sidebar location for every defined hazard."""
    out = []
    for k, h in enumerate(fc.hazards):
        for i, j in zip(*np.nonzero(fc.alerts[k])):
            hit = fc.observed[k, i, j] == 1
            out.append((0 if hit else 1, h, int(i), int(j), "hit" if hit else "false alarm"))
    if loc:
        for k, h in enumerate(fc.hazards):
            if loc["defined"].get(h) and not fc.alerts[k, loc["i"], loc["j"]]:
                out.append((2, h, loc["i"], loc["j"], f"no alert ({loc['name']})"))
    out.sort()
    return [(h, i, j, tag) for _, h, i, j, tag in out]


def render(b, fc, loc) -> None:
    st.subheader("Why did the model raise this warning?")
    st.markdown(
        "**Integrated Gradients** splits the warning probability into contributions from every input "
        "(17 variables × 36 grid boxes), measured against a **normal day for this month** (1979-2014 training "
        "climatology). The contributions add up to *probability today − probability on a normal day*. "
        "Black dots: **occlusion check**, the probability drop when that one variable is replaced by its "
        "climatology. If both agree, the explanation reflects the model, not the method.")
    if not fc.live:
        st.info("Explanations need live inference (turn on 'Run the model live').")
        return
    ch = _choices(b, fc, loc)
    if not ch:
        st.info("No alerts for this forecast. Pick a location in the sidebar to explain its (low) probabilities.")
        return
    lab = [f"{NICE[h]}, {R.describe_box(i, j, b.lat, b.lon)['region']} ({tag}, p = {fc.prob[b.hazards.index(h), i, j]:.2f})"
           for h, i, j, tag in ch]
    sel = st.selectbox("Warning to explain", range(len(ch)), format_func=lambda n: lab[n])
    h, i, j, tag = ch[sel]
    key = (str(fc.issue_day), h, i, j)
    cache = st.session_state.setdefault("explanations", {})
    if key not in cache:
        with st.spinner("Computing the attribution (about 6 s on CPU) ..."):
            ex = _explainer(b)
            x = b.x_phys[b._day_index[fc.issue_day]]
            month = int(str(fc.issue_day)[5:7])
            cache[key] = ex.explain(x, month, h, i, j)
            cache[key]["normal"] = ex.monthly_baseline()[month - 1]
            cache[key]["x"] = x
    res = cache[key]
    box = R.describe_box(i, j, b.lat, b.lon)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Probability today", f"{res['p']:.0%}")
    c2.metric("On a normal day", f"{res['p_base']:.0%}")
    c3.metric("Alert threshold", f"{fc.thresholds[h]:.0%}")
    c4.metric("Methods agree (rank ρ)", f"{rank_agreement(res['table']['contribution'], res['table']['occlusion_drop']):.2f}",
              help="Spearman rank correlation between Integrated Gradients and occlusion over the 17 variables")
    title = f"{NICE[h]} on {fc.target_day}, {box['region']} ({box['box']}): {tag}"
    fig = explanation_figure(res, b.lat, b.lon, i, j, title)
    st.pyplot(fig)
    plt.close(fig)

    # plain-language summary of the top positive drivers
    t = res["table"]
    lines = []
    for r in t[t["contribution"] > 0].head(3).itertuples():
        vi = res["variables"].index(r.variable)
        bi, bj = np.unravel_index(np.argmax(res["attr"][vi]), res["attr"][vi].shape)
        where = "in the warning box" if (bi, bj) == (i, j) else f"over {R.describe_box(bi, bj, b.lat, b.lon)['region']}"
        lines.append(f"- **{r.name}** {where}: {_anomaly_text(r.variable, res['x'][vi, bi, bj], res['normal'][vi, bi, bj])} "
                     f"→ **{r.contribution * 100:+.1f}** points")
    st.markdown("**Main drivers** (strongest box of each variable):\n" + "\n".join(lines))
    rs = ring_shares(res["map"], i, j)
    st.caption(f"Share of the evidence: {rs['target box']:.0%} from the warning box itself, {rs['neighbours']:.0%} from its "
               f"8 neighbours, {rs['further']:.0%} from further away (large-scale patterns). Completeness check: the "
               f"contributions add up to within {abs(res['gap']) * 100:.1f} points of the probability change.")
    g = group_table(t)
    g["contribution"] = (g["contribution"] * 100).round(1)
    g["occlusion_drop"] = (g["occlusion_drop"] * 100).round(1)
    st.dataframe(g.rename(columns={"group": "variable group", "contribution": "Integrated Gradients (points)",
                                   "occlusion_drop": "occlusion drop (points)"}), hide_index=True, use_container_width=True)
    st.caption("Test-period summary over many hits (which variables usually drive each hazard): "
               "docs/mtech/results/explain/, made by scripts/mtech/explain_hits.py.")
