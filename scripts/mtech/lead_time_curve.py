"""Hazard skill as a function of lead time (1-7 days): ClimaX vs logistic regression vs climatology vs persistence.

The three multi-layer-physics encoders stay frozen (lead-time token 72 h, as fine-tuned); their tokens describe the
state at issue time. For every lead L, new hazard heads (3 seeds per encoder) and a new per-cell logistic regression
are trained on 1979-2010 for the hazard on day D+L, the alert threshold is chosen on 2011-2014, and everything is
scored on 2015-2018, exactly like the 3-day experiment (run_hazard_experiment.py). L = 3 reproduces the main result.

    python scripts/mtech/lead_time_curve.py                 (CPU; about 1-2 h, mostly the logistic baseline)

Outputs: docs/mtech/results/lead_time/{lead_time_scores.csv, lead_time_bootstrap.csv, run_meta.json},
docs/mtech/figures/lead_time_curve.png. Encoder features are cached in outputs/lead_time/features/.
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from climax_hazards import hazard_data as hd  # noqa: E402
from climax_hazards import hazard_model as hm  # noqa: E402
from climax_hazards import inspect_utils as iu  # noqa: E402

SPLITS = ("train", "val", "test")


def pooled_scores(prob, y, thr_prob_val, y_val):
    """Test PR-AUC / ROC-AUC / F1 with the threshold chosen on validation."""
    thr = hm.best_f1_threshold(thr_prob_val, y_val)
    s = hm.scores(prob, y, thr)
    return {k: s[k] for k in ("pr_auc", "roc_auc", "f1", "precision", "recall", "prevalence", "n")}


def encoder_features(name, path, Xn, variables, net_args, lead_token_h, cache_dir, T, log):
    """Frozen-encoder tokens per split, cached as float16 .npy."""
    feats, todo = {}, []
    for s in SPLITS:
        f = os.path.join(cache_dir, f"{name}_{s}_{len(T[s])}_lt{lead_token_h}.npy")
        if os.path.exists(f):
            feats[s] = np.load(f)
        else:
            todo.append((s, f))
    if todo:
        from climax.arch import ClimaX

        net = ClimaX(**net_args)
        ck = iu.load_checkpoint(path)
        net.load_state_dict({k[4:]: v for k, v in ck["state_dict"].items() if k.startswith("net.")}, strict=True)
        del ck
        for s, f in todo:
            t0 = time.time()
            feats[s] = hm.extract_features(net, Xn[s], variables, lead_token_h, "cpu", batch_size=64)
            os.makedirs(cache_dir, exist_ok=True)
            np.save(f, feats[s])
            log(f"  {name} {s}: features {feats[s].shape} in {time.time() - t0:.0f} s")
        del net
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="regional_climax_dataset_6x6_corrected")
    ap.add_argument("--imd_dir", default="raw_imd_rainfall/rain")
    ap.add_argument("--config", default="configs/regional_india.yaml")
    ap.add_argument("--encoder", action="append", default=[], help="name=path (default: the 3 multi-layer encoders)")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3, 5, 7], help="days")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no_logistic", action="store_true")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--cache", default="outputs/lead_time/features")
    ap.add_argument("--out", default="docs/mtech/results/lead_time")
    ap.add_argument("--fig", default="docs/mtech/figures")
    ap.add_argument("--max_samples", type=int, default=None, help="per split, smoke tests only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("lead_time").info
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    encoders = dict(e.split("=", 1) for e in a.encoder) or {
        f"A_multi_s{k}": f"outputs/kaggle_v3/stageA/A_multi_s{k}/best_encoder.ckpt" for k in range(3)}
    cfg = yaml.safe_load(open(a.config))
    variables = list(cfg["data"]["variables"])
    net_args = dict(cfg["model"]["net"]["init_args"])
    lead_token_h = cfg["data"]["predict_range"] * cfg["data"]["hrs_each_step"]          # 72 h, as fine-tuned

    log("labels ...")
    labelsets = hd.build_labelsets(a.data_dir, a.imd_dir if os.path.isdir(a.imd_dir) else None)
    hazards = list(labelsets)
    T, X = {}, {}
    for s in SPLITS:
        T[s], X[s] = hd.load_inputs(a.data_dir, s, variables, (0,))
        if a.max_samples:
            idx = np.linspace(0, len(T[s]) - 1, min(a.max_samples, len(T[s]))).astype(int)
            T[s], X[s] = T[s][idx], X[s][idx]
    m, sd = dict(np.load(os.path.join(a.data_dir, "normalize_mean.npz"))), dict(np.load(os.path.join(a.data_dir, "normalize_std.npz")))
    mu = np.concatenate([m[v] for v in variables])[None, :, None, None].astype(np.float32)
    sg = np.concatenate([sd[v] for v in variables])[None, :, None, None].astype(np.float32)
    Xn = {s: ((X[s] - mu) / sg).astype(np.float32) for s in SPLITS}
    log(f"samples: { {s: len(T[s]) for s in SPLITS} }, hazards {hazards}")

    feats = {n: encoder_features(n, p, Xn, variables, net_args, lead_token_h, a.cache, T, log) for n, p in encoders.items()}

    rows, boot = [], []
    for L in a.leads:
        t0 = time.time()
        Y = {s: hd.aligned_targets(labelsets, s, T[s], 24 * L) for s in SPLITS}
        probs = {"climatology": {s: hd.climatology_probs(labelsets, s, T[s], 24 * L) for s in ("val", "test")},
                 "persistence": {s: hd.persistence_probs(labelsets, s, T[s]) for s in ("val", "test")}}
        enc_probs = []
        for n in encoders:
            seed_p = []
            for seed in a.seeds:
                heads, _ = hm.train_heads(feats[n]["train"], Y["train"], feats[n]["val"], Y["val"], hazards,
                                          net_args["img_size"], net_args["patch_size"], seed=seed, epochs=a.epochs, log=None)
                seed_p.append({s: hm.predict(heads, feats[n][s]) for s in ("val", "test")})
            p = {s: np.mean([sp[s] for sp in seed_p], 0) for s in ("val", "test")}
            enc_probs.append(p)
            for k, h in enumerate(hazards):                       # per-encoder scores, for the spread over encoders
                rows.append({"lead_days": L, "source": n, "hazard": h,
                             **pooled_scores(p["test"][:, k], Y["test"][:, k], p["val"][:, k], Y["val"][:, k])})
        probs["ClimaX"] = {s: np.mean([p[s] for p in enc_probs], 0) for s in ("val", "test")}
        if not a.no_logistic:
            probs["logistic"] = hm.logistic_baseline(Xn["train"], Y["train"], Xn["val"], Y["val"], {"test": Xn["test"]}, log=None)
        for src, p in probs.items():
            for k, h in enumerate(hazards):
                rows.append({"lead_days": L, "source": src, "hazard": h,
                             **pooled_scores(p["test"][:, k], Y["test"][:, k], p["val"][:, k], Y["val"][:, k])})
        for ref in [r for r in ("logistic", "climatology", "persistence") if r in probs]:
            for k, h in enumerate(hazards):
                r = hm.paired_block_bootstrap(probs["ClimaX"]["test"][:, k], probs[ref]["test"][:, k], Y["test"][:, k], n_boot=a.n_boot)
                boot.append({"lead_days": L, "a": "ClimaX", "b": ref, "hazard": h, **r})
        res = pd.DataFrame([r for r in rows if r["lead_days"] == L and not r["source"].startswith("A_")])
        log(f"lead {L} d done in {time.time() - t0:.0f} s\n" + res.pivot(index="hazard", columns="source", values="pr_auc").round(3).to_string())
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "lead_time_scores.csv"), index=False)     # save as we go
        pd.DataFrame(boot).to_csv(os.path.join(a.out, "lead_time_bootstrap.csv"), index=False)

    json.dump({"encoders": encoders, "leads_days": a.leads, "head_seeds": a.seeds, "lead_token_hours": lead_token_h,
               "hazards": hazards, "n_samples": {s: int(len(T[s])) for s in SPLITS}, "logistic": not a.no_logistic,
               "elapsed_min": round((time.time() - t_start) / 60, 1),
               "note": "encoders frozen; heads, logistic, thresholds refit per lead on train/val; scores on test 2015-2018"},
              open(os.path.join(a.out, "run_meta.json"), "w"), indent=1)
    plot(pd.DataFrame(rows), pd.DataFrame(boot), hazards, os.path.join(a.fig, "lead_time_curve.png"))
    log(f"done in {(time.time() - t_start) / 60:.1f} min")


def plot(df, bt, hazards, path):
    from climax_hazards.viz import C_CAL, C_CLIMAX, C_LOGISTIC, C_REF, GRID, NICE, apply_style, plt

    apply_style()
    style = {"ClimaX": (C_CLIMAX, "o", "-"), "logistic": (C_LOGISTIC, "s", "-"),
             "climatology": (C_REF, "", "--"), "persistence": (C_CAL, "^", ":")}
    fig, axes = plt.subplots(1, len(hazards), figsize=(4.3 * len(hazards), 3.6), constrained_layout=True)
    for ax, h in zip(np.atleast_1d(axes), hazards):
        d = df[df["hazard"] == h]
        for src, (c, mk, ls) in style.items():
            s = d[d["source"] == src].sort_values("lead_days")
            if len(s):
                ax.plot(s["lead_days"], s["pr_auc"], ls, marker=mk or None, color=c, label=src, lw=1.8, ms=5)
        enc = d[d["source"].str.startswith("A_")].groupby("lead_days")["pr_auc"].agg(["min", "max"])
        if len(enc):
            ax.fill_between(enc.index, enc["min"], enc["max"], color=C_CLIMAX, alpha=0.15, lw=0, label="range over encoders")
        if len(bt):                                       # mark leads where ClimaX beats logistic significantly
            sig = bt[(bt["hazard"] == h) & (bt["b"] == "logistic")]
            cl = d[d["source"] == "ClimaX"].set_index("lead_days")["pr_auc"]
            for r in sig.itertuples():
                if r.ci_low > 0 and r.lead_days in cl.index:
                    ax.annotate("*", (r.lead_days, cl[r.lead_days]), textcoords="offset points", xytext=(0, 5),
                                ha="center", color=C_CLIMAX, fontsize=12, fontweight="bold")
        ax.set_title(NICE[h])
        ax.set_xlabel("lead time (days)")
        ax.set_ylabel("test PR-AUC (2015-2018)")
        ax.set_xticks(sorted(d["lead_days"].unique()))
        ax.grid(color=GRID, lw=0.6)
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Hazard skill vs lead time (* = ClimaX significantly better than logistic regression, paired 7-day block bootstrap)",
                 fontsize=9, fontweight="bold")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
