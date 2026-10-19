"""Lab-matched figure rows (full-width) from aggregate tidy tables.

Primed panel letters a′… . Report 1 palette. Writes PDF+PNG under
``outputs/report1_revision/figures/matched_arm/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MM = 1 / 25.4
W_FULL = 180 * MM
INK, INK2 = "#0b0b0b", "#52514e"
EDGE = {"pca": "#1f5fae", "dm": "#c24e1e", "lds": "#0e7a54", "raw": "#6e6c66",
        "raw_lag": "#8f8d87", "gpfa": "#7a5ea7"}
TINT = {"pca": "#e3eefb", "dm": "#fde6dc", "lds": "#dcf4eb"}

REPO = Path(__file__).resolve().parents[2]
AGG = REPO / "outputs" / "report1_revision" / "aggregates"
OUT = REPO / "outputs" / "report1_revision" / "figures" / "matched_arm"
K_NOTE = "k = 10 subsamples · median over k per session · n = 10 sessions"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", pad_inches=0.02, bbox_inches="tight")
    plt.close(fig)
    return OUT / f"{name}.pdf"


def fig2_validity_matched() -> Path:
    """a′ A13 pass grid by method × session; b′ pass counts."""
    # rebuild from per-k unit_complete a13 via aggregates errors
    err = pd.read_csv(AGG / "data_errors_per_k.csv")
    # session × method: fraction of k with a13 PASS
    err["pass"] = err["a13_status"].eq("PASS").astype(float)
    g = err.groupby(["unit", "rep"], as_index=False)["pass"].mean()
    methods = ["raw", "raw_lag", "pca", "dm", "lds", "gpfa"]
    units = sorted(g["unit"].unique())
    # anonymise
    labels = [f"S{i+1:02d}" for i in range(len(units))]
    umap = dict(zip(units, labels))
    mat = np.full((len(units), len(methods)), np.nan)
    for i, u in enumerate(units):
        for j, m in enumerate(methods):
            sub = g[(g.unit == u) & (g.rep == m)]
            if len(sub):
                mat[i, j] = float(sub["pass"].iloc[0])

    fig = plt.figure(figsize=(W_FULL, 70 * MM))
    fig.text(0.01, 0.96, "Lab-matched arm", fontsize=8, fontweight="bold", va="top")
    fig.text(0.01, 0.90, K_NOTE, fontsize=6, color=INK2, va="top")
    ax = fig.add_axes([0.08, 0.18, 0.55, 0.65])
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(methods)), methods, fontsize=6)
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    ax.set_title("a′  A13 pass fraction over k (position)", loc="left", fontsize=8, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax2 = fig.add_axes([0.72, 0.18, 0.25, 0.65])
    means = np.nanmean(mat, axis=0)
    colors = [EDGE.get(m, "#6e6c66") for m in methods]
    ax2.barh(range(len(methods)), means[::-1], color=colors[::-1])
    ax2.set_yticks(range(len(methods)), methods[::-1], fontsize=6)
    ax2.set_xlim(0, 1.05)
    ax2.set_xlabel("mean pass fraction")
    ax2.set_title("b′  Across sessions", loc="left", fontsize=8, fontweight="bold")
    return _save(fig, "Fig2_validity_matched")


def fig3_quadrant_matched() -> Path:
    err = pd.read_csv(AGG / "data_errors.csv")
    signs = pd.read_csv(AGG / "data_contrast_signs.csv")
    methods = ["raw", "raw_lag", "pca", "dm", "lds", "gpfa"]
    fig = plt.figure(figsize=(W_FULL, 85 * MM))
    fig.text(0.01, 0.97, "Lab-matched arm — position", fontsize=8, fontweight="bold", va="top")
    fig.text(0.01, 0.92, K_NOTE, fontsize=6, color=INK2, va="top")
    for col_i, (dec, title) in enumerate((("ridge", "a′  Ridge"), ("knn", "b′  kNN"))):
        ax = fig.add_axes([0.07 + col_i * 0.32, 0.38, 0.28, 0.48])
        for ui, u in enumerate(sorted(err.unit.unique())):
            ys = []
            for m in methods:
                sub = err[(err.unit == u) & (err.rep == m)]
                ys.append(float(sub[dec].iloc[0]) if len(sub) else np.nan)
            ax.plot(range(len(methods)), ys, color="#b0aea8", lw=0.6, alpha=0.7)
            ax.scatter(range(len(methods)), ys, s=10, color="#b0aea8", zorder=2)
        means = [err[err.rep == m][dec].mean() for m in methods]
        ax.bar(range(len(methods)), means, color=[EDGE.get(m, "#888") for m in methods], alpha=0.35, zorder=1)
        ax.set_xticks(range(len(methods)), methods, fontsize=6, rotation=30)
        ax.set_ylabel("median error (cm)")
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
    ax = fig.add_axes([0.70, 0.18, 0.28, 0.68])
    s = signs[signs.decoder == "ridge"].copy()
    y = np.arange(len(s))
    ax.barh(y, s["mean_delta_session"], xerr=s["sd_delta_session"], color="#6e6c66", alpha=0.8)
    ax.axvline(0, color=INK, lw=0.6)
    labels = [f"{r.contrast} ({int(r.n_neg_sessions)}/{int(r.n_sessions)}; an {int(r.n_neg_animals)}/{int(r.n_animals)})"
              for r in s.itertuples()]
    ax.set_yticks(y, labels, fontsize=5.5)
    ax.set_xlabel("Δ cm (Ridge)")
    ax.set_title("c′  Five contrasts (session / animal signs)", loc="left", fontsize=7.5, fontweight="bold")
    return _save(fig, "Fig3_quadrant_answer_matched")


def fig4_mechanism_matched() -> Path:
    """Sorted-only: readout gain and history vs dynamics."""
    err = pd.read_csv(AGG / "data_errors.csv")
    signs = pd.read_csv(AGG / "data_contrast_signs.csv")
    fig = plt.figure(figsize=(W_FULL, 70 * MM))
    fig.text(0.01, 0.96, "Lab-matched arm — mechanism (sorted)", fontsize=8, fontweight="bold", va="top")
    fig.text(0.01, 0.90, K_NOTE + " · sorted only", fontsize=6, color=INK2, va="top")
    ax = fig.add_axes([0.08, 0.18, 0.40, 0.65])
    for m in ("pca", "dm", "lds"):
        sub = err[err.rep == m]
        ax.scatter(sub["ridge"], sub["knn"], s=28, c=EDGE[m], label=m.upper(), alpha=0.85)
    lim = [0, max(err["ridge"].max(), err["knn"].max()) * 1.05]
    ax.plot(lim, lim, ls="--", color="#aaa", lw=0.7)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Ridge cm"); ax.set_ylabel("kNN cm")
    ax.legend(fontsize=6, frameon=False)
    ax.set_title("a′  kNN vs Ridge", loc="left", fontsize=8, fontweight="bold")
    ax2 = fig.add_axes([0.58, 0.18, 0.38, 0.65])
    s = signs[signs.contrast.isin(["lds_minus_raw_lag", "raw_lag_minus_raw", "lds_minus_pca"])]
    for i, (dec, off) in enumerate((("ridge", -0.15), ("knn", 0.15))):
        ss = s[s.decoder == dec]
        y = np.arange(len(ss)) + off
        ax2.barh(y, ss["mean_delta_session"], height=0.28,
                 color="#6e6c66" if dec == "ridge" else "#b0aea8",
                 label=dec)
    ax2.axvline(0, color=INK, lw=0.6)
    labs = s[s.decoder == "ridge"]["contrast"].tolist()
    ax2.set_yticks(range(len(labs)), labs, fontsize=6)
    ax2.legend(fontsize=6, frameon=False)
    ax2.set_title("b′  History / dynamics contrasts", loc="left", fontsize=8, fontweight="bold")
    return _save(fig, "Fig4_mechanism_matched")


def fig5_deployability_matched() -> Path:
    """Selected d and causal vs offline from aggregates + posthoc if present."""
    err = pd.read_csv(AGG / "data_errors.csv")
    fig = plt.figure(figsize=(W_FULL, 65 * MM))
    fig.text(0.01, 0.96, "Lab-matched arm — deployability", fontsize=8, fontweight="bold", va="top")
    fig.text(0.01, 0.90, K_NOTE, fontsize=6, color=INK2, va="top")
    ax = fig.add_axes([0.08, 0.2, 0.40, 0.60])
    methods = ["pca", "dm", "lds", "gpfa"]
    for i, m in enumerate(methods):
        ds = err[err.rep == m]["d"].dropna().values
        ax.scatter(np.full_like(ds, i, dtype=float) + np.random.default_rng(0).uniform(-0.1, 0.1, len(ds)),
                   ds, s=22, c=EDGE[m], alpha=0.85)
    ax.set_xticks(range(len(methods)), methods)
    ax.set_ylabel("selected d")
    ax.set_title("a′  Selected latent d", loc="left", fontsize=8, fontweight="bold")
    ax2 = fig.add_axes([0.58, 0.2, 0.38, 0.60])
    # LDS vs GPFA ridge
    wide = err.pivot(index="unit", columns="rep", values="ridge")
    if "lds" in wide.columns and "gpfa" in wide.columns:
        delta = (wide["lds"] - wide["gpfa"]).values
        ax2.bar([0], [np.mean(delta)], yerr=[np.std(delta, ddof=1)], color=EDGE["lds"], alpha=0.7)
        ax2.scatter(np.zeros(len(delta)), delta, color=INK, s=16, zorder=3)
    ax2.axhline(0, color=INK, lw=0.6)
    ax2.set_xticks([0], ["LDS − GPFA\n(Ridge)"])
    ax2.set_ylabel("Δ cm")
    ax2.set_title("b′  Causal LDS vs offline GPFA", loc="left", fontsize=8, fontweight="bold")
    return _save(fig, "Fig5_deployability_matched")


def fig6_beyond_matched() -> Path:
    sec = pd.read_csv(AGG / "data_secondary.csv")
    # 1=chance scale = normalized_error
    targets = [
        "distance_to_wall", "speed", "acceleration",
        "head_direction", "movement_state", "wall_distance_bin",
    ]
    methods = ["pca", "dm", "lds"]
    fig = plt.figure(figsize=(W_FULL, 80 * MM))
    fig.text(0.01, 0.97, "Lab-matched arm — beyond position (§10)", fontsize=8, fontweight="bold", va="top")
    fig.text(0.01, 0.91, K_NOTE + " · 1 = chance (normalized_error)", fontsize=6, color=INK2, va="top")
    ax = fig.add_axes([0.08, 0.15, 0.88, 0.68])
    x = np.arange(len(targets))
    width = 0.25
    for i, m in enumerate(methods):
        means, sds = [], []
        for t in targets:
            sub = sec[(sec.rep == m) & (sec.target == t) & (sec.decoder == "ridge")]
            means.append(float(sub["normalized_error"].mean()) if len(sub) else np.nan)
            sds.append(float(sub["normalized_error"].std(ddof=1)) if len(sub) > 1 else 0.0)
        ax.bar(x + (i - 1) * width, means, width, yerr=sds, label=m.upper(),
               color=EDGE[m], alpha=0.85, error_kw=dict(lw=0.6, capsize=2))
    ax.axhline(1.0, color=INK, lw=0.7, ls="--")
    ax.set_xticks(x, [t.replace("_", "\n") for t in targets], fontsize=6)
    ax.set_ylabel("normalized error (1 = chance)")
    ax.legend(fontsize=6, frameon=False, ncol=3)
    ax.set_title("a′  Direct decode on 1=chance scale (Ridge)", loc="left", fontsize=8, fontweight="bold")
    return _save(fig, "Fig6_beyond_position_matched")


def fig8_trajectories_matched() -> Path:
    """Example traces: pick session nearest median LDS−PCA; first 60 s."""
    from matplotlib.collections import LineCollection

    err = pd.read_csv(AGG / "data_errors.csv")
    wide = err.pivot(index="unit", columns="rep", values="ridge")
    if "lds" not in wide.columns or "pca" not in wide.columns:
        fig = plt.figure(figsize=(W_FULL, 40 * MM))
        fig.text(0.5, 0.5, "matched trajectories unavailable", ha="center")
        return _save(fig, "Fig8_trajectories_matched")
    delta = wide["lds"] - wide["pca"]
    target = float(delta.median())
    sess = (delta - target).abs().idxmin()
    # find k whose delta closest among that session — use k=0 for determinism
    root = REPO / "outputs" / "report1_revision" / "matched_sim" / sess / "subsample_00"
    arr = np.load(root / "figure_contract" / "arrays.npz")
    preds = np.load(root / "figure_contract" / "predictions.npz")
    mask = np.asarray(arr["eval_mask"], dtype=bool)
    y = np.asarray(arr["y_true"] if "y_true" in arr.files else arr["y"], dtype=float)
    if y.shape[0] == len(mask):
        y = y[mask]
    times = np.asarray(arr["decode_times"], dtype=float)
    if times.shape[0] == len(mask):
        times = times[mask]
    t0 = times[0]
    sel = times <= t0 + 60.0
    fig = plt.figure(figsize=(W_FULL, 90 * MM))
    fig.text(0.01, 0.97, "Lab-matched arm — trajectories", fontsize=8, fontweight="bold", va="top")
    fig.text(
        0.01, 0.91,
        f"{K_NOTE} · example = session with LDS−PCA nearest median · first 60 s test · k=00",
        fontsize=6, color=INK2, va="top",
    )
    for j, m in enumerate(("pca", "dm", "lds")):
        ax = fig.add_axes([0.07 + j * 0.31, 0.45, 0.28, 0.40])
        key = f"pred_{m}_ridge"
        yhat = np.asarray(preds[key], dtype=float)
        if yhat.shape[0] == len(mask):
            yhat = yhat[mask]
        ax.plot(y[sel, 0], y[sel, 1], color="k", lw=0.7)
        ax.scatter(yhat[sel, 0], yhat[sel, 1], s=2, c=EDGE[m], alpha=0.35)
        ax.set_aspect("equal")
        ax.set_title(f"{chr(ord('a')+j)}′  {m.upper()} Ridge", loc="left", fontsize=7.5, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.28])
    for m in ("pca", "dm", "lds"):
        yhat = np.asarray(preds[f"pred_{m}_ridge"], dtype=float)
        if yhat.shape[0] == len(mask):
            yhat = yhat[mask]
        err_t = np.sqrt(((yhat - y) ** 2).sum(axis=1))
        ax.plot(times[sel] - t0, err_t[sel], color=EDGE[m], lw=0.8, label=m.upper())
    ax.set_xlabel("time in window (s)")
    ax.set_ylabel("error (cm)")
    ax.legend(fontsize=6, frameon=False, ncol=3)
    ax.set_title("d′  Euclidean error", loc="left", fontsize=7.5, fontweight="bold")
    return _save(fig, "Fig8_trajectories_matched")


def build_all() -> dict[str, Path]:
    return {
        "Fig2": fig2_validity_matched(),
        "Fig3": fig3_quadrant_matched(),
        "Fig4": fig4_mechanism_matched(),
        "Fig5": fig5_deployability_matched(),
        "Fig6": fig6_beyond_matched(),
        "Fig8": fig8_trajectories_matched(),
    }


if __name__ == "__main__":
    for k, p in build_all().items():
        print(k, p)
