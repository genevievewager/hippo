"""Lab-matched figure rows in Report 1 N=5 visual language.

Per-session dots + grey joins + coloured mean bar; contrasts with human
names, ridge filled / kNN open, session and animal sign counts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

MM = 1 / 25.4
W_FULL = 180 * MM
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8f8d87", "#d6d4ce"
FAILC = "#b42318"
REPS = ["raw", "raw_lag", "pca", "dm", "lds", "gpfa"]
SHORT = {
    "raw": "Raw", "raw_lag": "Raw+hist", "pca": "PCA", "dm": "DM",
    "lds": "LDS", "gpfa": "GPFA†",
}
COL = {
    "raw": "#52514e", "raw_lag": "#a3a19b", "pca": "#2a78d6", "dm": "#eb6834",
    "lds": "#1baf7a", "gpfa": "#c4c2bb",
}
EDGE = {
    "raw": "#3a3936", "raw_lag": "#6e6c66", "pca": "#1f5fae", "dm": "#c24e1e",
    "lds": "#0e7a54", "gpfa": "#6e6c66",
}
MRK = {
    "raw": "o", "raw_lag": "s", "pca": "o", "dm": "D", "lds": "^", "gpfa": "P",
}
CONTRASTS = [
    ("dm", "pca", "Nonlinear vs linear (static)", "DM − PCA"),
    ("lds", "pca", "Dynamic vs static (linear)", "LDS − PCA"),
    ("raw_lag", "raw", "History alone", "Raw+hist − Raw"),
    ("lds", "raw_lag", "Dynamics beyond history", "LDS − Raw+hist"),
    ("pca", "raw", "Linear reduction", "PCA − Raw"),
]
TGT_SHORT = {
    "distance_to_wall": "Wall dist.",
    "wall_distance_bin": "Wall bin",
    "speed": "Speed",
    "acceleration": "Accel.",
    "head_direction": "HD (mov. dir.)",
    "movement_state": "Move state",
}

REPO = Path(__file__).resolve().parents[2]
AGG = REPO / "outputs" / "report1_revision" / "aggregates"
MATCHED = REPO / "outputs" / "report1_revision" / "matched_sim"
OUT = REPO / "outputs" / "report1_revision" / "figures" / "matched_arm"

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
        fig.savefig(OUT / f"{name}.{ext}", pad_inches=0.01, bbox_inches="tight")
    plt.close(fig)
    return OUT / f"{name}.pdf"


def _head(ax, letter: str, title: str, *, y: float = 1.02) -> None:
    ax.text(
        -0.02, y, letter, transform=ax.transAxes, fontsize=9,
        fontweight="bold", va="bottom", ha="left", clip_on=False,
    )
    ax.text(
        0.06, y, title, transform=ax.transAxes, fontsize=7,
        fontweight="bold", va="bottom", ha="left", clip_on=False,
    )


def _anon_map(units: list[str]) -> dict[str, str]:
    return {u: f"S{i+1:02d}" for i, u in enumerate(sorted(units))}


def _slope_panel(ax, err: pd.DataFrame, dec: str, ylab: bool = True) -> None:
    units = sorted(err.unit.unique())
    xs = np.arange(len(REPS))
    floors = err.drop_duplicates("unit")["floor_median"]
    ax.axhspan(floors.min(), floors.max(), color="#efeeea", lw=0, zorder=0)
    ax.axvspan(1.5, 4.5, ymax=0.78, color="#f7f6f3", zorder=0, lw=0)
    for u in units:
        ys = [
            float(err[(err.unit == u) & (err.rep == m)][dec].iloc[0])
            if len(err[(err.unit == u) & (err.rep == m)]) else np.nan
            for m in REPS
        ]
        ax.plot(xs, ys, color="#d6d4ce", lw=0.7, zorder=1)
        for j, m in enumerate(REPS):
            ax.scatter(
                [j], [ys[j]], s=14, marker=MRK[m],
                facecolor=COL[m] if m != "gpfa" else "white",
                edgecolor=EDGE[m], lw=0.6, zorder=3,
            )
    means = [err[err.rep == m][dec].mean() for m in REPS]
    for j, m in enumerate(REPS):
        ax.plot(
            [j - 0.28, j + 0.28], [means[j], means[j]],
            color=EDGE[m], lw=1.6, zorder=4,
        )
    ax.set_xticks(xs, [SHORT[m] for m in REPS], fontsize=6)
    ax.set_ylim(0, max(58, float(err[dec].max()) * 1.05))
    if ylab:
        ax.set_ylabel("Median error (cm)")
    ax.text(
        len(REPS) - 0.4, floors.max() + 0.8, "chance",
        fontsize=5.5, color=INK2, ha="right",
    )


def _contrast_panel(ax, err: pd.DataFrame, signs: pd.DataFrame) -> None:
    n = len(CONTRASTS)
    for i, (a, b, lab, sh) in enumerate(CONTRASTS):
        y = n - 1 - i
        for dec, dy, filled in (("ridge", 0.17, True), ("knn", -0.17, False)):
            wide = err.pivot(index="unit", columns="rep", values=dec)
            v = (wide[a] - wide[b]).values
            ax.scatter(
                v, np.full(len(v), y + dy), s=10, marker=MRK[a],
                facecolor=COL[a] if filled else "white",
                edgecolor=EDGE[a], lw=0.55, zorder=3,
            )
            ax.plot(
                [v.mean()] * 2, [y + dy - 0.13, y + dy + 0.13],
                color=INK, lw=1.2, zorder=4,
            )
            row = signs[(signs.decoder == dec) & (signs.contrast == f"{a}_minus_{b}")]
            if len(row):
                ns = int(row.iloc[0]["n_neg_sessions"])
                na = int(row.iloc[0]["n_neg_animals"])
                ax.text(
                    1.02, (y + dy + 0.55) / n,
                    f"{ns}/10 · {na}/6", transform=ax.transAxes,
                    va="center", fontsize=5.5,
                    color=INK if ns in (0, 10) else MUTED,
                    fontweight="bold" if ns in (0, 10) else None,
                )
        if i < n - 1:
            ax.axhline(y - 0.5, color=GRID, lw=0.5)
    ax.set_yticks(
        np.arange(n)[::-1],
        [f"{lab}\n{sh}" for _, _, lab, sh in CONTRASTS],
        fontsize=5.5,
    )
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlim(-32, 12)
    ax.set_ylim(-0.6, n - 0.4)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Paired difference (cm)\n← first term lower error")
    ax.text(
        1.02, 1.04, "sess · anim", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=5, color=INK2,
    )
    hs = [
        Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2, ms=3.3, label="Ridge"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=3.3, label="kNN"),
    ]
    ax.legend(handles=hs, loc="lower left", fontsize=5.5, frameon=False)


def fig2_validity_matched() -> Path:
    errk = pd.read_csv(AGG / "data_errors_per_k.csv")
    errk["pass"] = errk["a13_status"].eq("PASS").astype(float)
    g = errk.groupby(["unit", "rep"], as_index=False)["pass"].mean()
    units = sorted(g.unit.unique())
    labels = [f"S{i+1:02d}" for i in range(len(units))]
    mat = np.full((len(units), len(REPS)), np.nan)
    for i, u in enumerate(units):
        for j, m in enumerate(REPS):
            sub = g[(g.unit == u) & (g.rep == m)]
            if len(sub):
                mat[i, j] = float(sub["pass"].iloc[0])

    # Mark unit-level fails (any k FAIL) with ×
    fails = []
    for uc in MATCHED.glob("*/subsample_*/unit_complete.json"):
        d = __import__("json").loads(uc.read_text())
        a13 = d.get("a13") or {}
        for m, st in a13.items():
            if st != "PASS":
                fails.append((d["session"], int(d["k"]), m))

    fig = plt.figure(figsize=(W_FULL, 72 * MM))
    ax = fig.add_axes([0.08, 0.16, 0.52, 0.70])
    _head(ax, "a′", "A13 null at chance (position)")
    ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(REPS)), [SHORT[m] for m in REPS], fontsize=6)
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    # mark failing cells: session median < 1
    umap = {u: i for i, u in enumerate(units)}
    mmap = {m: j for j, m in enumerate(REPS)}
    marked = set()
    for sess, _k, m in fails:
        if sess in umap and m in mmap:
            key = (umap[sess], mmap[m])
            if key in marked:
                continue
            marked.add(key)
            ax.scatter(
                [key[1]], [key[0]], marker="x", s=40, c=FAILC, lw=1.2, zorder=5,
            )
    ax.text(
        0.0, -0.12,
        f"× = {len(set((s, m) for s, _, m in fails))} method×session cells with ≥1 FAIL k "
        f"({len(fails)} unit-cells: GPFA×2, LDS×1)",
        transform=ax.transAxes, fontsize=5.5, color=FAILC, va="top",
    )

    ax2 = fig.add_axes([0.68, 0.16, 0.28, 0.70])
    _head(ax2, "b′", "Secondary A13 (when complete)")
    sec_path = AGG / "data_secondary.csv"
    if sec_path.is_file():
        sec = pd.read_csv(sec_path)
        if "a13_status" in sec.columns and sec["a13_status"].notna().any():
            # unit passes if all methods PASS for that target (ridge rows)
            sub = sec[(sec.decoder == "ridge") & (~sec.rep.str.endswith("_derived"))]
            rows = []
            for tgt in TGT_SHORT:
                g2 = sub[sub.target == tgt]
                if g2.empty or g2.a13_status.isna().all():
                    rows.append((TGT_SHORT[tgt], 0))
                    continue
                # per unit: all reps PASS
                n_pass = 0
                for u, gu in g2.groupby("unit"):
                    if (gu.a13_status == "PASS").all():
                        n_pass += 1
                rows.append((TGT_SHORT[tgt], n_pass))
            ys = np.arange(len(rows))
            ax2.barh(ys, [r[1] for r in rows], color="#1baf7a", height=0.65)
            ax2.set_yticks(ys, [r[0] for r in rows], fontsize=6)
            ax2.set_xlim(0, 10.5)
            ax2.set_xlabel("sessions PASS / 10")
            for y, (_, v) in zip(ys, rows):
                ax2.text(v + 0.15, y, f"{v}/10", va="center", fontsize=6)
        else:
            ax2.text(
                0.5, 0.5, "Secondary A13 running\n(tmux r1a13sec)",
                transform=ax2.transAxes, ha="center", va="center",
                fontsize=8, color=INK2,
            )
            ax2.set_axis_off()
    return _save(fig, "Fig2_validity_matched")


def fig3_quadrant_matched() -> Path:
    err = pd.read_csv(AGG / "data_errors.csv")
    signs = pd.read_csv(AGG / "data_contrast_signs.csv")
    fig = plt.figure(figsize=(W_FULL, 78 * MM))
    a = fig.add_axes([0.06, 0.16, 0.24, 0.68])
    _head(a, "a′", "Ridge readout")
    _slope_panel(a, err, "ridge")
    b = fig.add_axes([0.34, 0.16, 0.24, 0.68], sharey=a)
    _head(b, "b′", "kNN readout")
    _slope_panel(b, err, "knn", ylab=False)
    plt.setp(b.get_yticklabels(), visible=False)
    c = fig.add_axes([0.68, 0.16, 0.28, 0.68])
    _head(c, "c′", "Paired contrasts")
    _contrast_panel(c, err, signs)
    return _save(fig, "Fig3_quadrant_answer_matched")


def fig4_mechanism_matched() -> Path:
    err = pd.read_csv(AGG / "data_errors.csv")
    signs = pd.read_csv(AGG / "data_contrast_signs.csv")
    fig = plt.figure(figsize=(W_FULL, 72 * MM))
    # a′ ridge vs knn
    ax = fig.add_axes([0.07, 0.16, 0.28, 0.68])
    _head(ax, "a′", "Readout gain")
    ax.plot([0, 50], [0, 50], color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    for m in REPS:
        sub = err[err.rep == m]
        ax.scatter(
            sub.ridge, sub.knn, s=16, marker=MRK[m],
            facecolor=COL[m] if m != "gpfa" else "white",
            edgecolor=EDGE[m], lw=0.55, zorder=3,
        )
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 50)
    ax.set_aspect("equal")
    ax.set_xlabel("Ridge error (cm)")
    ax.set_ylabel("kNN error (cm)")

    # b′ history / dynamics contrasts as paired
    ax2 = fig.add_axes([0.45, 0.16, 0.48, 0.68])
    _head(ax2, "b′", "History and dynamics (sorted)")
    # reuse contrast subset
    sub_c = [
        c for c in CONTRASTS
        if c[0] in ("raw_lag", "lds") and c[1] in ("raw", "raw_lag", "pca")
    ]
    # plot raw_lag-raw and lds-raw_lag and lds-pca
    keep = {("raw_lag", "raw"), ("lds", "raw_lag"), ("lds", "pca"), ("dm", "pca")}
    cons = [c for c in CONTRASTS if (c[0], c[1]) in keep]
    n = len(cons)
    for i, (a, b, lab, sh) in enumerate(cons):
        y = n - 1 - i
        for dec, dy, filled in (("ridge", 0.17, True), ("knn", -0.17, False)):
            wide = err.pivot(index="unit", columns="rep", values=dec)
            v = (wide[a] - wide[b]).values
            ax2.scatter(
                v, np.full(len(v), y + dy), s=10, marker=MRK[a],
                facecolor=COL[a] if filled else "white",
                edgecolor=EDGE[a], lw=0.55, zorder=3,
            )
            ax2.plot([v.mean()] * 2, [y + dy - 0.12, y + dy + 0.12], color=INK, lw=1.2)
            row = signs[(signs.decoder == dec) & (signs.contrast == f"{a}_minus_{b}")]
            if len(row):
                ns, na = int(row.iloc[0].n_neg_sessions), int(row.iloc[0].n_neg_animals)
                ax2.text(
                    1.02, (y + dy + 0.55) / n, f"{ns}/10 · {na}/6",
                    transform=ax2.transAxes, va="center", fontsize=5.5,
                )
        if i < n - 1:
            ax2.axhline(y - 0.5, color=GRID, lw=0.5)
    ax2.set_yticks(np.arange(n)[::-1], [f"{lab}\n{sh}" for _, _, lab, sh in cons], fontsize=5.5)
    ax2.tick_params(axis="y", length=0)
    ax2.axvline(0, color=INK2, lw=0.6)
    ax2.spines["left"].set_visible(False)
    ax2.set_xlabel("Paired difference (cm)")
    return _save(fig, "Fig4_mechanism_matched")


def fig5_deployability_matched() -> Path:
    lat = pd.read_csv(AGG / "data_latency.csv")
    err = pd.read_csv(AGG / "data_errors.csv")
    fig = plt.figure(figsize=(W_FULL, 72 * MM))
    ax = fig.add_axes([0.10, 0.16, 0.40, 0.68])
    _head(ax, "a′", "Transform cost (batch mean ms / step)")
    for j, m in enumerate(REPS):
        sub = lat[lat.rep == m].sort_values("unit")
        yy = len(REPS) - 1 - j + np.linspace(-0.2, 0.2, len(sub))
        ax.scatter(
            sub.mean_ms, yy, s=12, marker=MRK[m],
            facecolor=COL[m] if m != "gpfa" else "white",
            edgecolor=EDGE[m], lw=0.55, zorder=3,
        )
        ax.plot(
            [sub.mean_ms.mean()] * 2,
            [len(REPS) - 1 - j - 0.28, len(REPS) - 1 - j + 0.28],
            color=INK, lw=1.2,
        )
    ax.axvline(50, color=FAILC, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(5e-5, 80)
    ax.set_yticks(range(len(REPS)), [SHORT[m] for m in REPS][::-1])
    ax.set_xlabel("Mean transform ms (offline batch; not replay p99)")

    ax2 = fig.add_axes([0.62, 0.16, 0.32, 0.68])
    _head(ax2, "b′", "Cost of causality (LDS vs GPFA)")
    for dec, xo in (("ridge", 0), ("knn", 1.6)):
        wide = err.pivot(index="unit", columns="rep", values=dec)
        for s in wide.index:
            ax2.plot(
                [xo, xo + 0.8], [wide.loc[s, "gpfa"], wide.loc[s, "lds"]],
                color="#d3d1cb", lw=0.6,
            )
        ax2.scatter(
            np.full(len(wide), xo), wide["gpfa"], s=12, marker="P",
            facecolor="white", edgecolor=EDGE["gpfa"], lw=0.55, zorder=3,
        )
        ax2.scatter(
            np.full(len(wide), xo + 0.8), wide["lds"], s=12, marker="^",
            facecolor=COL["lds"], edgecolor=EDGE["lds"], lw=0.55, zorder=3,
        )
    ax2.set_xticks([0.4, 2.0], ["Ridge", "kNN"])
    ax2.set_ylabel("Median error (cm)")
    ax2.text(0.0, -0.14, "open = GPFA†  filled = LDS", transform=ax2.transAxes, fontsize=5.5, color=INK2)
    return _save(fig, "Fig5_deployability_matched")


def fig6_beyond_matched() -> Path:
    """Full-page matched secondary figure (no N=5 row)."""
    sec = pd.read_csv(AGG / "data_secondary.csv")
    direct = sec[~sec.rep.str.endswith("_derived")].copy()
    derived = sec[sec.rep.str.endswith("_derived")].copy()
    targets = [
        "distance_to_wall", "wall_distance_bin", "speed",
        "acceleration", "head_direction", "movement_state",
    ]
    fig = plt.figure(figsize=(W_FULL, 210 * MM))

    # a′ all targets 1=chance
    ax = fig.add_axes([0.08, 0.72, 0.88, 0.22])
    _head(ax, "a′", "All §10 targets on 1 = chance (LDS; per-session dots)")
    xs = np.arange(len(targets))
    for dec, filled, dy in (("ridge", True, -0.12), ("knn", False, 0.12)):
        for j, tgt in enumerate(targets):
            sub = direct[
                (direct.target == tgt) & (direct.decoder == dec) & (direct.rep == "lds")
            ]
            v = sub.normalized_error.values
            ax.scatter(
                np.full(len(v), j) + dy + np.linspace(-0.08, 0.08, len(v)),
                v, s=10,
                facecolor=COL["lds"] if filled else "white",
                edgecolor=EDGE["lds"], lw=0.55, zorder=3,
            )
            ax.plot(
                [j + dy - 0.2, j + dy + 0.2], [np.nanmedian(v)] * 2,
                color=INK, lw=1.3, zorder=4,
            )
    ax.axhline(1.0, color=FAILC, lw=0.8)
    ax.set_xticks(xs, [TGT_SHORT[t] for t in targets], fontsize=6)
    ax.set_ylabel("Normalized error")
    ax.set_ylim(0, 1.6)
    ax.text(5.4, 1.05, "chance", color=FAILC, fontsize=5.5)
    hs = [
        Line2D([], [], marker="o", ls="", mfc=COL["lds"], mec=EDGE["lds"], ms=3.5, label="Ridge"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=EDGE["lds"], ms=3.5, label="kNN"),
    ]
    ax.legend(handles=hs, loc="upper right", fontsize=5.5, frameon=False)

    # b′ direct vs derived
    ax = fig.add_axes([0.08, 0.42, 0.42, 0.24])
    _head(ax, "b′", "Direct vs derived (paired; LDS Ridge)")
    ctrl = ["distance_to_wall", "wall_distance_bin", "movement_state", "speed"]
    for j, tgt in enumerate(ctrl):
        d = direct[(direct.target == tgt) & (direct.decoder == "ridge") & (direct.rep == "lds")]
        r = derived[(derived.target == tgt) & (derived.decoder == "ridge") & (derived.rep == "lds_derived")]
        merged = d[["unit", "normalized_error"]].merge(
            r[["unit", "normalized_error"]], on="unit", suffixes=("_d", "_r"),
        )
        for _, row in merged.iterrows():
            ax.plot(
                [j - 0.15, j + 0.15],
                [row.normalized_error_d, row.normalized_error_r],
                color="#d3d1cb", lw=0.6,
            )
        ax.scatter(
            np.full(len(merged), j - 0.15), merged.normalized_error_d,
            s=10, facecolor=COL["lds"], edgecolor=EDGE["lds"], lw=0.5, zorder=3,
        )
        ax.scatter(
            np.full(len(merged), j + 0.15), merged.normalized_error_r,
            s=10, facecolor="white", edgecolor=EDGE["lds"], lw=0.5, zorder=3,
        )
    ax.axhline(1.0, color=FAILC, lw=0.7)
    ax.set_xticks(range(len(ctrl)), [TGT_SHORT[t] for t in ctrl], fontsize=5.5)
    ax.set_ylabel("Normalized error")
    ax.text(0.02, -0.18, "filled = direct  open = derived", transform=ax.transAxes, fontsize=5.5, color=INK2)

    # c′ confusion placeholders from secondary — rebuild quick counts if available
    ax = fig.add_axes([0.58, 0.42, 0.38, 0.24])
    _head(ax, "c′", "Class targets (balanced accuracy)")
    for j, tgt in enumerate(("movement_state", "wall_distance_bin")):
        for dec, dy, filled in (("ridge", -0.12, True), ("knn", 0.12, False)):
            sub = direct[
                (direct.target == tgt) & (direct.decoder == dec) & (direct.rep == "lds")
            ]
            # ba = 1 - norm*(1-1/k); for 3-class: ba = 1 - norm*2/3
            ba = 1.0 - sub.normalized_error * (2.0 / 3.0)
            ax.scatter(
                np.full(len(ba), j) + dy + np.linspace(-0.06, 0.06, len(ba)),
                ba, s=10,
                facecolor=COL["lds"] if filled else "white",
                edgecolor=EDGE["lds"], lw=0.55,
            )
            ax.plot([j + dy - 0.18, j + dy + 0.18], [ba.median()] * 2, color=INK, lw=1.2)
    ax.axhline(1 / 3, color=FAILC, lw=0.7, ls="--")
    ax.set_xticks([0, 1], ["Move state", "Wall bin"])
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0, 1.05)
    ax.text(0.02, -0.18, "dashed = chance (3-class)", transform=ax.transAxes, fontsize=5.5, color=INK2)

    # d′ HD polar / positive control
    ax = fig.add_axes([0.08, 0.08, 0.88, 0.28])
    _head(ax, "d′", "HD = movement direction (positive control)")
    sub = direct[(direct.target == "head_direction") & (direct.rep == "lds")]
    for dec, filled, dy in (("ridge", True, -0.1), ("knn", False, 0.1)):
        v = sub[sub.decoder == dec].sort_values("unit")
        xs = np.arange(len(v))
        ax.scatter(
            xs + dy, v.normalized_error, s=14,
            facecolor=COL["lds"] if filled else "white",
            edgecolor=EDGE["lds"], lw=0.55, zorder=3,
        )
        ax.plot(
            [xs.min() - 0.3, xs.max() + 0.3],
            [v.normalized_error.median()] * 2,
            color=INK, lw=1.2,
        )
    ax.axhline(1.0, color=FAILC, lw=0.8)
    ax.set_ylabel("Normalized circular error")
    ax.set_xlabel("Session (anonymised order)")
    ax.set_ylim(0, 1.2)
    ax.text(
        0.99, 0.95,
        "Sim has cells tuned to movement direction;\n0.24 Ridge norm is the positive control",
        transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK2,
    )
    return _save(fig, "Fig6_beyond_position_matched")


def fig8_trajectories_matched() -> Path:
    """Arena paths + error for Ridge and kNN; jump markers."""
    import json

    # pick session with median LDS−PCA near cohort mean
    err = pd.read_csv(AGG / "data_errors.csv")
    wide = err.pivot(index="unit", columns="rep", values="ridge")
    delta = (wide["lds"] - wide["pca"]).abs()
    sess = delta.sort_values().index[len(delta) // 2]
    # median-k unit
    ud = MATCHED / sess / "subsample_05"
    if not (ud / "figure_contract" / "predictions.npz").is_file():
        ud = next(MATCHED.glob(f"{sess}/subsample_*/figure_contract/predictions.npz")).parent.parent
    pred = np.load(ud / "figure_contract" / "predictions.npz")
    y = np.asarray(pred["y_true"], float)
    fig = plt.figure(figsize=(W_FULL, 95 * MM))
    panels = [
        ("a′", "True", None, None),
        ("b′", "LDS Ridge", "pred_lds_ridge", "ridge"),
        ("c′", "LDS kNN", "pred_lds_knn", "knn"),
        ("d′", "PCA kNN", "pred_pca_knn", "knn"),
    ]
    # arena outline
    lo, hi = y.min(0), y.max(0)
    pad = 2
    for i, (let, title, key, dec) in enumerate(panels):
        ax = fig.add_axes([0.06 + (i % 4) * 0.24, 0.38, 0.21, 0.50])
        _head(ax, let, title)
        ax.plot(y[:, 0], y[:, 1], color="#c8c6c0", lw=0.4, zorder=1)
        if key and key in pred.files:
            p = np.asarray(pred[key], float)
            ax.plot(p[:, 0], p[:, 1], color=EDGE["lds"] if "lds" in key else EDGE["pca"], lw=0.55, zorder=2)
            # jump markers
            step = np.linalg.norm(np.diff(p, axis=0), axis=1)
            jm = np.where(step > 20.0)[0]
            if len(jm):
                ax.scatter(
                    p[jm + 1, 0], p[jm + 1, 1], s=8, c=FAILC, marker="x",
                    lw=0.6, zorder=4, label="jump >20 cm",
                )
        ax.set_aspect("equal")
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        if i == 0:
            ax.set_ylabel("y (cm)")
        ax.set_xlabel("x (cm)")
        # outline
        ax.plot(
            [lo[0], hi[0], hi[0], lo[0], lo[0]],
            [lo[1], lo[1], hi[1], hi[1], lo[1]],
            color=INK2, lw=0.6,
        )

    # error traces
    ax = fig.add_axes([0.08, 0.08, 0.84, 0.22])
    _head(ax, "e′", "Position error over test (LDS)")
    t = np.arange(len(y))
    for key, lab, c in (
        ("pred_lds_ridge", "Ridge", EDGE["lds"]),
        ("pred_lds_knn", "kNN", "#0e7a54"),
    ):
        if key not in pred.files:
            continue
        p = np.asarray(pred[key], float)
        err_t = np.linalg.norm(p - y, axis=1)
        ax.plot(t, err_t, color=c, lw=0.5, alpha=0.85, label=lab)
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        jm = np.where(step > 20.0)[0]
        if len(jm):
            ax.scatter(jm + 1, err_t[jm + 1], s=6, c=FAILC, marker="|", zorder=4)
    ax.set_xlabel("Test sample")
    ax.set_ylabel("Error (cm)")
    ax.legend(fontsize=5.5, frameon=False, loc="upper right")
    ax.text(
        0.01, -0.28,
        f"Example session (anonymised); k = 5 of 10 · jumps > 20 cm marked",
        transform=ax.transAxes, fontsize=5.5, color=INK2,
    )
    return _save(fig, "Fig8_trajectories_matched")


def build_all() -> list[Path]:
    return [
        fig2_validity_matched(),
        fig3_quadrant_matched(),
        fig4_mechanism_matched(),
        fig5_deployability_matched(),
        fig6_beyond_matched(),
        fig8_trajectories_matched(),
    ]


if __name__ == "__main__":
    for p in build_all():
        print(p)
