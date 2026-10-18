"""Matched-sim design figures (M1 / M1B-lite / M1C).

New builders under ``agents/report1_revision/`` only. Does not touch Report 1
``agents/quadrant_n5/figures/`` (byte-identical test stays green).

Inputs: COHORT.local.md, matched MANIFEST, matched-sim behaviour / units.
Outputs under ``outputs/report1_revision/figures/`` (gitignored).
Session labels in panels are S01…Sn (sorted v2 order); raw IDs stay local.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from agents.report1_revision.cohort_io import (
    parse_cohort_local,
    sim_dir,
)

MM = 1 / 25.4
W_FULL = 180 * MM
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8f8d87"
FAILC = "#c83a39"
TINT = {"pca": "#e3eefb", "dm": "#fde6dc", "lds": "#dcf4eb"}
EDGE = {"pca": "#1f5fae", "dm": "#c24e1e", "lds": "#0e7a54"}

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "outputs" / "report1_revision" / "figures"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", pad_inches=0.02, bbox_inches="tight")
    plt.close(fig)
    return out / f"{name}.pdf"


def _session_labels(sessions: list[str]) -> list[str]:
    return [f"S{i + 1:02d}" for i in range(len(sessions))]


def fig_m1_design(cohort: dict, out: Path) -> Path:
    """M1 — matched-sim design overview (quadrant + pipeline + coverage)."""
    sessions = cohort["v2_sessions"]
    rows = cohort["rows"]
    n = len(sessions)
    shortfalls = sum(1 for r in rows if r["shortfall"] != "no")
    fw, fh = W_FULL, 125 * MM
    fig = plt.figure(figsize=(fw, fh))

    # a — quadrant (same empty NL-dynamic cell as Report 1)
    ax = fig.add_axes([0.0, 0.52, 0.27, 0.45])
    ax.set_xlim(0, 48)
    ax.set_ylim(-8, 52)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0, 52, "a", fontsize=9, fontweight="bold", va="top")
    cw = 19.5
    cells = [
        ((7.5, 25.5), "pca", "PCA"),
        ((28.0, 25.5), "lds", "LDS"),
        ((7.5, 4.0), "dm", "Diffusion\nmap"),
        ((28.0, 4.0), None, ""),
    ]
    for (x, y), key, name in cells:
        if key:
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    cw,
                    cw,
                    boxstyle="round,pad=0,rounding_size=1.2",
                    fc=TINT[key],
                    ec=EDGE[key],
                    lw=0.9,
                )
            )
            ax.text(
                x + cw / 2,
                y + cw / 2,
                name,
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                linespacing=1.1,
            )
        else:
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    cw,
                    cw,
                    boxstyle="round,pad=0,rounding_size=1.2",
                    fc="white",
                    ec=MUTED,
                    lw=0.8,
                    ls=(0, (2, 1.5)),
                    hatch="/////",
                )
            )
            ax.text(
                x + cw / 2,
                y + cw / 2,
                "empty",
                ha="center",
                va="center",
                fontsize=6.5,
                color=INK2,
                fontstyle="italic",
            )
    ax.text(17.25, 47.0, "Static", ha="center", fontsize=7, color=INK2)
    ax.text(37.75, 47.0, "Dynamic", ha="center", fontsize=7, color=INK2)
    ax.text(4.5, 35.25, "Linear", ha="center", va="center", rotation=90, fontsize=7, color=INK2)
    ax.text(4.5, 13.75, "Nonlinear", ha="center", va="center", rotation=90, fontsize=7, color=INK2)
    ax.text(
        7.5,
        1.0,
        "Controls  raw · raw_lag · raw_smooth\n+ EMA variants; gpfa_causal",
        fontsize=5.5,
        color=INK2,
        va="top",
        linespacing=1.35,
    )

    # b — matched-sim pipeline
    ax = fig.add_axes([0.29, 0.52, 0.71, 0.45])
    ax.set_xlim(0, 128)
    ax.set_ylim(0, 61)
    ax.axis("off")
    ax.text(0, 61, "b", fontsize=9, fontweight="bold", va="top")
    boxes = [
        "Matched sim\n(room A)\n60/10 s already\ntrimmed — no\nre-trim",
        "Subsample\nunits → lab\nMEC + SUB\ncounts\n(10 seeds)",
        "Causal counts\nW = 250 ms\nstep 50 ms\nsqrt, z-score",
        "Shared E fit\nper session\n× subsample\n× method",
        "Decode §10\ntargets\n(ridge + kNN)\nshared latents",
    ]
    bw, gap, y0, bh = 20.5, 4.0, 28, 24
    xs = [2 + i * (bw + gap) for i in range(5)]
    for i, (t, x) in enumerate(zip(boxes, xs)):
        hl = i in (1, 3)
        ax.add_patch(
            FancyBboxPatch(
                (x, y0),
                bw,
                bh,
                boxstyle="round,pad=0,rounding_size=1.5",
                fc="#fff6d6" if hl else "#f3f2ef",
                ec="#b98200" if hl else "#6e6c66",
                lw=0.7,
            )
        )
        ax.text(x + bw / 2, y0 + bh / 2, t, ha="center", va="center", fontsize=5.6, linespacing=1.25)
        if i < 4:
            ax.annotate(
                "",
                (xs[i + 1] - 0.3, y0 + bh / 2),
                (x + bw + 0.3, y0 + bh / 2),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2, mutation_scale=6),
            )
    ax.text(
        64,
        18,
        "Loop order: subsample-major — all sessions at k=1, then k=2, …\n"
        "Primary target (x,y); secondaries: wall / speed / accel / HD=movement_direction / movement_state.\n"
        "spatial_context dropped. Speed = 250 ms position-derived on both lab and sim.",
        ha="center",
        va="top",
        fontsize=5.6,
        color=INK2,
        linespacing=1.35,
    )
    ax.text(
        64,
        4,
        f"HF cohort N={n} sessions · matched coverage {n}/{n} · MEC/SUB shortfalls={shortfalls}",
        ha="center",
        fontsize=6.0,
        color=INK,
    )

    # c — lab vs sim counts
    ax = fig.add_axes([0.08, 0.08, 0.84, 0.36])
    labels = _session_labels(sessions)
    by_sess = {r["session"]: r for r in rows}
    mec_lab = [by_sess[s]["mec_lab"] for s in sessions]
    mec_sim = [by_sess[s]["mec_sim"] for s in sessions]
    sub_lab = [by_sess[s]["sub_lab"] for s in sessions]
    sub_sim = [by_sess[s]["sub_sim"] for s in sessions]
    x = np.arange(n)
    w = 0.18
    ax.bar(x - 1.5 * w, mec_lab, w, label="MEC lab", color="#2a78d6")
    ax.bar(x - 0.5 * w, mec_sim, w, label="MEC sim", color="#9bbde8")
    ax.bar(x + 0.5 * w, sub_lab, w, label="SUB lab", color="#1baf7a")
    ax.bar(x + 1.5 * w, sub_sim, w, label="SUB sim", color="#9ad9c0")
    ax.set_xticks(x, labels, fontsize=6)
    ax.set_ylabel("Units (all units; never include_in_decoder)")
    ax.legend(fontsize=5.5, ncol=4, loc="upper right")
    ax.set_title(
        "c   Lab required counts vs matched-sim yield (subsample target = lab)",
        loc="left",
        fontsize=7,
        fontweight="bold",
    )
    ax.text(
        0.0,
        -0.18,
        "Source: COHORT.local.md + MANIFEST required_counts. Bars use session index labels only.",
        transform=ax.transAxes,
        fontsize=5.4,
        color=INK2,
    )
    return _save(fig, out, "M1_design")


def fig_m1b_lite(cohort: dict, out: Path) -> Path:
    """M1B-lite — pipeline / pre-registration panel only (no rate maps)."""
    n = len(cohort["v2_sessions"])
    fw, fh = W_FULL, 90 * MM
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([0.02, 0.08, 0.96, 0.84])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")
    ax.text(0, 68, "M1B-lite — Lab-matched simulation pipeline (pre-registered)", fontsize=9, fontweight="bold")

    rows = [
        (
            52,
            [
                ("Load matched sim\nroom A", "#f3f2ef"),
                ("Unit subsample\nto lab MEC/SUB", "#fff6d6"),
                ("Causal features\n[t−W, t)", "#f3f2ef"),
                ("Fit E (train only)\nshared across targets", "#fff6d6"),
                ("Decode all §10\ntargets from E", "#f3f2ef"),
            ],
        ),
        (
            28,
            [
                ("master_seed\n20261008", "#eef6ff"),
                ("SeedSequence\nchild = i·10+k", "#eef6ff"),
                ("k = 0…9\npaired methods", "#eef6ff"),
                ("Write on complete\nresumable units", "#eef6ff"),
                ("Aggregate at\npartial k", "#eef6ff"),
            ],
        ),
    ]
    for y0, boxes in rows:
        bw, gap = 16.5, 2.5
        xs = [3 + i * (bw + gap) for i in range(5)]
        for i, ((t, fc), x) in enumerate(zip(boxes, xs)):
            ax.add_patch(
                FancyBboxPatch(
                    (x, y0),
                    bw,
                    14,
                    boxstyle="round,pad=0,rounding_size=1.2",
                    fc=fc,
                    ec="#6e6c66",
                    lw=0.6,
                )
            )
            ax.text(x + bw / 2, y0 + 7, t, ha="center", va="center", fontsize=5.8, linespacing=1.25)
            if i < 4:
                ax.annotate(
                    "",
                    (xs[i + 1] - 0.2, y0 + 7),
                    (x + bw + 0.2, y0 + 7),
                    arrowprops=dict(arrowstyle="-|>", lw=0.65, color=INK2, mutation_scale=6),
                )

    bullets = [
        f"• Cohort: Report 2 v2 HF, N={n}; MANIFEST freeze 8b25c5a1…; coverage {n}/{n}; shortfalls=0.",
        "• No 60/10 s re-trim on sims. Path-containment caveat kept (2 sessions; sensitivity drops them).",
        "• Targets: import secondary_targets from 9730510 (importlib); never realtime/decoding_targets.py.",
        "• Sim HD labelled movement_direction. Speed = 250 ms |Δ(x,y)|/Δt. spatial_context off.",
        "• Base code: report2-v1 (3eeec648…). Report 2 v2 latent/fold-cache changes not used here.",
    ]
    y = 22
    for b in bullets:
        ax.text(3, y, b, fontsize=6.0, color=INK, va="top")
        y -= 3.6
    return _save(fig, out, "M1B_lite")


def fig_m1c_behaviour(cohort: dict, out: Path, max_panels: int = 6) -> Path:
    """M1C — matched-sim behaviour from ground-truth trajectories."""
    sessions = cohort["v2_sessions"]
    labels = _session_labels(sessions)
    n_show = min(max_panels, len(sessions))
    fw, fh = W_FULL, 130 * MM
    fig = plt.figure(figsize=(fw, fh))
    fig.text(0.02, 0.96, "M1C — Matched-sim behaviour (room A, ground truth)", fontsize=9, fontweight="bold")

    # trajectory panels
    gapx, w = 0.012, 0.145
    x0 = 0.04
    for j in range(n_show):
        sid = sessions[j]
        beh = pd.read_csv(sim_dir(sid) / "behavior.csv")
        ax = fig.add_axes([x0 + j * (w + gapx), 0.58, w, w * fw / fh])
        # train/test schematic: first 80% grey, last 20% black (already trimmed)
        n = len(beh)
        cut = int(0.8 * n)
        ax.plot(beh.x_cm.values[:cut], beh.y_cm.values[:cut], color="#d9d7d1", lw=0.3)
        ax.plot(beh.x_cm.values[cut:], beh.y_cm.values[cut:], color=INK, lw=0.45)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#6e6c66")
            sp.set_linewidth(0.5)
        ax.set_title(labels[j], fontsize=6.2, pad=2)

    fig.text(
        x0,
        0.545,
        f"Paths from matched-sim behavior.csv (first {n_show} of {len(sessions)} by sorted cohort order). "
        "Grey ≈ train 80%; black ≈ test 20%. Arena cm.",
        fontsize=5.5,
        color=INK2,
    )

    # speed + wall histograms pooled
    speeds = []
    walls = []
    for sid in sessions:
        beh = pd.read_csv(sim_dir(sid) / "behavior.csv")
        # position-derived 250 ms speed on ~50 ms grid if dt known; else use table for display-only
        t = beh.time_s.values
        xy = beh[["x_cm", "y_cm"]].values
        if len(t) > 6:
            # ~250 ms backward: assume ~50 ms steps → 5 bins
            dt = float(np.median(np.diff(t)))
            lag = max(1, int(round(0.25 / max(dt, 1e-6))))
            dxy = xy[lag:] - xy[:-lag]
            sp = np.linalg.norm(dxy, axis=1) / (t[lag:] - t[:-lag])
            speeds.append(sp)
        if "distance_to_wall_cm" in beh.columns:
            walls.append(beh.distance_to_wall_cm.values)

    ax = fig.add_axes([0.08, 0.12, 0.38, 0.35])
    if speeds:
        s = np.concatenate(speeds)
        ax.hist(s, bins=40, color="#6e6c66", range=(0, np.nanpercentile(s, 99)))
    ax.axvline(2, color=FAILC, lw=0.7, ls="--")
    ax.axvline(10, color=FAILC, lw=0.7, ls="--")
    ax.set_xlabel("Speed (cm/s), 250 ms position-derived")
    ax.set_ylabel("Frames (pooled)")
    ax.set_title("a   Speed (movement bins: still / slow / fast)", loc="left", fontsize=7, fontweight="bold")

    ax = fig.add_axes([0.55, 0.12, 0.38, 0.35])
    if walls:
        w = np.concatenate(walls)
        ax.hist(w, bins=40, color="#2a78d6", range=(0, np.nanpercentile(w, 99)))
    ax.axvline(10, color=FAILC, lw=0.7, ls="--")
    ax.axvline(30, color=FAILC, lw=0.7, ls="--")
    ax.set_xlabel("Distance to wall (cm)")
    ax.set_ylabel("Frames (pooled)")
    ax.set_title("b   Wall distance (near / middle / center)", loc="left", fontsize=7, fontweight="bold")

    fig.text(
        0.08,
        0.02,
        "Display-only from sim GT; decode will rebuild speed from positions. HD in sim = movement_direction.",
        fontsize=5.4,
        color=INK2,
    )
    return _save(fig, out, "M1C_behaviour")


def build_all(out: Path | None = None) -> dict[str, Path]:
    out = out or DEFAULT_OUT
    cohort = parse_cohort_local()
    return {
        "M1_design": fig_m1_design(cohort, out),
        "M1B_lite": fig_m1b_lite(cohort, out),
        "M1C_behaviour": fig_m1c_behaviour(cohort, out),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    paths = build_all(args.out)
    for k, v in paths.items():
        print(f"{k}\t{v}")


if __name__ == "__main__":
    main()
