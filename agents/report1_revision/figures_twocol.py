"""Two-column Report 1 revision figures (N=5 default | lab-matched).

New builders only — does not import or modify ``agents/quadrant_n5/figures``.
Left column uses N=5 tidy tables + Report 1 palette; cite tag
``quadrant-n5-figures-v1`` (do not reprint frozen figure PDFs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from agents.report1_revision.cohort_io import parse_cohort_local

MM = 1 / 25.4
W_FULL = 180 * MM
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8f8d87"
TINT = {"pca": "#e3eefb", "dm": "#fde6dc", "lds": "#dcf4eb"}
EDGE = {"pca": "#1f5fae", "dm": "#c24e1e", "lds": "#0e7a54"}

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "outputs" / "report1_revision" / "figures"
N5_DATA = Path(
    "/home/gmwager/projects/hippo/outputs/quadrant_n5/figures/data"
)
N5_TAG = "quadrant-n5-figures-v1"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 6.5,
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
    return out / f"{name}.png"  # assembler prefers PNG (embedded images)


def _quadrant(ax) -> None:
    ax.set_xlim(0, 48)
    ax.set_ylim(-6, 52)
    ax.set_aspect("equal")
    ax.axis("off")
    cw = 18.5
    cells = [
        ((7.0, 26.0), "pca", "PCA"),
        ((27.5, 26.0), "lds", "LDS"),
        ((7.0, 5.0), "dm", "DM"),
        ((27.5, 5.0), None, ""),
    ]
    for (x, y), key, name in cells:
        if key:
            ax.add_patch(
                FancyBboxPatch(
                    (x, y), cw, cw,
                    boxstyle="round,pad=0,rounding_size=1.1",
                    fc=TINT[key], ec=EDGE[key], lw=0.8,
                )
            )
            ax.text(x + cw / 2, y + cw / 2, name, ha="center", va="center",
                    fontsize=7, fontweight="bold")
        else:
            ax.add_patch(
                FancyBboxPatch(
                    (x, y), cw, cw,
                    boxstyle="round,pad=0,rounding_size=1.1",
                    fc="white", ec=MUTED, lw=0.7, ls=(0, (2, 1.5)), hatch="/////",
                )
            )
            ax.text(x + cw / 2, y + cw / 2, "empty", ha="center", va="center",
                    fontsize=6, color=INK2, fontstyle="italic")
    ax.text(16.25, 47.0, "Static", ha="center", fontsize=6.5, color=INK2)
    ax.text(36.75, 47.0, "Dynamic", ha="center", fontsize=6.5, color=INK2)
    ax.text(3.8, 35.0, "Linear", ha="center", va="center", rotation=90, fontsize=6.5, color=INK2)
    ax.text(3.8, 14.0, "Nonlinear", ha="center", va="center", rotation=90, fontsize=6.5, color=INK2)


def _pipeline_boxes(ax, boxes: list[str], title: str) -> None:
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.text(0, 38, title, fontsize=7, fontweight="bold", va="top")
    bw, gap, y0, bh = 17.5, 2.2, 12, 18
    xs = [2 + i * (bw + gap) for i in range(len(boxes))]
    for i, (t, x) in enumerate(zip(boxes, xs)):
        ax.add_patch(
            FancyBboxPatch(
                (x, y0), bw, bh,
                boxstyle="round,pad=0,rounding_size=1.0",
                fc="#fff6d6" if i in (1, 3) else "#f3f2ef",
                ec="#b98200" if i in (1, 3) else "#6e6c66",
                lw=0.6,
            )
        )
        ax.text(x + bw / 2, y0 + bh / 2, t, ha="center", va="center",
                fontsize=5.2, linespacing=1.2)
        if i < len(boxes) - 1:
            ax.annotate(
                "",
                (xs[i + 1] - 0.2, y0 + bh / 2),
                (x + bw + 0.2, y0 + bh / 2),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK2, mutation_scale=5),
            )


def fig1_design_twocol(out: Path | None = None) -> Path:
    """Fig 1 — design: N=5 default (left) | lab-matched (right)."""
    out = out or DEFAULT_OUT
    cohort = parse_cohort_local()
    sessions = cohort["v2_sessions"]
    rows = cohort["rows"]
    labels = [f"S{i + 1:02d}" for i in range(len(sessions))]
    by = {r["session"]: r for r in rows}

    fw, fh = W_FULL, 145 * MM
    fig = plt.figure(figsize=(fw, fh))
    fig.text(0.02, 0.97, "Figure 1 — Design", fontsize=10, fontweight="bold", va="top")
    fig.text(0.02, 0.935,
             f"Left: N=5 default sim (tidy tables; cite {N5_TAG}).  "
             "Right: lab-matched sim (HF cohort; S01–S10).",
             fontsize=6.0, color=INK2, va="top")
    # column headers
    fig.text(0.26, 0.905, "N=5 default sim", ha="center", fontsize=8, fontweight="bold")
    fig.text(0.74, 0.905, "Lab-matched sim", ha="center", fontsize=8, fontweight="bold")
    fig.add_artist(plt.Line2D([0.50, 0.50], [0.06, 0.90], transform=fig.transFigure,
                              color="#d0cec8", lw=0.6))

    # LEFT quadrant
    ax = fig.add_axes([0.03, 0.58, 0.22, 0.30])
    _quadrant(ax)
    ax.text(0, 50, "a", fontsize=8, fontweight="bold", va="top")

    # LEFT pipeline
    ax = fig.add_axes([0.26, 0.58, 0.22, 0.30])
    _pipeline_boxes(
        ax,
        [
            "Sim HF\n(probe track)",
            "NPX degrad.\n+ sorting",
            "Causal\nW=250 ms",
            "E fit\n(train)",
            "Decode\nx,y",
        ],
        "b  Pipeline",
    )

    # LEFT population
    ax = fig.add_axes([0.08, 0.32, 0.36, 0.22])
    pop_path = N5_DATA / "data_population.csv"
    if pop_path.is_file():
        P = pd.read_csv(pop_path)
        ct = P[(P.kind == "cell_type") & (P.seed == 0)].set_index("label").n
        names = {
            "MEC_grid": "MEC grid", "MEC_hd": "HD", "MEC_speed": "Speed",
            "Sub_bvc": "Sub BVC", "INT_CA1": "CA1 INT",
        }
        order = [o for o in names if o in ct.index]
        yy = np.arange(len(order))[::-1]
        ax.barh(yy, [ct[o] for o in order], height=0.62, color="#6e6c66")
        ax.set_yticks(yy, [names[o] for o in order], fontsize=5.5)
        ax.set_xlabel("Units (seed 0)", fontsize=6)
    else:
        ax.text(0.5, 0.5, "data_population.csv missing", ha="center", va="center",
                transform=ax.transAxes, color=INK2)
    ax.set_title("c  Recorded population", loc="left", fontsize=7, fontweight="bold")

    fig.text(0.08, 0.28,
             f"N=5 arm unchanged. Numbers from {N5_TAG} tidy tables — not a reprint of Fig1_design.pdf.",
             fontsize=5.2, color=INK2)

    # RIGHT quadrant (same empty cell)
    ax = fig.add_axes([0.53, 0.58, 0.22, 0.30])
    _quadrant(ax)
    ax.text(0, 50, "a′", fontsize=8, fontweight="bold", va="top")

    # RIGHT pipeline
    ax = fig.add_axes([0.76, 0.58, 0.22, 0.30])
    _pipeline_boxes(
        ax,
        [
            "Matched\nsim room A\n(no re-trim)",
            "Subsample\n→ lab\nMEC+SUB",
            "Causal\nW=250 ms",
            "Shared E\n× targets",
            "§10\ndecode",
        ],
        "b′  Pipeline",
    )

    # RIGHT counts
    ax = fig.add_axes([0.55, 0.28, 0.42, 0.26])
    x = np.arange(len(sessions))
    w = 0.18
    mec_lab = [by[s]["mec_lab"] for s in sessions]
    mec_sim = [by[s]["mec_sim"] for s in sessions]
    sub_lab = [by[s]["sub_lab"] for s in sessions]
    sub_sim = [by[s]["sub_sim"] for s in sessions]
    ax.bar(x - 1.5 * w, mec_lab, w, label="MEC lab", color="#2a78d6")
    ax.bar(x - 0.5 * w, mec_sim, w, label="MEC sim", color="#9bbde8")
    ax.bar(x + 0.5 * w, sub_lab, w, label="SUB lab", color="#1baf7a")
    ax.bar(x + 1.5 * w, sub_sim, w, label="SUB sim", color="#9ad9c0")
    ax.set_xticks(x, labels, fontsize=5.5)
    ax.set_ylabel("Units", fontsize=6)
    ax.legend(fontsize=5, ncol=2, loc="upper right")
    ax.set_title("c′  Lab required vs matched-sim yield (S01–S10)", loc="left",
                 fontsize=7, fontweight="bold")

    # targets note
    fig.text(
        0.55, 0.18,
        "d′  Targets (right arm): primary (x,y); secondary wall / speed / accel / "
        "HD=movement_direction / movement_state. spatial_context off. "
        "Speed = 250 ms position-derived. Master seed 20261008; 10 subsamples.",
        fontsize=5.5, color=INK, wrap=True,
    )
    fig.text(
        0.02, 0.04,
        "Draft · number audit pending · session labels anonymised · "
        "left column cites N=5 tag only.",
        fontsize=5.2, color=INK2,
    )
    return _save(fig, out, "Fig1_design_twocol")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    print(fig1_design_twocol(args.out))


if __name__ == "__main__":
    main()
