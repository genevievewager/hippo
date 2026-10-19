"""Fig 1 lower row — lab-matched design panels (a′–d′) available today."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from agents.report1_revision.cohort_io import parse_cohort_local
from agents.report1_revision.figures_twocol import (
    _pipeline_boxes, _quadrant, _save,
)

MM = 1 / 25.4
W_FULL = 180 * MM
REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "outputs" / "report1_revision" / "figures" / "matched_arm"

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


def fig1_matched_lower(out: Path | None = None) -> Path:
    """Full-width lower row: a′ quadrant, b′ pipeline, c′ counts, d′ targets."""
    out = out or DEFAULT_OUT
    cohort = parse_cohort_local()
    sessions = cohort["v2_sessions"]
    rows = cohort["rows"]
    by = {r["session"]: r for r in rows}
    labels = [f"S{i + 1:02d}" for i in range(len(sessions))]

    fw, fh = W_FULL, 95 * MM
    fig = plt.figure(figsize=(fw, fh))
    fig.text(
        0.01, 0.97,
        "Lab-matched arm (design)",
        fontsize=8, fontweight="bold", va="top",
    )

    ax = fig.add_axes([0.02, 0.42, 0.22, 0.48])
    _quadrant(ax)
    ax.text(0, 50, "a′", fontsize=8, fontweight="bold", va="top")

    ax = fig.add_axes([0.26, 0.42, 0.72, 0.48])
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

    ax = fig.add_axes([0.06, 0.08, 0.58, 0.30])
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
    ax.legend(fontsize=4.8, ncol=4, loc="upper right", frameon=False)
    ax.set_title(
        "c′  Lab required vs matched-sim yield (S01–S10)",
        loc="left", fontsize=7, fontweight="bold",
    )

    ax = fig.add_axes([0.68, 0.08, 0.30, 0.30])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0, 0.95, "d′  Target table", fontsize=7, fontweight="bold", va="top")
    rows_t = [
        "primary   (x, y)",
        "wall      distance",
        "speed     250 ms pos-derived",
        "accel     Δspeed",
        "HD        = movement_direction",
        "state     movement_state",
        "spatial_context  off",
        "n sessions = 10 · 10 subsamples",
    ]
    y = 0.78
    for line in rows_t:
        ax.text(0.02, y, line, fontsize=5.4, family="monospace", va="top")
        y -= 0.10

    pdf = _save(fig, out, "Fig1_matched_lower")
    return out / "Fig1_matched_lower.pdf"
