"""Render Report 2 figures for v2; placeholder page on per-figure failure."""
from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from agents.quadrant_n5.figures.figures_real import ALL_FIGS, load_real, save


def _placeholder(out: Path, name: str, err: str) -> None:
    fig = plt.figure(figsize=(7.2, 5.0))
    ax = fig.add_axes([0.08, 0.08, 0.84, 0.84])
    ax.axis("off")
    ax.set_title(f"{name} — PLACEHOLDER", loc="left", fontsize=12)
    ax.text(0.02, 0.9, "Builder failed; no new compute in time-box.\n\n" + err[:1800],
            va="top", family="monospace", fontsize=8, wrap=True)
    save(fig, str(out), name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    a13 = data / "data_a13_shifts.csv"
    if (not a13.is_file()) or a13.stat().st_size < 10:
        a13.write_text(
            "seed,session,method,shift_s,ridge_median_minus_floor,knn_median_minus_floor\n"
        )
    D = load_real(str(data))
    for key, name in (
        ("plateau_session", "data_plateau_session.csv"),
        ("a13_sum", "data_a13_summary.csv"),
        ("a13_fail", "data_a13_fails.csv"),
    ):
        pp = data / name
        if pp.is_file() and pp.stat().st_size > 10:
            D[key] = pd.read_csv(pp)

    log = []
    for f in ALL_FIGS:
        name = f.__name__
        try:
            f(D, str(out))
            log.append({"fig": name, "ok": True})
            print(f"OK {name}", flush=True)
        except Exception as exc:
            tb = traceback.format_exc()
            stem = {
                "fig1": "Fig1_design", "fig2": "Fig2_validity",
                "fig3": "Fig3_quadrant_answer", "fig4": "Fig4_mechanism",
                "fig5": "Fig5_deployability", "fig6": "Fig6_answer",
                "fig7": "Fig7_trajectories", "figS1": "FigS1_latent_d",
                "figS2": "FigS2_a13_full", "figS3": "FigS3_trajectories",
                "figS4": "FigS4_failure_modes", "figS5": "FigS5_phase8",
            }.get(name, name)
            if name == "figS3":
                _placeholder(out, "FigS3_trajectories_ridge", tb)
                _placeholder(out, "FigS3_trajectories_knn", tb)
            else:
                _placeholder(out, stem, tb)
            log.append({"fig": name, "ok": False, "error": str(exc)})
            print(f"PLACEHOLDER {name}: {exc}", flush=True)

    (out / "render_log.json").write_text(json.dumps(log, indent=2) + "\n")

    panel = D.get("_figs1c_panel") or {}
    meta = D.get("meta") or {}
    plat = meta.get("plateau") or {}
    fails = []
    for m in ("pca", "lds"):
        panel_v = panel.get(f"{m}_median_delta")
        cap_v = (plat.get(m) or {}).get("improvement_40_to_80")
        if panel_v is None or cap_v is None:
            fails.append(f"S1c missing {m}: panel={panel_v} caption={cap_v}")
            continue
        if abs(float(panel_v) - float(cap_v)) > 1e-3:
            fails.append(
                f"S1c {m} panel {float(panel_v):+.6f} != caption/tidy {float(cap_v):+.6f}"
            )
    audit = {
        "ok": len(fails) == 0,
        "fails": fails,
        "panel": panel,
        "caption": {
            m: (plat.get(m) or {}).get("improvement_40_to_80") for m in ("pca", "lds")
        },
    }
    (out / "panel_caption_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if fails:
        print("PANEL CAPTION AUDIT FAILED:", fails, flush=True)
        raise SystemExit(1)
    print("panel caption audit OK", audit["panel"], flush=True)
    print("wrote", sorted(x for x in os.listdir(out) if x.startswith("Fig")))


if __name__ == "__main__":
    main()
