"""Assemble Report 2 v2 PDF: v1 layout + HF-only story / Fig1B / Fig6b / methods."""
from __future__ import annotations

import argparse
import io
import json
import os
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import Frame, Paragraph
from reportlab.pdfgen import canvas

from agents.quadrant_n5.figures.build_story import (  # noqa: E402
    BODY, BOLD, FONT, H1, H2, LEG, M, SM, W, H,
)
from agents.quadrant_n5.figures.build_story_real import (  # noqa: E402
    _c, _fmt_cm, _fmt_n, legends as legends_v1, numbers,
)
from agents.quadrant_n5.figures.figures_real import save
from analysis.real_quadrant.report.page_manifest import (  # noqa: E402
    REQUIRED_PAGES,
    missing_required_pages,
    required_page_names,
)

REPO = Path(__file__).resolve().parents[3]


def _load_extra(data_dir: str) -> dict:
    d = Path(data_dir)
    out = {}
    for name, key in (
        ("data_decomp_v1_vs_hf.csv", "decomp"),
        ("data_decomp_forms.csv", "decomp_forms"),
        ("data_page_sessions.csv", "page"),
        ("data_a13_summary.csv", "a13_sum"),
        ("data_a13_fails.csv", "a13_fail"),
        ("data_headline.csv", "headline"),
        ("data_contrasts_addendum.csv", "contrasts_add"),
        ("data_contrasts.csv", "contrasts"),
    ):
        p = d / name
        out[key] = pd.read_csv(p) if p.is_file() else pd.DataFrame()
    plat_p = d / "data_plateau.json"
    out["plateau"] = json.loads(plat_p.read_text()) if plat_p.is_file() else {}
    # §13 Kalman report block (cohort artifact; not rewritten by extract_tidy)
    kal_p = REPO / "outputs" / "real_quadrant" / "m3_v2" / "kalman_readout" / "kalman_report.json"
    out["kalman_report"] = json.loads(kal_p.read_text()) if kal_p.is_file() else {}
    # Phase B behaviour headline (FINAL table under reports/report2)
    beh_p = REPO / "reports" / "report2" / "FINAL_PHASEB_TABLE.json"
    out["phaseb"] = json.loads(beh_p.read_text()) if beh_p.is_file() else {}
    return out


def _prose(extra: dict, n: dict) -> dict:
    """Numbers from addendum tidy (preferred) else story numbers."""
    P = {}
    c = extra.get("contrasts_add")
    if c is not None and not c.empty:
        cv = c[c.form == "v2"] if "form" in c.columns else c
        def crow(label):
            sub = cv[cv.label == label]
            return sub.iloc[0] if len(sub) else None
        ema = crow("EMA vs raw")
        lds = crow("LDS+EMA vs EMA")
        knn = crow("kNN vs Ridge (raw)")
        pca = crow("PCA vs raw")
        dm = crow("DM vs raw")
        if ema is not None:
            P["ema_k"], P["ema_n"] = int(ema.n_a_better), int(ema.n_animals)
        if lds is not None:
            P["lds_k"], P["lds_n"] = int(lds.n_a_better), int(lds.n_animals)
            P["lds_delta"] = float(lds.mean_delta)  # signed (lds_smooth - raw_smooth)
        if knn is not None:
            P["knn_k"], P["knn_n"] = int(knn.n_a_better), int(knn.n_animals)
        if pca is not None:
            P["pca_k"], P["pca_worse"], P["pca_n"] = int(pca.n_a_better), int(pca.n_b_better), int(pca.n_animals)
        if dm is not None:
            P["dm_k"], P["dm_worse"], P["dm_n"] = int(dm.n_a_better), int(dm.n_b_better), int(dm.n_animals)

    # §13 Kalman: prefer kalman_report.json; else aggregate tidy contrasts.
    def _agg_ctr(a, b):
        ctr = extra.get("contrasts")
        if ctr is None or getattr(ctr, "empty", True) or not {"a", "b", "delta"} <= set(ctr.columns):
            return None
        sub = ctr[(ctr.a == a) & (ctr.b == b)]
        if "decoder" in sub.columns:
            sub = sub[sub.decoder == "ridge"]
        if sub.empty:
            return None
        d = sub.delta.astype(float)
        return {"mean": float(d.mean()), "k": int((d < 0).sum()), "n": int(len(d))}

    krpt = extra.get("kalman_report") or {}
    by_pair = {
        (c["a"], c["b"]): c for c in (krpt.get("contrasts") or [])
    }

    def _fill(key_mean, key_k, key_n, a, b):
        row = by_pair.get((a, b))
        if row is not None:
            P[key_mean] = float(row["mean_delta"])
            P[key_k] = int(row["n_a_better"])
            P[key_n] = int(row["n_animals"])
            return
        agg = _agg_ctr(a, b)
        if agg is not None:
            P[key_mean], P[key_k], P[key_n] = agg["mean"], agg["k"], agg["n"]

    _fill("kalman_vs_ema", "kalman_vs_ema_k", "kalman_vs_ema_n", "kalman_raw", "raw_smooth")
    _fill("lds_vs_kalman", "lds_vs_kalman_k", "lds_vs_kalman_n", "lds", "kalman_raw")
    _fill("kalman_vs_lag", "kalman_vs_lag_k", "kalman_vs_lag_n", "kalman_raw", "raw_lag")
    _fill("kalman_pca_vs_raw", "kalman_pca_vs_raw_k", "kalman_pca_vs_raw_n", "kalman_pca", "kalman_raw")
    _fill("kalman_vs_lds_smooth", "kalman_vs_lds_smooth_k", "kalman_vs_lds_smooth_n",
          "kalman_raw", "lds_smooth")
    # Iso+LDS (for takeaway 2)
    for a, b, pref in (
        ("isomap_lds", "isomap", "iso_vs_iso"),
        ("isomap_lds", "lds", "iso_vs_lds"),
    ):
        agg = _agg_ctr(a, b)
        if agg is not None:
            P[f"{pref}_mean"], P[f"{pref}_k"], P[f"{pref}_n"] = agg["mean"], agg["k"], agg["n"]

    if "lds_vs_kalman" in P:
        mean = float(P["lds_vs_kalman"])
        k, n = int(P["lds_vs_kalman_k"]), int(P["lds_vs_kalman_n"])
        if mean < -0.01 and k >= (n + 1) // 2:
            P["kalman_verdict"] = (
                "Unsmoothed LDS (pre-registered) wins → gain in the latent neural state."
            )
        elif abs(mean) < 0.01:
            P["kalman_verdict"] = "Tie vs unsmoothed LDS → dynamics axis is temporal integration."
        else:
            P["kalman_verdict"] = (
                "Kalman beats unsmoothed LDS (pre-registered lds−kalman_raw) → "
                "dynamics-axis gain is temporal integration of the readout, not a richer latent."
            )
    P["kalman_plan_time"] = krpt.get("plan_commit_time")
    P["kalman_run_start"] = krpt.get("run_start_time")
    P["kalman_plan_sha"] = (krpt.get("plan_sha") or "")[:8]
    a9 = krpt.get("a9") or {}
    P["kalman_a9_p50"] = a9.get("p50_ms_median_over_sessions")
    P["kalman_a9_p99"] = a9.get("p99_ms_median_over_sessions")
    for row in krpt.get("a13") or []:
        m = row.get("method")
        if m == "kalman_raw":
            P["kalman_a13_null"] = row.get("null_at_floor")
            P["kalman_a13_obs"] = row.get("observed_below_floor")
            P["kalman_a13_sess"] = row.get("session_pass")
        elif m == "kalman_pca":
            P["kalman_pca_a13_null"] = row.get("null_at_floor")
            P["kalman_pca_a13_obs"] = row.get("observed_below_floor")
            P["kalman_pca_a13_sess"] = row.get("session_pass")

    # Phase B behaviour headlines for takeaway (3)
    pb = extra.get("phaseb") or {}
    by_t = {r["target"]: r for r in (pb.get("rows") or []) if "target" in r}
    hd = by_t.get("head_direction") or {}
    wall = by_t.get("wall_distance_bin") or by_t.get("distance_to_wall") or {}
    speed = by_t.get("speed") or {}
    accel = by_t.get("acceleration") or {}
    # HD degrees from phaseB session tidy when present
    hd_deg_p = REPO / "reports" / "report2" / "phaseB" / "data" / "data_errors_session.csv"
    if hd_deg_p.is_file():
        hdf = pd.read_csv(hd_deg_p)
        sub = hdf[
            (hdf.form == "v2")
            & (hdf.target == "head_direction")
            & (hdf.readout == "ridge_ema")
            & (hdf.rep == "raw")
        ]
        if not sub.empty and "median_error_deg" in sub.columns:
            P["hd_deg"] = float(sub.groupby("animal").median_error_deg.mean().mean())
    P["wall_direct_ne"] = wall.get("direct_NE_rawEMA")
    P["wall_derived_ne"] = wall.get("derived_NE_learned")
    P["wall_direct_better"] = wall.get("animal_direct_better")
    P["speed_ne"] = speed.get("direct_NE_rawEMA")
    P["accel_ne"] = accel.get("direct_NE_rawEMA")
    P["accel_obs"] = accel.get("A13_obs_below")
    d1 = extra.get("decomp")
    if d1 is not None and not d1.empty:
        for rep, key in (("raw_smooth", "unit_ema"), ("lds_smooth", "unit_lds")):
            sub = d1[d1.rep == rep]
            P[key] = float((sub.hf_only_ridge_norm - sub.v1_all_units_ridge_norm).mean())
    d2 = extra.get("decomp_forms")
    if d2 is not None and not d2.empty:
        for rep, key in (("raw_smooth", "cohort_ema"), ("lds_smooth", "cohort_lds")):
            v2 = float(d2.loc[(d2.form == "v2_cohort") & (d2.rep == rep), "mean_animal_ridge_norm"].iloc[0])
            br = float(d2.loc[(d2.form == "v1_cohort_HF_only") & (d2.rep == rep), "mean_animal_ridge_norm"].iloc[0])
            P[key] = v2 - br

    h = extra.get("headline")
    if h is not None and not h.empty:
        def hv(form, metric):
            return float(h.loc[(h.form == form) & (h.metric == metric), "value"].iloc[0])
        try:
            P["bridge_chance"] = hv("bridge_hf", "chance_floor_cm")
            P["sens_ema"] = hv("sensitivity", "raw_EMA_norm")
            P["sens_lds"] = hv("sensitivity", "LDS_EMA_norm")
            P["v2_chance"] = hv("v2", "chance_floor_cm")
            P["v2_ema_cm"] = hv("v2", "raw_EMA_cm")
            P["v2_raw_cm"] = hv("v2", "raw_cm")
            P["v2_lds_cm"] = hv("v2", "LDS_EMA_cm")
        except Exception:
            pass

    a13s = extra.get("a13_sum")
    if a13s is not None and not a13s.empty:
        P["a13_null"] = int(a13s.loc[a13s.line.str.contains("null"), "pass"].iloc[0])
        P["a13_null_t"] = int(a13s.loc[a13s.line.str.contains("null"), "total"].iloc[0])
        P["a13_obs"] = int(a13s.loc[a13s.line.str.contains("observed"), "pass"].iloc[0])
        P["a13_obs_t"] = int(a13s.loc[a13s.line.str.contains("observed"), "total"].iloc[0])
    a13f = extra.get("a13_fail")
    P["a13_fail_n"] = int(len(a13f)) if a13f is not None else 0

    page = extra.get("page")
    if page is not None and not page.empty and "path_containment_pass_qc" in page.columns:
        bad = page.loc[~page.path_containment_pass_qc.astype(bool), "path_containment_frac"].astype(float)
        vals = sorted(bad.tolist(), reverse=True)
        P["cont"] = vals

    plat = extra.get("plateau") or {}
    P["pca_signed"] = plat.get("pca_median_delta")
    P["lds_signed"] = plat.get("lds_median_delta")
    P["pca_abs"] = plat.get("pca_median_abs_delta")
    P["lds_abs"] = plat.get("lds_median_abs_delta")
    P["n_capped"] = len(plat.get("capped_below_80") or [])
    return P


def story_v2(n, P):
    mt = n["meta"]
    items = []
    items.append(Paragraph(
        "Report 2 v2 (draft): full HF population — every Report 2 conclusion "
        "holds on real HF-only recordings (LEC/MEC/PARA/SUB)",
        H1,
    ))
    cfg = (mt.get("config_sha256") or "")[:8]
    code = (mt.get("git_sha") or "")[:8]
    items.append(Paragraph(
        f"Report 2 v2 · HF-only (LEC/MEC/PARA/SUB) · room A · config {cfg} · code {code} "
        f"· internal draft · not for distribution",
        SM,
    ))

    items.append(Paragraph("Four takeaways", H2))
    items.append(Paragraph(
        f"<b>(1)</b> HF-only: every Report 2 / v1 conclusion holds on hippocampal-formation "
        f"units alone. Removing non-HF units costs about 0.03 normalized error "
        f"(~1.2 cm; unit-set Δ raw+EMA = {P.get('unit_ema', float('nan')):+.4f}); "
        f"cohort re-selection changes almost nothing "
        f"(Δ raw+EMA = {P.get('cohort_ema', float('nan')):+.4f}).",
        BODY,
    ))
    items.append(Paragraph(
        f"<b>(2)</b> Temporal integration is the lever: Raw+EMA helps in "
        f"{P.get('ema_k', '?')}/{P.get('ema_n', '?')} animals; a Kalman decoder on raw "
        f"counts beats EMA "
        f"({P.get('kalman_vs_ema', float('nan')):+.3f}, "
        f"{P.get('kalman_vs_ema_k', '?')}/{P.get('kalman_vs_ema_n', '?')}) "
        f"and every latent model tested; Isomap+Kalman adds nothing over static Isomap "
        f"(Δ {P.get('iso_vs_iso_mean', float('nan')):+.3f}, "
        f"{P.get('iso_vs_iso_k', '?')}/{P.get('iso_vs_iso_n', '?')}) and loses to "
        f"unsmoothed LDS "
        f"({P.get('iso_vs_lds_mean', float('nan')):+.3f}, "
        f"{P.get('iso_vs_lds_k', '?')}/{P.get('iso_vs_lds_n', '?')}). "
        f"So the dynamics-axis gain sits at the readout, not in a richer latent.",
        BODY,
    ))
    hd = P.get("hd_deg", float("nan"))
    items.append(Paragraph(
        f"<b>(3)</b> Behaviours (Phase B, HF-only): head direction ≈ {hd:.0f}° median error "
        f"(raw+EMA); wall proximity only when read directly "
        f"(direct NE {P.get('wall_direct_ne', float('nan')):.2f} vs derived "
        f"{P.get('wall_derived_ne', float('nan')):.2f}; "
        f"direct better {P.get('wall_direct_better', '?')}); "
        f"speed modest (raw+EMA NE {P.get('speed_ne', float('nan')):.2f}); "
        f"acceleration none (NE {P.get('accel_ne', float('nan')):.2f}; "
        f"A13 observed-below {P.get('accel_obs', '?')}).",
        BODY,
    ))
    cont = P.get("cont") or []
    cont_txt = ", ".join(f"{v:.3f}" for v in cont) if cont else "none"
    items.append(Paragraph(
        f"<b>(4)</b> Limitations and next: RegionConfidence ignored; containment flags on "
        f"{len(cont)} sessions ({cont_txt}); "
        f"{P.get('n_capped', '?')} sessions d-capped by floor(n_HF/2); "
        f"two animals contribute one session each; cell-type figure still partial; "
        f"nonlinear dynamics proper untested. Deployment guard: a Kalman decoder "
        f"observed through too few dimensions (d = 2 here) diverges beyond the arena "
        f"(NE 6.2 in one session under Ridge-selected d); the decoder has no boundary — "
        f"require an observability / minimum-d check and clamp predictions to the arena "
        f"polygon. Next: Report 1 mirror of the Iso+LDS / Kalman readout result; "
        f"figure-set polish.",
        BODY,
    ))

    items.append(Paragraph("Kalman readout (§13)", H2))
    items.append(Paragraph(
        f"Pre-registered (animal-level Ridge NE, a−b; negative = a better): "
        f"kalman_raw−raw_smooth {P.get('kalman_vs_ema', float('nan')):+.3f} "
        f"({P.get('kalman_vs_ema_k', '?')}/{P.get('kalman_vs_ema_n', '?')}); "
        f"unsmoothed LDS−kalman_raw {P.get('lds_vs_kalman', float('nan')):+.3f} "
        f"({P.get('lds_vs_kalman_k', '?')}/{P.get('lds_vs_kalman_n', '?')}); "
        f"kalman_raw−raw_lag {P.get('kalman_vs_lag', float('nan')):+.3f} "
        f"({P.get('kalman_vs_lag_k', '?')}/{P.get('kalman_vs_lag_n', '?')}). "
        f"{P.get('kalman_verdict', '')}",
        BODY,
    ))
    items.append(Paragraph(
        f"PCA+Kalman (d by Kalman inner-CV, not Ridge PCA): "
        f"kalman_pca−kalman_raw {P.get('kalman_pca_vs_raw', float('nan')):+.3f} "
        f"({P.get('kalman_pca_vs_raw_k', '?')}/{P.get('kalman_pca_vs_raw_n', '?')}); "
        f"selected d per session listed in the §13 table / kalman_report.json. "
        f"Descriptive (not pre-registered): kalman_raw−lds_smooth "
        f"{P.get('kalman_vs_lds_smooth', float('nan')):+.3f} "
        f"({P.get('kalman_vs_lds_smooth_k', '?')}/{P.get('kalman_vs_lds_smooth_n', '?')}).",
        BODY,
    ))
    items.append(Paragraph(
        f"A13 kalman_raw: null-at-floor {P.get('kalman_a13_null', '?')}; "
        f"observed-below {P.get('kalman_a13_obs', '?')}; "
        f"session PASS {P.get('kalman_a13_sess', '?')}. "
        f"A13 kalman_pca: null-at-floor {P.get('kalman_pca_a13_null', '?')}; "
        f"observed-below {P.get('kalman_pca_a13_obs', '?')}; "
        f"session PASS {P.get('kalman_pca_a13_sess', '?')}. "
        f"A9 kalman_raw step: median p50 "
        f"{float(P['kalman_a9_p50']) if P.get('kalman_a9_p50') is not None else float('nan'):.3f} ms, "
        f"p99 "
        f"{float(P['kalman_a9_p99']) if P.get('kalman_a9_p99') is not None else float('nan'):.3f} ms "
        f"(12 sessions). "
        f"V2_PLAN §13 commit {P.get('kalman_plan_sha', '?')} at "
        f"{P.get('kalman_plan_time', '?')}; cohort run start "
        f"{P.get('kalman_run_start', '?')}.",
        BODY,
    ))

    items.append(Paragraph("Position cohort (brief)", H2))
    items.append(Paragraph(
        f"LDS+EMA vs raw+EMA: {P.get('lds_k', '?')}/{P.get('lds_n', '?')}, "
        f"mean Δ {P.get('lds_delta', float('nan')):+.3f} (tie). "
        f"A13 primary: null {P.get('a13_null', '?')}/{P.get('a13_null_t', '?')}; "
        f"observed {P.get('a13_obs', '?')}/{P.get('a13_obs_t', '?')}. "
        f"Mean cm: chance {P.get('v2_chance', n['floor_mean']):.2f}; "
        f"raw {P.get('v2_raw_cm', float('nan')):.2f}; "
        f"raw+EMA {P.get('v2_ema_cm', float('nan')):.2f}; "
        f"LDS+EMA {P.get('v2_lds_cm', float('nan')):.2f}.",
        BODY,
    ))
    return items


def legends_v2(n, P):
    L = legends_v1(n)
    cont = P.get("cont") or []
    cont_txt = ", ".join(f"{v:.3f}" for v in cont) if cont else "none"
    # Fig1: HF + swaps
    title, body = L["Fig1_design"]
    L["Fig1_design"] = (
        title,
        body
        + f" <b>v2:</b> HF-only unit set (LEC/MEC/PARA/SUB); non-HF dropped. "
        f"Cohort re-selected on HF counts (two swaps vs v1). "
        f"Containment flags: {cont_txt}.",
    )
    title, body = L["Fig2_validity"]
    L["Fig2_validity"] = (
        title,
        body
        + f" <b>A13 (v2):</b> panel a shows null-at-chance integrity "
        f"{P.get('a13_null', '?')}/{P.get('a13_null_t', '?')}. "
        f"Observed-below-floor {P.get('a13_obs', '?')}/{P.get('a13_obs_t', '?')}; "
        f"{P.get('a13_fail_n', '?')} at-chance cells listed in the supplement only. "
        f"EMA variants inherit the base-method A13 result and are not counted separately.",
    )
    title, body = L["FigS1_latent_d"]
    L["FigS1_latent_d"] = (
        "Figure S1 | Latent-d sweep with extended grid (signed plateau).",
        f"<b>a</b>, Ridge and <b>b</b>, kNN vs latent d (extended grid). "
        f"<b>c</b>, Pre-registered SIGNED rule: improvement 40→80 &lt; 0.01 = stop. "
        f"Signed median Δ (80−40): LDS {P.get('lds_signed', float('nan')):+.3f} "
        f"(no improvement; plateaued), PCA {P.get('pca_signed', float('nan')):+.3f} "
        f"(at the threshold). Absolute median |Δ| "
        f"{P.get('pca_abs', float('nan')):.3f} PCA, {P.get('lds_abs', float('nan')):.3f} LDS "
        f"are session-to-session noise in both directions. "
        f"{P.get('n_capped', '?')} sessions capped below d=80 by floor(n_HF/2). "
        f"v2.1 extends PCA to d=160 where n_HF ≥ 320. "
        f"N = {n['n_ani']}.",
    )
    L["Fig1B_hf_units"] = (
        "Figure 1B | HF units by region and removed non-HF.",
        "Per-session HF counts by region (LEC/MEC/PARA/SUB); non-HF removed shown hatched; "
        "session-level HF stab_frac; containment frac/flag; swap vs v1. "
        f"Primary cohort N = {n['n_ani']} animals / {n['n_sess']} sessions. "
        "Example rate maps remain on Fig 1e (highest SI among stable units).",
    )
    # Fig 6 caption notes the v1→v2 decomposition panel (no separate Fig6b page).
    if "Fig6_answer" in L:
        t6, b6 = L["Fig6_answer"]
        L["Fig6_answer"] = (
            t6,
            b6
            + f" Decomposition panel: unit-set Δ raw+EMA = "
            f"{P.get('unit_ema', float('nan')):+.4f}; cohort swap Δ raw+EMA = "
            f"{P.get('cohort_ema', float('nan')):+.4f}. "
            f"N = {n['n_ani']}.",
        )
    L["Fig8_behaviours"] = (
        "Figure 8 | Secondary behaviours (Phase B, HF-only primary cohort).",
        f"<b>a</b>, Cohort behaviour distributions. <b>b</b>, Every method × target at "
        f"1 = chance (per-animal dots, animal means; Kalman column where applicable). "
        f"<b>c</b>, Direct vs learned derived per animal (analytic greyed). "
        f"<b>d</b>, HD polar error. <b>e</b>, Confusions. <b>f</b>, Selected EMA τ. "
        f"<b>g</b>, Example traces (one row per behaviour). N = {n['n_ani']}.",
    )
    L["FigS5_behaviours"] = (
        "Figure S5 | Behaviour supplement (Phase B).",
        f"Per-target contrasts with sign counts; per-target d-sweeps; categorical nulls; "
        f"class balance/merges; speed rows (250 ms / 1 s / V); Kalman × latent rows at "
        f"Kalman inner-CV d. N = {n['n_ani']}.",
    )
    L["FigS4_failure_modes"] = (
        "Figure S4 | Failure modes and spatial error maps.",
        f"<b>a</b>, Spatial error maps on the whole test block; Ridge row includes +EMA; "
        f"kNN row uses unsmoothed methods. <b>b</b>, Centre-pull slopes (Ridge). "
        f"<b>c</b>, Error CDF / chance (Ridge). <b>d</b>, Jump rate "
        f"(&gt; 20 cm / 50 ms step, Ridge). "
        f"<b>Note:</b> a Kalman decoder observed through too few dimensions "
        f"(d = 2 here) diverges beyond the arena (NE 6.2 in one session under "
        f"Ridge-selected d); the decoder has no boundary — deployment needs an "
        f"observability / minimum-d check and clamp to the arena polygon. "
        f"N = {n['n_ani']}.",
    )
    return L


def _draw_table_fig(df, title, out, name, fontsize=7):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11)
    if df is None or df.empty:
        ax.text(0.02, 0.5, "(empty / missing tidy table)", fontsize=10)
    else:
        show = df.copy()
        for c in show.columns:
            if pd.api.types.is_float_dtype(show[c]):
                show[c] = show[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
            else:
                show[c] = show[c].map(lambda x: "" if pd.isna(x) else str(x))
        tbl = ax.table(cellText=show.values, colLabels=list(show.columns),
                       loc="upper left", cellLoc="left")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(fontsize)
        tbl.scale(1.0, 1.15)
    save(fig, str(out), name)


def render_extra_figs(data_dir: str, figs_dir: str, anon: bool, missing: list) -> None:
    extra = _load_extra(data_dir)
    out = Path(figs_dir)
    out.mkdir(parents=True, exist_ok=True)
    HF_ORDER = ["LEC", "MEC", "PARA", "SUB"]
    HF_COLORS = {"LEC": "#4C78A8", "MEC": "#F58518", "PARA": "#54A24B", "SUB": "#B279A2"}
    try:
        page = extra["page"].copy()
        if page.empty:
            raise RuntimeError("empty data_page_sessions")
        # Stacked bars: HF by region + removed non-HF (hatched)
        fig = plt.figure(figsize=(11, 7.2))
        ax = fig.add_axes([0.08, 0.18, 0.70, 0.72])
        sessions = list(page["session"].astype(str))
        x = np.arange(len(sessions))
        bottoms = np.zeros(len(sessions))
        # parse by_region_HF JSON
        for reg in HF_ORDER:
            heights = []
            for _, row in page.iterrows():
                try:
                    br = json.loads(row["by_region_HF"]) if isinstance(row["by_region_HF"], str) else (row["by_region_HF"] or {})
                except Exception:
                    br = {}
                heights.append(float(br.get(reg, 0) or 0))
            heights = np.asarray(heights, float)
            ax.bar(x, heights, bottom=bottoms, width=0.72, color=HF_COLORS[reg],
                   edgecolor="white", lw=0.4, label=reg)
            bottoms = bottoms + heights
        non = page["n_non_HF_removed"].astype(float).values
        ax.bar(x, non, bottom=bottoms, width=0.72, color="#d0cec8",
               edgecolor="#6e6c66", lw=0.5, hatch="///", label="non-HF removed")
        ax.set_xticks(x)
        ax.set_xticklabels(sessions, rotation=55, ha="right", fontsize=6.5)
        ax.set_ylabel("Units")
        ax.set_title("Fig 1B | HF units by region + removed non-HF", loc="left", fontsize=11)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
        # Right text: stab + containment + SI note
        ax2 = fig.add_axes([0.78, 0.18, 0.20, 0.72])
        ax2.axis("off")
        lines = ["Session notes", ""]
        for _, row in page.iterrows():
            cont = row.get("path_containment_frac")
            flag = "" if bool(row.get("path_containment_pass_qc", True)) else " FLAG"
            stab = row.get("stab_frac_HF")
            lines.append(
                f"{row['session']}: stab={float(stab):.2f}  "
                f"cont={float(cont):.3f}{flag}"
            )
        lines += [
            "",
            "SI / split-half by region:",
            "NA in frozen Phase A",
            "(session HF stab_frac shown).",
            "Example rate maps: Fig 1e",
            "(highest SI among stable).",
        ]
        ax2.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=6.2)
        save(fig, str(out), "Fig1B_hf_units")
    except Exception as exc:
        missing.append(f"Fig1B_hf_units:{exc}")
        _draw_table_fig(pd.DataFrame(), f"Fig1B PLACEHOLDER: {exc}", out, "Fig1B_hf_units")

    try:
        d1 = extra["decomp"]
        d2 = extra["decomp_forms"]
        h = extra["headline"]
        fig = plt.figure(figsize=(11, 10.0))
        ax1 = fig.add_axes([0.04, 0.48, 0.92, 0.46])
        ax1.axis("off")
        ax1.set_title("Fig 6b | v1→v2 decomposition (ridge_norm)", loc="left")
        if not d1.empty:
            show = d1.copy()
            for c in show.columns:
                if pd.api.types.is_float_dtype(show[c]):
                    show[c] = show[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
            tbl = ax1.table(cellText=show.values, colLabels=list(show.columns),
                            loc="upper left", cellLoc="left")
            tbl.auto_set_font_size(False); tbl.set_fontsize(6.2); tbl.scale(1.0, 1.05)
        ax2 = fig.add_axes([0.04, 0.28, 0.92, 0.16])
        ax2.axis("off")
        ax2.set_title("Cohort forms (animal-mean ridge_norm)", loc="left", fontsize=9)
        if not d2.empty:
            show = d2.copy()
            for c in show.columns:
                if pd.api.types.is_float_dtype(show[c]):
                    show[c] = show[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
            tbl = ax2.table(cellText=show.values, colLabels=list(show.columns),
                            loc="upper left", cellLoc="left")
            tbl.auto_set_font_size(False); tbl.set_fontsize(7); tbl.scale(1.0, 1.15)
        # Headline norms: split into three form blocks so nothing clips
        ax3 = fig.add_axes([0.04, 0.04, 0.92, 0.20])
        ax3.axis("off")
        ax3.set_title("Headline (chance / raw / EMA / LDS+EMA) — v2, sensitivity, bridge_hf",
                      loc="left", fontsize=9)
        if not h.empty:
            keep = ["chance_floor_cm", "raw_cm", "raw_EMA_cm", "LDS_EMA_cm",
                    "raw_EMA_norm", "LDS_EMA_norm"]
            sub = h[h.metric.isin(keep)].copy()
            # wide: form x metric
            wide = sub.pivot_table(index="form", columns="metric", values="value", aggfunc="first")
            wide = wide.reindex(columns=[c for c in keep if c in wide.columns])
            show = wide.reset_index()
            for c in show.columns:
                if c != "form" and pd.api.types.is_numeric_dtype(show[c]):
                    show[c] = show[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
            tbl = ax3.table(cellText=show.values, colLabels=list(show.columns),
                            loc="upper left", cellLoc="left")
            tbl.auto_set_font_size(False); tbl.set_fontsize(6.5); tbl.scale(1.0, 1.2)
        save(fig, str(out), "Fig6b_decomposition")
    except Exception as exc:
        missing.append(f"Fig6b_decomposition:{exc}")
        _draw_table_fig(pd.DataFrame(), f"Fig6b PLACEHOLDER: {exc}", out, "Fig6b_decomposition")


def _methods_page(P):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    items = [
        Paragraph("Methods changes vs v1 (Report 2 v2)", H1),
        Paragraph(
            "• Units: HF-only (LEC/MEC/PARA/SUB); RegionConfidence ignored (Region used as given).<br/>"
            "• Cohort: M3 median rule on HF counts → two session swaps vs v1.<br/>"
            f"• Validation: On the v1-cohort sessions, the chance floor of the HF-only run "
            f"({P.get('bridge_chance', float('nan')):.2f} cm) equals v1's (39.2 cm): "
            "targets, trims and splits are unchanged; only the unit set differs.<br/>"
            "• Path containment: reported QC (flag), not exclusion.<br/>"
            "• Latent d: capped at floor(n_HF/2); PCA/LDS extend-d; signed plateau rule "
            "(improvement 40→80 &lt; 0.01 = stop).<br/>"
            "• Decode/features/splits/metrics otherwise match v1 Report 2.",
            BODY,
        ),
        Paragraph("Limitations", H2),
        Paragraph(
            f"RegionConfidence ignored. Containment flags on "
            f"{len(P.get('cont') or [])} sessions "
            f"({', '.join(f'{v:.3f}' for v in (P.get('cont') or [])) or 'none'}; decoded, flagged). "
            f"{P.get('a13_fail_n', '?')}/{P.get('a13_obs_t', '?')} decoder cells at chance (kept). "
            f"d unit-limited ({P.get('n_capped', '?')} sessions capped below d=80). "
            "Two animals contribute one session each. "
            "A Kalman decoder observed through too few dimensions (d = 2) can diverge "
            "beyond the arena — require minimum-d / observability check and clamp to the "
            "arena polygon. Nonlinear dynamics proper remains untested.",
            BODY,
        ),
        Paragraph("Appendix conventions", H2),
        Paragraph(
            "Captions sit directly under each figure. All cohort summaries are the mean "
            "over animals of each animal's per-session median. Normalized error = median "
            "Euclidean error / chance floor (train-mean position). Contrasts report "
            "animal-level sign counts, no p-values. Anonymised PDFs replace session and "
            "animal IDs with codes from data_meta.json.",
            BODY,
        ),
    ]
    f = Frame(M, M, W - 2 * M, H - 2 * M, showBoundary=0)
    f.addFromList(items, c)
    c.setFont(FONT, 6.5)
    c.setFillColor(colors.HexColor("#8f8d87"))
    c.drawRightString(W - M, 8 * mm, "Report 2 v2 · HF-only · internal draft")
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def _a13_page(extra, P, anon: bool):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    a13s = extra.get("a13_sum")
    a13f = extra.get("a13_fail")
    txt_sum = a13s.to_string(index=False) if a13s is not None and not a13s.empty else "(missing)"
    txt_fail = a13f.to_string(index=False) if a13f is not None and not a13f.empty else "(none)"
    items = [
        Paragraph("Figure 2 supplement | A13 two-line summary + cells", H1),
        Paragraph(
            f"null-at-chance (integrity): {P.get('a13_null', '?')}/{P.get('a13_null_t', '?')}<br/>"
            f"observed-below-floor: {P.get('a13_obs', '?')}/{P.get('a13_obs_t', '?')}<br/>"
            f"Sensitivity form: {P.get('sens_ema', float('nan')):.3f} / "
            f"{P.get('sens_lds', float('nan')):.3f} (raw+EMA / LDS+EMA).",
            BODY,
        ),
        Paragraph(f"<font face='Courier' size='7'>{txt_sum.replace(chr(10), '<br/>')}</font>", BODY),
        Paragraph("Observed ≥ floor (kept):", H2),
        Paragraph(f"<font face='Courier' size='6.5'>{txt_fail.replace(chr(10), '<br/>')}</font>", BODY),
    ]
    f = Frame(M, M, W - 2 * M, H - 2 * M, showBoundary=0)
    f.addFromList(items, c)
    c.setFont(FONT, 6.5)
    c.setFillColor(colors.HexColor("#8f8d87"))
    c.drawRightString(W - M, 8 * mm, "Report 2 v2 · HF-only · internal draft")
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def _divider(title):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setFont(BOLD, 16)
    c.drawCentredString(W / 2, H / 2, title)
    c.setFont(FONT, 8)
    c.setFillColor(colors.HexColor("#8f8d87"))
    c.drawCentredString(W / 2, H / 2 - 18, "Report 2 v2 · HF-only · internal draft")
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def _load_fig_page(figs_dir, name):
    """Return (page, width, height) or None."""
    for ext in (".pdf", ".png"):
        p = os.path.join(figs_dir, name + ext)
        if not os.path.isfile(p):
            continue
        if ext == ".pdf":
            fig = PdfReader(p).pages[0]
            return fig, float(fig.mediabox.width), float(fig.mediabox.height)
        # PNG-only is treated as absent for the required-pages audit
        # (build prefers the PDF sibling). Keep a tiny stand-in only for
        # non-required diagnostics — callers should prefer PDF.
        return None
    return None


def _add_fig_page(writer, figs_dir, name, L):
    loaded = _load_fig_page(figs_dir, name)
    if loaded is None:
        return False
    fig, fw, fh = loaded

    # Fig 6: stack the v1→v2 decomposition panel under the answer card.
    decomp = None
    if name == "Fig6_answer":
        decomp = _load_fig_page(figs_dir, "Fig6b_decomposition")

    title, body = L.get(name, (name, ""))
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    if decomp is None:
        s = min((W - 2 * M) / fw, 1.0 * (H * 0.58) / fh)
        fig_bottom = H - M - fh * s - 2 * mm
        frame = Frame(M, M, W - 2 * M, fig_bottom - M - 7 * mm, showBoundary=0,
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        frame.addFromList([Paragraph(title, H2), Paragraph(body, LEG)], c)
        c.setFont(FONT, 6.5)
        c.setFillColor(colors.HexColor("#8f8d87"))
        c.drawRightString(W - M, 8 * mm, "Report 2 v2 · HF-only · internal draft")
        c.save()
        buf.seek(0)
        page = PdfReader(buf).pages[0]
        page.merge_transformed_page(
            fig, Transformation().scale(s).translate((W - fw * s) / 2, fig_bottom),
        )
        writer.add_page(page)
        return True

    dfig, dw, dh = decomp
    # Main card ~52% of page height; decomp strip ~22%; caption below.
    s_main = min((W - 2 * M) / fw, (H * 0.48) / fh)
    s_dec = min((W - 2 * M) / dw, (H * 0.22) / dh)
    main_bottom = H - M - fh * s_main - 2 * mm
    dec_bottom = main_bottom - dh * s_dec - 3 * mm
    frame = Frame(M, M, W - 2 * M, max(20 * mm, dec_bottom - M - 5 * mm),
                  showBoundary=0, leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    frame.addFromList([Paragraph(title, H2), Paragraph(body, LEG)], c)
    c.setFont(FONT, 6.5)
    c.setFillColor(colors.HexColor("#8f8d87"))
    c.drawRightString(W - M, 8 * mm, "Report 2 v2 · HF-only · internal draft")
    c.save()
    buf.seek(0)
    page = PdfReader(buf).pages[0]
    page.merge_transformed_page(
        fig, Transformation().scale(s_main).translate((W - fw * s_main) / 2, main_bottom),
    )
    page.merge_transformed_page(
        dfig, Transformation().scale(s_dec).translate((W - dw * s_dec) / 2, dec_bottom),
    )
    writer.add_page(page)
    return True


def build(figs_dir: str, out_pdf: str, data_dir: str, *, anon: bool = False) -> dict:
    n = numbers(data_dir)
    # inject plateau from meta if numbers() didn't pick it
    if not n.get("plateau"):
        n["plateau"] = (n.get("meta") or {}).get("plateau") or {}
    extra = _load_extra(data_dir)
    P = _prose(extra, n)
    missing = []

    # ensure extras rendered (Fig1B; Fig6 decomp folded into Fig6 page, not separate)
    render_extra_figs(data_dir, figs_dir, anon, missing)

    L = legends_v2(n, P)
    writer = PdfWriter()

    # story
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    items = story_v2(n, P)
    frame = Frame(M, M, W - 2 * M, H - 2 * M, showBoundary=0)
    frame.addFromList(items, c)
    c.setFont(FONT, 6.5)
    c.setFillColor(colors.HexColor("#8f8d87"))
    c.drawRightString(W - M, 8 * mm, "Report 2 v2 · HF-only · internal draft")
    c.save()
    buf.seek(0)
    for p in PdfReader(buf).pages:
        writer.add_page(p)

    # Required ≤16-page set (page_manifest.REQUIRED_PAGES). Fig6b decomp is
    # a panel on Fig 6 (not its own page). Fig 8 + S5 come from Phase B tidy.
    fig_stems = [stem for _name, stem in REQUIRED_PAGES if stem is not None]
    for stem in fig_stems:
        ok = _add_fig_page(writer, figs_dir, stem, L)
        if not ok:
            # name the display page, not only the stem
            page_name = next(n for n, s in REQUIRED_PAGES if s == stem)
            missing.append(f"{page_name}: absent ({stem})")
    writer.add_page(_methods_page(P))

    Path(out_pdf).parent.mkdir(parents=True, exist_ok=True)
    with open(out_pdf, "wb") as f:
        writer.write(f)

    # Required-pages manifest: fail naming the page if absent or placeholder.
    present_missing = list(missing)
    for fail in missing_required_pages(figs_dir):
        if fail not in present_missing:
            present_missing.append(fail)
    if not P.get("ema_k"):
        if "story_v2_takeaways:missing_addendum_contrasts" not in present_missing:
            present_missing.append("story_v2_takeaways:missing_addendum_contrasts")

    n_pages = len(writer.pages)
    if n_pages > 16:
        present_missing.append(f"page_count:{n_pages}>16")

    audit_ok = True
    try:
        from analysis.real_quadrant.report.number_audit import audit
        fails = audit(Path(data_dir), pdf=Path(out_pdf))
        audit_ok = len(fails) == 0
        if fails:
            present_missing.append("number_audit:" + ";".join(fails))
    except Exception as exc:
        audit_ok = False
        present_missing.append(f"number_audit_exc:{exc}")

    if present_missing:
        raise SystemExit(
            "REQUIRED PAGES / AUDIT FAILED:\n  - " + "\n  - ".join(present_missing)
        )

    summary = {
        "out_pdf": out_pdf,
        "n_pages": n_pages,
        "page_set": required_page_names(),
        "missing": present_missing,
        "audit_ok": audit_ok,
        "prose": {k: P.get(k) for k in (
            "unit_ema", "unit_lds", "cohort_ema", "cohort_lds",
            "ema_k", "lds_k", "pca_k", "dm_k", "knn_k",
            "a13_null", "a13_obs", "bridge_chance", "pca_signed", "lds_signed",
        )},
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--figs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anon", action="store_true")
    a = ap.parse_args()
    summary = build(a.figs, a.out, a.data, anon=a.anon)
    out_root = Path(a.out).parent
    # merge into BUILD_SUMMARY
    prev = {}
    sp = out_root / "BUILD_SUMMARY.json"
    if sp.is_file():
        prev = json.loads(sp.read_text())
    tag = "anon" if a.anon else "named"
    prev[tag] = summary
    # union missing
    miss = list(dict.fromkeys(
        list(prev.get("missing") or []) + list(summary.get("missing") or [])
        + list((prev.get("named") or {}).get("missing") or [])
        + list((prev.get("anon") or {}).get("missing") or [])
    ))
    prev["missing"] = miss
    prev["audit_ok"] = bool(summary.get("audit_ok")) and bool((prev.get("named") or {}).get("audit_ok", True))
    sp.write_text(json.dumps(prev, indent=2, default=str) + "\n")
    print("wrote", a.out, "pages", summary["n_pages"], "missing", summary["missing"])


if __name__ == "__main__":
    main()
