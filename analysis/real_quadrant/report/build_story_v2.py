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
    ):
        p = d / name
        out[key] = pd.read_csv(p) if p.is_file() else pd.DataFrame()
    plat_p = d / "data_plateau.json"
    out["plateau"] = json.loads(plat_p.read_text()) if plat_p.is_file() else {}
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
        "Report 2 v2 (draft): hippocampal-formation units only — "
        "every Report 2 conclusion holds on the HF-only unit set",
        H1,
    ))
    cfg = (mt.get("config_sha256") or "")[:8]
    code = (mt.get("git_sha") or "")[:8]
    items.append(Paragraph(
        f"Report 2 v2 · HF-only (LEC/MEC/PARA/SUB) · room A · config {cfg} · code {code} "
        f"· internal draft · not for distribution",
        SM,
    ))

    items.append(Paragraph("Three takeaways", H2))
    items.append(Paragraph(
        f"<b>(1)</b> Every Report 2 conclusion holds when decoding from hippocampal-formation "
        f"units only.",
        BODY,
    ))
    items.append(Paragraph(
        f"<b>(2)</b> Removing non-HF units costs about 0.03 normalized error (~1.2 cm) on the "
        f"same sessions (exact unit-set Δ raw+EMA = "
        f"{P.get('unit_ema', float('nan')):+.4f}); the cohort re-selection changes almost "
        f"nothing (Δ raw+EMA = {P.get('cohort_ema', float('nan')):+.4f}).",
        BODY,
    ))
    items.append(Paragraph(
        f"<b>(3)</b> Time still matters more than geometry: smoothing helps in "
        f"{P.get('ema_k', '?')}/{P.get('ema_n', '?')} animals; a dynamic latent model only "
        f"ties it; compression adds nothing.",
        BODY,
    ))

    items.append(Paragraph("v1 → v2 decomposition", H2))
    items.append(Paragraph(
        f"Unit set (same 10 sessions, all units → HF-only), normalized error: "
        f"raw+EMA {P.get('unit_ema', float('nan')):+.4f} (~+0.03); "
        f"LDS+EMA {P.get('unit_lds', float('nan')):+.4f}. "
        f"Cohort swap (v2 − v1-cohort-HF): raw+EMA {P.get('cohort_ema', float('nan')):+.4f} (~0); "
        f"LDS+EMA {P.get('cohort_lds', float('nan')):+.4f} (~+0.01).",
        BODY,
    ))

    items.append(Paragraph("The answer (HF-only cohort)", H2))
    items.append(Paragraph(
        f"Temporal integration helps in every animal (raw+EMA &lt; raw, "
        f"{P.get('ema_k', '?')}/{P.get('ema_n', '?')}). "
        f"LDS+EMA vs raw+EMA: {P.get('lds_k', '?')}/{P.get('lds_n', '?')} animals, "
        f"mean Δ {P.get('lds_delta', float('nan')):+.3f} (below the 0.01 threshold — a tie, as in v1). "
        f"PCA vs raw {P.get('pca_k', '?')}/{P.get('pca_n', '?')} better "
        f"({P.get('pca_worse', '?')} worse); DM vs raw {P.get('dm_k', '?')}/{P.get('dm_n', '?')} better "
        f"({P.get('dm_worse', '?')} worse). "
        f"kNN vs Ridge on raw: {P.get('knn_k', '?')}/{P.get('knn_n', '?')} "
        f"(the v1 kNN advantage shrank). "
        f"Mean cm: chance {P.get('v2_chance', n['floor_mean']):.2f}; "
        f"raw {P.get('v2_raw_cm', float('nan')):.2f}; "
        f"raw+EMA {P.get('v2_ema_cm', float('nan')):.2f}; "
        f"LDS+EMA {P.get('v2_lds_cm', float('nan')):.2f}.",
        BODY,
    ))

    items.append(Paragraph("A13 / plateau", H2))
    items.append(Paragraph(
        f"A13: null at chance {P.get('a13_null', '?')}/{P.get('a13_null_t', '?')}; "
        f"observed below floor {P.get('a13_obs', '?')}/{P.get('a13_obs_t', '?')}; "
        f"{P.get('a13_fail_n', '?')} cells listed (kept in primary). "
        f"Sensitivity form (drop at-chance session): raw+EMA / LDS+EMA = "
        f"{P.get('sens_ema', float('nan')):.3f} / {P.get('sens_lds', float('nan')):.3f} — "
        f"same conclusions. "
        f"Signed median Δ (d=80−40): LDS {P.get('lds_signed', float('nan')):+.3f} "
        f"(no improvement; plateaued), PCA {P.get('pca_signed', float('nan')):+.3f} "
        f"(at the threshold).",
        BODY,
    ))

    items.append(Paragraph("What this does not show", H2))
    cont = P.get("cont") or []
    cont_txt = ", ".join(f"{v:.3f}" for v in cont) if cont else "none"
    items.append(Paragraph(
        f"RegionConfidence ignored (Region used as given). Containment flags on "
        f"{len(cont)} sessions ({cont_txt}; decoded, flagged). "
        f"d unit-limited ({P.get('n_capped', '?')} sessions capped below d=80 by floor(n_HF/2)). "
        f"Two animals contribute one session each. Behaviours and cell-type figure not yet "
        f"included. Position-only; Phase B pending.",
        BODY,
    ))

    items.append(Paragraph("Next", H2))
    items.append(Paragraph(
        "Phase B behaviours (code ready, ~3 h). Fig 1B cell types (full). Fig 8. "
        "Full figure set polish. Report 1 mirror.",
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
        "Figure 1B (lite) | HF units by region and removed non-HF.",
        "Per-session HF counts by region; non-HF removed; session-level HF stab_frac; "
        "containment frac/flag; swap vs v1. SI / split-half by region: NA in frozen Phase A "
        "(session stab_frac shown). Example rate maps remain on Fig 1e (highest SI among "
        "stable units).",
    )
    L["Fig6b_decomposition"] = (
        "Figure 6b | v1 → v2 decomposition.",
        f"Per-session all-units vs HF-only (ridge_norm; raw+EMA / LDS+EMA) and cohort-level "
        f"v2 vs v1-cohort-HF. Unit-set Δ raw+EMA = {P.get('unit_ema', float('nan')):+.4f}; "
        f"LDS+EMA = {P.get('unit_lds', float('nan')):+.4f}. "
        f"Cohort swap Δ raw+EMA = {P.get('cohort_ema', float('nan')):+.4f}; "
        f"LDS+EMA = {P.get('cohort_lds', float('nan')):+.4f}. "
        f"Headline also shows sensitivity and bridge_hf rows.",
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
        ax.set_title("Fig 1B (lite) | HF units by region + removed non-HF", loc="left", fontsize=11)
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
            "Two animals contribute one session each. Behaviours and cell-type figure not yet "
            "included.",
            BODY,
        ),
        Paragraph("Next steps", H2),
        Paragraph(
            "Phase B behaviours (code ready, ~3 h). Fig 1B cell types. Fig 8. "
            "Full figure set. Report 1 mirror.",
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


def _add_fig_page(writer, figs_dir, name, L):
    fig_path = None
    for ext in (".pdf", ".png"):
        p = os.path.join(figs_dir, name + ext)
        if os.path.isfile(p):
            fig_path = p
            break
    if fig_path is None:
        return False
    if fig_path.endswith(".pdf"):
        fig = PdfReader(fig_path).pages[0]
        fw, fh = float(fig.mediabox.width), float(fig.mediabox.height)
    else:
        # raster fallback via placeholder text page
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=A4)
        c.setFont(FONT, 10)
        c.drawString(M, H / 2, f"(PNG-only figure {name}; see figures dir)")
        c.save()
        buf.seek(0)
        fig = PdfReader(buf).pages[0]
        fw, fh = W, H * 0.5

    title, body = L.get(name, (name, ""))
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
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


def build(figs_dir: str, out_pdf: str, data_dir: str, *, anon: bool = False) -> dict:
    n = numbers(data_dir)
    # inject plateau from meta if numbers() didn't pick it
    if not n.get("plateau"):
        n["plateau"] = (n.get("meta") or {}).get("plateau") or {}
    extra = _load_extra(data_dir)
    P = _prose(extra, n)
    missing = []

    # ensure extras rendered
    render_extra_figs(data_dir, figs_dir, anon, missing)
    if not P.get("ema_k"):
        missing.append("story_v2_takeaways:missing_addendum_contrasts")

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

    main = [
        "Fig1_design", "Fig1B_hf_units", "Fig2_validity",
        "Fig3_quadrant_answer", "Fig4_mechanism", "Fig5_deployability",
        "Fig6_answer", "Fig6b_decomposition", "Fig7_trajectories",
    ]
    supp = [
        "FigS1_latent_d", "FigS2_a13_full",
        "FigS3_trajectories_ridge", "FigS3_trajectories_knn",
        "FigS4_failure_modes", "FigS5_phase8",
    ]
    for name in main:
        ok = _add_fig_page(writer, figs_dir, name, L)
        if not ok:
            missing.append(name)
            writer.add_page(_divider(f"Missing: {name}"))
        if name == "Fig2_validity":
            writer.add_page(_a13_page(extra, P, anon))

    writer.add_page(_divider("Supplementary"))
    for name in supp:
        ok = _add_fig_page(writer, figs_dir, name, L)
        if not ok:
            missing.append(name)
            writer.add_page(_divider(f"Missing: {name}"))

    writer.add_page(_methods_page(P))

    Path(out_pdf).parent.mkdir(parents=True, exist_ok=True)
    with open(out_pdf, "wb") as f:
        writer.write(f)

    # presence checklist for addendum items
    required = [
        "story_v2_takeaways", "Fig1B_hf_units", "Fig6b_decomposition",
        "Fig1_design", "Fig2_validity", "Fig3_quadrant_answer", "FigS1_latent_d",
    ]
    present_missing = [m for m in missing if any(r in m for r in required)]
    # also check files
    for r in ("Fig1B_hf_units", "Fig6b_decomposition"):
        if not any(os.path.isfile(os.path.join(figs_dir, r + e)) for e in (".pdf", ".png")):
            present_missing.append(r)

    audit_ok = True
    try:
        from analysis.real_quadrant.report.number_audit import audit
        fails = audit(Path(data_dir))
        audit_ok = len(fails) == 0
        if fails:
            present_missing.append("number_audit:" + ";".join(fails))
    except Exception as exc:
        audit_ok = False
        present_missing.append(f"number_audit_exc:{exc}")

    summary = {
        "out_pdf": out_pdf,
        "n_pages": len(writer.pages),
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
