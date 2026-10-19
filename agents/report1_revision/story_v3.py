"""Hand-written story page for Report 1 revision (two arms, one study).

k = 10 and n = 10 sessions / 6 animals stated once in the header.
Each numbered point has its own matched-arm number. No blank slots.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Frame, Paragraph
from reportlab.pdfgen import canvas

from agents.quadrant_n5.figures import build_story as BS

W, H = A4
M = 15 * mm
N5_TAG = "quadrant-n5-figures-v1"
REPO = Path(__file__).resolve().parents[2]
AGG = REPO / "outputs" / "report1_revision" / "aggregates"

BODY = ParagraphStyle(
    "b3", fontName=BS.FONT, fontSize=8.6, leading=11.6, spaceAfter=4.5,
)
H1 = ParagraphStyle(
    "h13", fontName=BS.BOLD, fontSize=13.5, leading=16.5, spaceAfter=6,
)
H2 = ParagraphStyle(
    "h23", fontName=BS.BOLD, fontSize=9.6, leading=12.5, spaceBefore=5, spaceAfter=3,
)
SM = ParagraphStyle(
    "s3", fontName=BS.FONT, fontSize=6.8, leading=8.8,
    textColor=colors.HexColor("#52514e"),
)


def _fmt(mean: float, sd: float, n_neg: int, n: int = 10) -> str:
    sign = "−" if mean < 0 else ("+" if mean > 0 else "")
    return f"{sign}{abs(mean):.1f} ± {sd:.1f} cm, {n_neg}/{n}"


def _contrast(dec: str, name: str) -> str:
    signs = pd.read_csv(AGG / "data_contrast_signs.csv")
    row = signs[(signs.decoder == dec) & (signs.contrast == name)].iloc[0]
    return _fmt(
        float(row.mean_delta_session), float(row.sd_delta_session),
        int(row.n_neg_sessions),
    )


def _matched_numbers() -> dict:
    err = pd.read_csv(AGG / "data_errors.csv")
    lat = pd.read_csv(AGG / "data_latency.csv")
    pull = pd.read_csv(AGG / "data_center_pull.csv")
    jump = pd.read_csv(AGG / "data_jump_rate.csv")
    sec = pd.read_csv(AGG / "data_secondary.csv")
    sec = sec[~sec.rep.str.endswith("_derived")]

    def med_norm(tgt, dec="ridge", rep="lds"):
        v = sec[(sec.target == tgt) & (sec.decoder == dec) & (sec.rep == rep)][
            "normalized_error"
        ]
        return float(v.median()), int((v < 1).sum())

    wide_r = err.pivot(index="unit", columns="rep", values="ridge")
    causal = (wide_r["lds"] - wide_r["gpfa"])
    hd_med, hd_n = med_norm("head_direction")
    acc_med, acc_n = med_norm("acceleration")
    return {
        "lds_pca_r": _contrast("ridge", "lds_minus_pca"),
        "lds_pca_k": _contrast("knn", "lds_minus_pca"),
        "dm_pca_r": _contrast("ridge", "dm_minus_pca"),
        "dm_pca_k": _contrast("knn", "dm_minus_pca"),
        "hist_r": _contrast("ridge", "raw_lag_minus_raw"),
        "dyn_r": _contrast("ridge", "lds_minus_raw_lag"),
        "dyn_k": _contrast("knn", "lds_minus_raw_lag"),
        "pca_raw_r": _contrast("ridge", "pca_minus_raw"),
        "pca_raw_k": _contrast("knn", "pca_minus_raw"),
        "lat_lds": float(lat[lat.rep == "lds"]["mean_ms"].median()),
        "lat_dm": float(lat[lat.rep == "dm"]["mean_ms"].median()),
        "lat_pca": float(lat[lat.rep == "pca"]["mean_ms"].median()),
        "causal_r": _fmt(float(causal.mean()), float(causal.std()), int((causal < 0).sum())),
        "pull_lds": float(
            pull[(pull.rep == "lds") & (pull.decoder == "ridge")]["slope"].median()
        ),
        "pull_pca": float(
            pull[(pull.rep == "pca") & (pull.decoder == "ridge")]["slope"].median()
        ),
        "jump_lds_k": 100 * float(
            jump[(jump.rep == "lds") & (jump.decoder == "knn")]["jump_rate"].median()
        ),
        "jump_pca_k": 100 * float(
            jump[(jump.rep == "pca") & (jump.decoder == "knn")]["jump_rate"].median()
        ),
        "jump_lds_r": 100 * float(
            jump[(jump.rep == "lds") & (jump.decoder == "ridge")]["jump_rate"].median()
        ),
        "hd_med": hd_med,
        "hd_n": hd_n,
        "acc_med": acc_med,
        "acc_n": acc_n,
        "gain_lds": float((err[err.rep == "lds"]["ridge"] - err[err.rep == "lds"]["knn"]).median()),
        "gain_pca": float((err[err.rep == "pca"]["ridge"] - err[err.rep == "pca"]["knn"]).median()),
    }


def story_paragraphs(n: dict, st: dict) -> list:
    r, k = n["mean_r"], n["mean_k"]
    mt = n["meta"]
    m = _matched_numbers()
    p8 = n.get("p8") or {}

    P = []
    P.append(Paragraph(
        "Temporal state, not static geometry: the representation quadrant "
        "for realtime position decoding — a paired N = 5 probe-track arm "
        "and a lab-matched simulation arm",
        H1,
    ))
    P.append(Paragraph(
        f"Quadrant N = 5 · config {mt['config_sha256'][:8]} · "
        f"seeds {mt['seeds_code_sha'][:8]} / reports {mt['report_code_sha'][:8]} · "
        f"tag {N5_TAG} · lab-matched arm: k = 10 subsamples, n = 10 sessions / "
        f"6 animals (median over k per session, then across sessions) · "
        f"simulated data · internal draft",
        SM,
    ))

    P.append(Paragraph("The question", H2))
    P.append(Paragraph(
        "Which aspects of population structure must a neural representation "
        "preserve for accurate, stable and realtime-deployable decoding of "
        "position? We compared four classes of representation on two axes "
        "(linear vs nonlinear, static vs dynamic) under one frozen pipeline: "
        "the same spikes, 250 ms causal windows every 50 ms, the same "
        "contiguous train/test split with purge gaps, the same decoder and "
        "the same hyperparameter-selection rule. Only the representation "
        "changed. The N = 5 arm uses five independent simulations on the "
        "frozen probe-track population. The lab-matched arm asks the same "
        "quadrant question after subsampling each session to its lab MEC+SUB "
        "unit counts on the Report 2 v2 high-fidelity cohort, and extends "
        "decoding to the §10 target set (wall, speed, acceleration, head "
        "direction as movement direction, movement state).",
        BODY,
    ))

    P.append(Paragraph("How we got to the answer", H2))
    fails = n["a13_fail_rows"]
    n_aud = n.get("n_audit", 15)
    if fails:
        ftxt = (
            f"{BS.num_word(n_aud, capitalize=True)} audit checks passed in every "
            f"N = 5 seed except the time-shift null in "
            f"{BS.count_noun(len(fails), 'cell')}. "
        )
    else:
        ftxt = f"All {BS.num_word(n_aud)} audit checks passed in every N = 5 seed. "
    P.append(Paragraph(
        "Before interpreting any difference we tested whether the comparison "
        "was fair (Fig. 2). " + ftxt +
        "On the lab-matched arm the same A13 null (20 circular label shifts) "
        "leaves three method×unit cells below the −2 cm line — GPFA twice and "
        "LDS once, all in one session — marked unreliable and kept in the "
        "primary table. Causal replay reproduces offline predictions for every "
        "causal method; GPFA is offline only.",
        BODY,
    ))
    if p8.get("has"):
        P.append(Paragraph(
            f"We pressure-tested the N = 5 kNN result (Phase 8). Excluding the "
            f"last 30 s of training changed LDS+kNN by &lt; 2 cm ({p8['excl_k']}/5); "
            f"neighbours lay a median {p8['nbr_lo']:.0f}–{p8['nbr_hi']:.0f} s away "
            f"({p8['nbr_k']}/5 &gt; 60 s); LDS beat PCA on atypical samples "
            f"({p8['strata_k']}/5). With CV-selected d on grid and border cells "
            f"(criterion 4′), LDS+kNN beat PCA+kNN in {p8['crit4p_k']}/5 seeds "
            f"({p8['crit4p_lo']:.1f}–{p8['crit4p_hi']:.1f} cm).",
            BODY,
        ))

    P.append(Paragraph("The answer", H2))
    P.append(Paragraph(
        f"<b>1. Dynamics is the axis that matters.</b> On N = 5, LDS beat PCA "
        f"in {n['r_lds_pca_k']}/5 seeds ({n['r_lds_pca']}, Ridge). History alone "
        f"helped ({n['r_raw_lag_raw']}, {n['r_raw_lag_raw_k']}/5), and the Kalman "
        f"state improved on history ({n['r_lds_raw_lag']}, {n['r_lds_raw_lag_k']}/5; "
        f"kNN {n['k_lds_raw_lag']}, {n['k_lds_raw_lag_k']}/5). Matched arm: "
        f"LDS − PCA Ridge {m['lds_pca_r']}; history Raw+hist − Raw "
        f"{m['hist_r']}; dynamics beyond history LDS − Raw+hist "
        f"{m['dyn_r']} (kNN {m['dyn_k']}).",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>2. Static nonlinear geometry gives little — except under kNN "
        f"once unit counts match the lab.</b> On N = 5, DM and PCA were a tie "
        f"({n['r_dm_pca']}, Ridge; {n['k_dm_pca']}, kNN). Matched arm: DM − PCA "
        f"Ridge {m['dm_pca_r']}, still near zero, but under kNN DM edges PCA "
        f"({m['dm_pca_k']}) where N = 5 was a tie.",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>3. Nonlinearity in the readout of the dynamic state.</b> On N = 5, "
        f"kNN lowered LDS error by {n['gain_lds']:.1f} cm vs {n['gain_pca']:.1f} cm "
        f"for PCA ({n['gain_k']}/5). Matched arm: median Ridge−kNN gain is "
        f"{m['gain_lds']:.1f} cm on LDS and {m['gain_pca']:.1f} cm on PCA.",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>4. The mechanism is robustness to recording.</b> With ground-truth "
        f"spikes every representation reached {n['gt_k_lo']:.1f}–{n['gt_k_hi']:.1f} cm "
        f"under kNN. Sorting raised kNN error by {n['pen_k']['pca']:.0f} cm for PCA "
        f"and only {n['pen_k']['lds']:.0f} cm for LDS. Matched arm reports the "
        f"sorted-only contrast: LDS − PCA Ridge {m['lds_pca_r']}.",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>5. Reduction alone can hurt the linear readout.</b> On N = 5, "
        f"PCA − raw Ridge {n['r_pca_raw']} ({n['r_pca_raw_pos']}/5 worse) while "
        f"helping kNN ({n['k_pca_raw']}, {n['k_pca_raw_k']}/5). Matched arm: "
        f"PCA − Raw Ridge {m['pca_raw_r']}; under kNN PCA − Raw {m['pca_raw_k']}.",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>6. It is deployable.</b> On N = 5, PCA, DM and LDS each cost under "
        f"{max(n['lds_p99'], n['dm_p99']):.2f} ms p99 per 50 ms update. Matched "
        f"arm (batch-amortized mean transform ms / eval step): LDS "
        f"{m['lat_lds']:.2f} ms, DM {m['lat_dm']:.2f} ms, PCA {m['lat_pca']:.3f} ms — "
        f"all ≪ 50 ms. Causal LDS pays {m['causal_r']} relative to offline GPFA "
        f"(Ridge; positive = LDS worse).",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>7. Failure mode: centre-pull and jumps.</b> "
        f"{n['pull']['cause_short_a']}; {n['pull']['cause_short_b']}. Matched "
        f"arm centre-pull slopes (Ridge, d_pred ~ slope × d_true): LDS "
        f"{m['pull_lds']:.2f}, PCA {m['pull_pca']:.2f}. Jump rates (&gt; 20 cm "
        f"step): LDS kNN {m['jump_lds_k']:.1f}%, PCA kNN {m['jump_pca_k']:.1f}%; "
        f"LDS Ridge {m['jump_lds_r']:.2f}%.",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>8. Beyond position.</b> Matched arm secondary targets on the "
        f"1 = chance scale (LDS Ridge): head direction — labelled movement "
        f"direction, with sim cells tuned to it — reaches "
        f"{m['hd_med']:.2f} ({m['hd_n']}/10 below chance) and is the positive "
        f"control. Acceleration sits at chance by construction "
        f"({m['acc_med']:.2f}, {m['acc_n']}/10 below 1). Wall, speed and "
        f"movement state beat chance under direct decode; derived-from-decoded "
        f"baselines are weaker (Fig. 6).",
        BODY,
    ))

    P.append(Paragraph("In one sentence", H2))
    P.append(Paragraph(
        "Across both arms, linear dynamics — not static nonlinear geometry — "
        "is what a lab-scale MEC+SUB population needs for realtime position "
        "decoding, with kNN amplifying the dynamic advantage once unit counts "
        "match the lab.",
        BODY,
    ))

    P.append(Paragraph("What this does not show", H2))
    P.append(Paragraph(
        "The N = 5 arm is not unit-count-matched to lab and is not a sim↔lab "
        "contrast. The lab MEC+SUB recompute (Fig. 7) is still running. "
        "HD here is movement direction, not compass head direction. "
        "Acceleration is near chance by construction of the target.",
        BODY,
    ))

    P.append(Paragraph("Next", H2))
    P.append(Paragraph(
        "Fill Fig. 7 when r1labhf finishes; complete secondary A13 pass counts "
        "from r1a13sec; then freeze the revision draft.",
        BODY,
    ))
    return P


def render_story_pages(n: dict, st: dict) -> list:
    items = story_paragraphs(n, st)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    frame = Frame(M, M, W - 2 * M, H - 2 * M, showBoundary=0)
    pages = []
    remaining = items
    while remaining:
        c = canvas.Canvas(buf if not pages else io.BytesIO(), pagesize=A4)
        # reuse pattern from prior story_v3
        from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame as F2
        break
    # Simple multi-frame fill
    from reportlab.platypus import SimpleDocTemplate

    out_buf = io.BytesIO()
    doc = SimpleDocTemplate(
        out_buf, pagesize=A4,
        leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M,
    )
    doc.build(items)
    reader = PdfReader(io.BytesIO(out_buf.getvalue()))
    return list(reader.pages)
