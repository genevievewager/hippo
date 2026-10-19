"""Story page for figure-plan v3 layout correction.

Restores the N=5 prose voice (The question / How we got… / The answer
numbered / In one sentence / What this does not show / Next experiment)
and extends each section with the lab-matched arm. No bullet list, no
pre-registration boilerplate. Drops frozen figure-set sha256.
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
AGG_SIGNS = REPO / "outputs" / "report1_revision" / "aggregates" / "data_contrast_signs.csv"

BODY = ParagraphStyle(
    "b3", fontName=BS.FONT, fontSize=8.6, leading=11.6, spaceAfter=4.5,
)
H1 = ParagraphStyle(
    "h13", fontName=BS.BOLD, fontSize=14, leading=17.5, spaceAfter=6,
)
H2 = ParagraphStyle(
    "h23", fontName=BS.BOLD, fontSize=9.6, leading=12.5, spaceBefore=5, spaceAfter=3,
)
SM = ParagraphStyle(
    "s3", fontName=BS.FONT, fontSize=6.8, leading=8.8,
    textColor=colors.HexColor("#52514e"),
)


def _matched_status_phrase(st: dict) -> str:
    label = st.get("pending_label", "pending, k = 0")
    n_sess = st.get("n_sessions_with_any", 0)
    n_cohort = st.get("n_cohort", 10)
    if st.get("full_grid"):
        return f"{label}; median over k = 0–9"
    k_full = st.get("k_full_cohort")
    if k_full is not None:
        return (
            f"at k = {k_full} "
            f"({n_cohort}/{n_cohort} sessions complete)"
        )
    return (
        f"{label} "
        f"({n_sess}/{n_cohort} sessions with any finished unit; "
        f"no full-cohort k yet)"
    )


def _matched_contrast_slots(st: dict) -> dict[str, str]:
    """Fill story number slots from aggregate tidy tables when full grid."""
    empty = (
        "On the lab-matched arm the same contrast will be reported as "
        "mean ± SD across sessions at k = 10, with a sign count "
        "k<sub>sign</sub>/10 (slots: Δ = ____ ± ____ cm, ____/10)."
    )
    if not (st.get("full_grid") and AGG_SIGNS.is_file()):
        return {"default": empty, "compact": {}}
    df = pd.read_csv(AGG_SIGNS)
    compact: dict[str, str] = {}
    for _, row in df.iterrows():
        key = f"{row['decoder']}:{row['contrast']}"
        mean = float(row["mean_delta_session"])
        sd = float(row["sd_delta_session"])
        n_neg = int(row["n_neg_sessions"])
        sign = "−" if mean < 0 else ("+" if mean > 0 else "")
        compact[key] = f"{sign}{abs(mean):.1f} ± {sd:.1f} cm, {n_neg}/10"
    lds = compact.get("ridge:lds_minus_pca", "____ ± ____ cm, ____/10")
    default = (
        f"Lab-matched arm (k = 10; median over subsamples, then sessions): "
        f"LDS − PCA Ridge Δ = {lds}"
    )
    return {"default": default, "compact": compact}


def _slot_for(slots: dict, decoder: str, contrast: str) -> str:
    c = slots.get("compact") or {}
    val = c.get(f"{decoder}:{contrast}")
    if val:
        return f"matched {val}"
    return slots["default"]


def story_paragraphs(n: dict, st: dict) -> list:
    """Full story flow with matched-arm extensions and number slots."""
    r, k = n["mean_r"], n["mean_k"]
    mt = n["meta"]
    mstat = _matched_status_phrase(st)
    slots = _matched_contrast_slots(st)
    slot = f"{slots['default']} ({mstat})."

    P = []
    P.append(Paragraph(
        "Temporal state, not static geometry: a paired N = 5 test of the "
        "representation quadrant for realtime position decoding, with a "
        "lab-matched simulation arm",
        H1,
    ))
    prov = (
        f"Quadrant N = 5 experiment · config {mt['config_sha256'][:8]} · code "
        f"{mt['seeds_code_sha'][:8]} (seeds) / {mt['report_code_sha'][:8]} (reports) "
        f"· tag {N5_TAG} · lab-matched update on Report 2 v2 HF cohort · "
        f"simulated data · internal draft, not for distribution"
    )
    P.append(Paragraph(prov, SM))

    P.append(Paragraph("The question", H2))
    P.append(Paragraph(
        "Which aspects of population structure must a neural representation "
        "preserve for accurate, stable and realtime-deployable decoding of "
        "position? We compared four classes of representation, organised on "
        "two axes (linear vs nonlinear, static vs dynamic), under one frozen, "
        "audited pipeline: the same spikes, 250 ms causal windows every 50 ms, "
        "the same contiguous train/test split with purge gaps, the same decoder "
        "and the same hyperparameter-selection rule. Only the representation "
        "changed. Five independent simulations (trajectory, neural activity, "
        "recording noise and sorting errors all re-drawn) were analysed as "
        "paired replicates. The lab-matched arm asks the same quadrant question "
        "after the simulated population is subsampled to each session's lab "
        "MEC+SUB unit counts on the Report 2 v2 high-fidelity cohort, and "
        "extends decoding beyond position to the §10 target set "
        f"(wall, speed, acceleration, head direction as movement direction, "
        f"movement state). Matched-arm status: {mstat}; contrast numbers "
        f"below are session means after median-over-k.",
        BODY,
    ))

    P.append(Paragraph("How we got to the answer", H2))
    fails = n["a13_fail_rows"]
    n_aud = n.get("n_audit", 15)
    aud_word = BS.num_word(n_aud, capitalize=True)
    if fails:
        ftxt = "; ".join(
            f"seed {s}, {'ground truth' if src == 'ground_truth' else 'sorted'}, "
            f"{BS.SH[rep]} ({dec}, {v:+.2f} cm)".replace("-", "−")
            for s, src, rep, dec, v in fails
        )
        ftxt = (
            f"{aud_word} audit checks passed in every seed except the "
            f"time-shift null control in {BS.count_noun(len(fails), 'cell')}: "
            f"{ftxt}, against its pre-registered −2 cm line. " + n["a13_note"]
        )
    else:
        ftxt = f"All {BS.num_word(n_aud)} audit checks passed in every seed. "
    P.append(Paragraph(
        "Before interpreting any difference we tested whether the comparison "
        "was fair (Fig. 2). " + ftxt +
        "Causal replay reproduced offline predictions to floating-point "
        "precision for every causal method; GPFA, whose smoother uses future "
        "spikes, is shown only as an offline reference. The lab-matched arm "
        "will repeat the audit grid and A13 strips per target under the same "
        f"rules ({slot})",
        BODY,
    ))
    p8 = n.get("p8") or {}
    if p8.get("has"):
        P.append(Paragraph(
            f"We then pressure-tested the kNN result (Phase 8, pre-registered). "
            f"Excluding the last 30 s of training changed LDS+kNN error by "
            f"&lt; 2 cm ({p8['excl_k']}/5); test samples' nearest neighbours "
            f"lay a median {p8['nbr_lo']:.0f}–{p8['nbr_hi']:.0f} s away in time "
            f"({p8['nbr_k']}/5 &gt; 60 s); and LDS beat PCA on "
            f"atypical-heading/speed samples ({p8['strata_k']}/5). A "
            f"pre-registered test on grid and border cells alone failed at "
            f"fixed d = 20 ({p8['crit4_k']}/5); control analyses showed that d "
            f"was too large for the 38-unit subset. With d chosen by inner CV "
            f"(post hoc, criterion 4′), LDS+kNN beat PCA+kNN on grid and "
            f"border cells in {p8['crit4p_k']}/5 seeds "
            f"({p8['crit4p_lo']:.1f}–{p8['crit4p_hi']:.1f} cm). Matched-arm "
            f"Phase-8 analogues are not yet filled ({mstat}).",
            BODY,
        ))

    P.append(Paragraph("The answer at N = 5", H2))
    lds_bound = ""
    if n.get("lds_delta_mean") is not None:
        dm = float(n["lds_delta_mean"])
        ds = float(n["lds_delta_sd"])
        dk = int(n["lds_delta_k"])
        sign = "−" if dm < 0 else ("+" if dm > 0 else "")
        lds_bound = (
            f"LDS error was still falling at d = 20 (Δ20−10 = {sign}{abs(dm):.1f} "
            f"± {ds:.1f} cm, {dk}/5), so this gap is likely a lower bound. "
        )
    P.append(Paragraph(
        (
            f"<b>1. Dynamics is the axis that matters.</b> LDS had lower error "
            f"than PCA in {n['r_lds_pca_k']}/5 seeds (paired difference "
            f"{n['r_lds_pca']}, Ridge; mean ± SD). "
            + lds_bound
            + f"Part of that is simply seeing the past: stacking 250 ms of "
            f"history onto raw counts helped ({n['r_raw_lag_raw']}, "
            f"{n['r_raw_lag_raw_k']}/5). But the Kalman state model improved "
            f"on history alone ({n['r_lds_raw_lag']}, {n['r_lds_raw_lag_k']}/5), "
            f"and under the kNN readout that increment grew to "
            f"{n['k_lds_raw_lag']} ({n['k_lds_raw_lag_k']}/5). "
            f"{_slot_for(slots, 'ridge', 'lds_minus_pca')} "
            f"({_slot_for(slots, 'ridge', 'raw_lag_minus_raw')}; "
            f"{_slot_for(slots, 'ridge', 'lds_minus_raw_lag')})."
        ).replace("+-", "−"),
        BODY,
    ))
    P.append(Paragraph(
        f"<b>2. Static nonlinear geometry gives nothing here.</b> Diffusion "
        f"maps and PCA were indistinguishable: {n['r_dm_pca']} under Ridge "
        f"({n['r_dm_pca_k']}/5 seeds favouring DM) and {n['k_dm_pca']} under "
        f"kNN ({n['k_dm_pca_k']}/5). Isomap was no better. "
        f"{_slot_for(slots, 'ridge', 'dm_minus_pca')}.",
        BODY,
    ))
    if p8.get("has") and "lds_gb_knn_lo" in p8:
        P.append(Paragraph(
            f"<b>3. Nonlinearity matters in the readout of the dynamic state, "
            f"and it is carried by spatially tuned cells.</b> Replacing Ridge "
            f"with kNN lowered LDS error by {n['gain_lds']:.1f} cm vs "
            f"{n['gain_pca']:.1f} cm for PCA ({n['gain_k']}/5). On grid and "
            f"border cells alone, at CV-selected d, LDS+kNN reached "
            f"{p8['lds_gb_knn_lo']:.1f}–{p8['lds_gb_knn_hi']:.1f} cm, within "
            f"1 cm of the full population in {p8['within_1cm_k']}/5 seeds; "
            f"adding head-direction and speed cells changed kNN error by "
            f"{p8['lds_knn_gain_txt']} cm. Under Ridge they still helped LDS "
            f"({p8['lds_ridge_gain_txt']} cm, {p8['lds_ridge_gain_k']}/5); "
            f"why is unresolved. {slot}",
            BODY,
        ))
    else:
        P.append(Paragraph(
            f"<b>3. Where nonlinearity does matter is in the readout of the "
            f"dynamic state.</b> Replacing Ridge with kNN lowered LDS error by "
            f"{n['gain_lds']:.1f} cm but PCA error by only {n['gain_pca']:.1f} cm "
            f"(larger for LDS in {n['gain_k']}/5 seeds). {slot}",
            BODY,
        ))
    P.append(Paragraph(
        f"<b>4. The mechanism is robustness to recording.</b> With ground-truth "
        f"spikes every representation reached {n['gt_k_lo']:.1f}–{n['gt_k_hi']:.1f} cm "
        f"under kNN: the position information is present in all of them. "
        f"Degradation and sorting raised kNN error by {n['pen_k']['pca']:.0f} cm "
        f"for PCA and {n['pen_k']['dm']:.0f} cm for DM, but only "
        f"{n['pen_k']['lds']:.0f} cm for LDS. The dynamics model's advantage "
        f"over history-stacking is absent on clean spikes under Ridge "
        f"({n['gr_lds_raw_lag']}, {n['gr_lds_raw_lag_k']}/5) and appears only "
        f"after sorting. The matched arm reports the sorted-only contrast "
        f"first ({slot})",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>5. Reduction alone can hurt.</b> Compressing to d ≤ 20 made the "
        f"linear readout worse than raw counts (PCA − raw {n['r_pca_raw']}, "
        f"{n['r_pca_raw_pos']}/5 worse) while helping kNN ({n['k_pca_raw']}, "
        f"{n['k_pca_raw_k']}/5 better). Selection chose d = 20, the top of the "
        f"sweep, in {n['d20']}/{n['dn']} cases. {n['d_story']} "
        f"{_slot_for(slots, 'ridge', 'pca_minus_raw')}.",
        BODY,
    ))
    P.append(Paragraph(
        f"<b>6. It is deployable.</b> PCA, DM and LDS each cost under "
        f"{max(n['lds_p99'], n['dm_p99']):.2f} ms per 50 ms update (p99), so "
        f"latency does not separate the quadrant. The causal LDS filter paid "
        f"{n['r_lds_gpfa']} relative to the offline GPFA smoother. Only Isomap "
        f"approached the budget (p99 up to {n['iso_p99']:.0f} ms; up to "
        f"{100 * n['iso_ob']:.1f}% of steps over). Matched-arm p99 and "
        f"causal-versus-offline slots: ____ ± ____ ms; ____ ± ____ cm "
        f"({mstat}).",
        BODY,
    ))
    if n.get("pull") and n["pull"].get("cause_short_a"):
        P.append(Paragraph(
            f"<b>7. Failure mode: centre-pull.</b> {n['pull']['cause_short_a']}; "
            f"{n['pull']['cause_short_b']}. Matched-arm centre-pull slopes: "
            f"____ ± ____ ({mstat}).",
            BODY,
        ))
    if n.get("jump", {}).get("has") and n.get("pull"):
        j, p = n["jump"], n["pull"]
        knn_m = j.get("sorted_knn_lds_pct_mean", float("nan"))
        knn_s = j.get("sorted_knn_lds_pct_sd", float("nan"))
        knn_x = j.get("sorted_knn_lds_pct_max", float("nan"))
        ridge_j = j.get("sorted_ridge_lds_pct_mean", 0.0)
        lds_slope = p.get("sorted_ridge_lds", (float("nan"),))[0]
        pca_j = j.get("sorted_knn_pca_pct_mean", float("nan"))
        dm_j = j.get("sorted_knn_dm_pct_mean", float("nan"))
        P.append(Paragraph(
            f"<b>8. Accuracy vs continuity.</b> kNN on the LDS state is the most "
            f"accurate readout ({n['lds_knn_median_mean']:.1f} ± "
            f"{n['lds_knn_median_sd']:.1f} cm) but jumps &gt; 20 cm in one step "
            f"on {knn_m:.1f} ± {knn_s:.1f}% of steps ({knn_x:.1f}% in the worst "
            f"seed); Ridge on LDS never jumps ({ridge_j:.1f}%) but pulls toward "
            f"the centre (slope {lds_slope:.2f}). kNN on static representations "
            f"jumps on {pca_j:.1f}/{dm_j:.1f}% of steps (PCA/DM). Mean Ridge "
            f"errors were PCA {r['pca']:.1f} cm and LDS {r['lds']:.1f} cm; mean "
            f"kNN PCA {k['pca']:.1f} cm and LDS {k['lds']:.1f} cm. Matched-arm "
            f"jump rates: ____ ± ____ % ({mstat}).",
            BODY,
        ))

    P.append(Paragraph(
        "<b>9. Beyond position (matched arm only).</b> The N = 5 experiment "
        "decoded position alone. The lab-matched arm adds the §10 targets on a "
        "1 = chance scale, with direct versus derived-from-decoded-position "
        f"controls and confusion matrices. Numbers: ____ ({mstat}).",
        BODY,
    ))
    P.append(Paragraph(
        "<b>10. Sim versus lab (matched arm).</b> Default N = 5 is not "
        "unit-count-matched to lab and is not used for a sim↔lab contrast. "
        "The matched arm will place matched sim beside lab MEC+SUB and the "
        f"Report 2 v2 high-fidelity row. Numbers: ____ ({mstat}).",
        BODY,
    ))

    P.append(Paragraph("In one sentence", H2))
    P.append(Paragraph(
        "<i>For this population, what must be preserved is the temporal "
        "continuity of the population state, carried by grid and border cells: "
        "a nonlinear readout of that state gives the lowest error but "
        "discontinuous output, while a linear readout is continuous but "
        "centre-biased. Static nonlinear geometry adds nothing measurable, "
        "and the dynamics cost well under 1 ms per update. Whether the same "
        f"sentence holds after lab-matched subsampling and on non-position "
        f"targets is the open half of this revision ({mstat}).</i>",
        BODY,
    ))

    P.append(Paragraph("What this does not show", H2))
    missing = []
    if not n["has_pred"]:
        missing.append("decoded trajectories")
    if not n["has_fail"]:
        missing.append("spatial error maps, center-pull")
    if not n["has_dsweep"]:
        missing.append("the full d sweep")
    missing_txt = (
        f" The runner did not save {', '.join(missing)}, so those panels are absent."
        if missing else ""
    )
    P.append(Paragraph(
        "This is a simulation, not animals. The population on the lab probe "
        "track is entorhinal-dominated (grid, head-direction, speed and border "
        "cells) with no CA1/CA3 place cells, so a place-cell map may reward "
        "nonlinear static embeddings differently. N = 5 supports effect sizes "
        "and sign consistency, not significance (the smallest attainable "
        "two-sided sign-test p is 0.0625). On latent d, see point 5. Each "
        "seed's test segment covers only part of the arena, and seed-to-seed "
        f"spread follows how much of it the test path visits "
        f"(r = {n['r_tb']['raw']:.2f} for raw). The nonlinear-dynamic cell was "
        f"not tested, so the linear×dynamic interaction is not estimable. The "
        f"matched arm does not yet supply its numbers ({mstat}); until then no "
        f"claim is made about lab unit counts, secondary targets, or "
        f"sim-versus-lab agreement.{missing_txt}",
        BODY,
    ))

    P.append(Paragraph("Next experiment", H2))
    P.append(Paragraph(
        "(i) Finish the lab-matched cohort to a full-cohort k and fill every "
        "primed panel and number slot. (ii) Extend the d sweep for LDS/GPFA. "
        "(iii) Implement one nonlinear-dynamic representation. (iv) Add a "
        "place-cell population. (v) Increase N on the default arm once matched "
        "effect sizes are known. (vi) Repeat cell-type and shuffle controls "
        "with d selected per population by the full Phase 3 rule. "
        "(vii) Blocked outer CV. (viii) Lab MEC+SUB recompute and the Report 2 "
        "v2 high-fidelity addendum for Fig. 7.",
        BODY,
    ))
    return P


def render_story_pages(n: dict, st: dict) -> list:
    """Return A4 PDF page objects for the story."""
    items = story_paragraphs(n, st)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    n_pages = 0
    while items:
        f = Frame(
            M, M, W - 2 * M, H - 2 * M, showBoundary=0,
            leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
        )
        f.addFromList(items, c)
        c.showPage()
        n_pages += 1
        if n_pages > 6:
            raise RuntimeError("story overflow")
    c.save()
    buf.seek(0)
    return list(PdfReader(buf).pages)
