"""Compose figure-plan-v3 pages — full-width layout (layout correction).

While the matched arm is pending, each N=5 figure fills the page width at
its natural aspect ratio (scaled into the figure band). Fig 1 already has
a matched lower row (design panels a′–d′). Captions come from
``captions.yaml``. No left/right split, no empty pending boxes.
Does not touch r1matched. Old N=5 builders stay under the byte-identical test.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import yaml
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Frame, Paragraph
from reportlab.pdfgen import canvas

from agents.quadrant_n5.figures import build_story as BS
from agents.quadrant_n5.figures import figures as F
from agents.report1_revision import fig1_matched_row

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "outputs" / "report1_revision" / "figures"
N5_ARM = FIG_DIR / "n5_arm"
MATCHED_ARM = FIG_DIR / "matched_arm"
COMBINED = FIG_DIR / "combined_v3"
N5_DATA = Path("/home/gmwager/projects/hippo/outputs/quadrant_n5/figures/data")
CAPTIONS_YAML = Path(__file__).resolve().parent / "captions.yaml"
N5_TAG = "quadrant-n5-figures-v1"
W, H = A4
M = 10 * mm

# (name, n5_stem or None for stub, matched_pdf_stem or None)
# matched stems under figures/matched_arm/ (Fig1 uses fig1_matched_row builder)
SPECS = [
    ("Fig1_design", "Fig1_design", "Fig1_matched_lower"),
    ("Fig2_validity", "Fig2_validity", "Fig2_validity_matched"),
    ("Fig3_quadrant_answer", "Fig3_quadrant_answer", "Fig3_quadrant_answer_matched"),
    ("Fig4_mechanism", "Fig4_mechanism", "Fig4_mechanism_matched"),
    ("Fig5_deployability", "Fig5_deployability", "Fig5_deployability_matched"),
    ("Fig6_beyond_position", None, "Fig6_beyond_position_matched"),
    ("Fig7_sim_vs_lab", None, None),  # waits on r1labhf
    ("Fig8_trajectories", "Fig7_trajectories", "Fig8_trajectories_matched"),
]

FONT = BS.FONT
BOLD = BS.BOLD
CAP = ParagraphStyle(
    "cap3", fontName=FONT, fontSize=7.4, leading=9.6, spaceAfter=0,
)
TITLE = ParagraphStyle(
    "tit3", fontName=BOLD, fontSize=10, leading=12, spaceAfter=0,
)


def cohort_k_status(matched_root: Path | None = None) -> dict:
    root = matched_root or (
        REPO / "outputs" / "report1_revision" / "matched_sim"
    )
    done = list(root.glob("*/subsample_*/unit_complete.json"))
    sessions = {p.parent.parent.name for p in done}
    ks = sorted({int(p.parent.name.split("_")[1]) for p in done}) if done else []
    from agents.report1_revision.cohort_io import parse_cohort_local

    cohort = parse_cohort_local()
    n_cohort = len(cohort["v2_sessions"])
    k_full = None
    if len(sessions) >= n_cohort and ks:
        for k in ks:
            n_k = sum(
                1
                for sid in cohort["v2_sessions"]
                if (root / sid / f"subsample_{k:02d}" / "unit_complete.json").is_file()
            )
            if n_k >= n_cohort:
                k_full = k
                break
    n_k = len(ks)
    # all 10 subsamples present for full cohort?
    full_grid = (
        k_full is not None
        and n_k >= 10
        and all(
            (root / sid / f"subsample_{k:02d}" / "unit_complete.json").is_file()
            for sid in cohort["v2_sessions"]
            for k in range(10)
        )
    )
    if full_grid:
        pending_label = "k = 10 subsamples (0–9); 10/10 sessions"
    elif k_full is None:
        pending_label = "pending, k = 0"
    else:
        pending_label = f"k = {k_full} (partial grid)"
    return {
        "n_complete_units": len(done),
        "n_sessions_with_any": len(sessions),
        "n_cohort": n_cohort,
        "k_values_present": ks,
        "k_full_cohort": k_full,
        "full_grid": full_grid,
        "pending_label": pending_label,
    }


def ensure_n5_arm() -> None:
    N5_ARM.mkdir(parents=True, exist_ok=True)
    needed = [
        "Fig1_design", "Fig2_validity", "Fig3_quadrant_answer",
        "Fig4_mechanism", "Fig5_deployability", "Fig7_trajectories",
    ]
    missing = [n for n in needed if not (N5_ARM / f"{n}.pdf").is_file()]
    if not missing:
        return
    D = F.load(str(N5_DATA))
    builders = {
        "Fig1_design": F.fig1,
        "Fig2_validity": F.fig2,
        "Fig3_quadrant_answer": F.fig3,
        "Fig4_mechanism": F.fig4,
        "Fig5_deployability": F.fig5,
        "Fig7_trajectories": F.fig7,
    }
    for name in missing:
        builders[name](D, str(N5_ARM))


def matched_status_line(
    st: dict, *, panels: str, design_present: bool, bare: bool = False,
    filled: bool = False,
) -> str:
    """Status clause. With bare=False, prefix 'Lab-matched arm: ' for titles."""
    label = st.get("pending_label", "pending, k = 0")
    if filled:
        body = f"{label}; panels {panels} below"
    elif design_present:
        body = f"design panels {panels} below; decode {label}"
    else:
        body = f"{label}; panels {panels} will be added below"
    return body if bare else f"Lab-matched arm: {body}"


def _caption_context(n: dict, st: dict, meta: dict) -> dict:
    p8 = n.get("p8") or {}
    return {
        "takeaway": meta.get("takeaway", ""),
        "n5_tag": N5_TAG,
        "n_audit": n.get("n_audit", 15),
        "a13_r": n["a13_r"],
        "a13_k": n["a13_k"],
        "a13_n": n["a13_n"],
        "a13_note": (n.get("a13_note") or "").strip(),
        "cvgap": n["cvgap"],
        "dm_a11": n["dm_a11"],
        "floor_lo": n["floor_lo"],
        "floor_hi": n["floor_hi"],
        "mean_r_pca": n["mean_r"]["pca"],
        "mean_r_lds": n["mean_r"]["lds"],
        "mean_k_pca": n["mean_k"]["pca"],
        "mean_k_lds": n["mean_k"]["lds"],
        "r_lds_pca": n["r_lds_pca"],
        "r_lds_pca_k": n["r_lds_pca_k"],
        "r_dm_pca": n["r_dm_pca"],
        "r_dm_pca_k": n["r_dm_pca_k"],
        "r_raw_lag_raw": n["r_raw_lag_raw"],
        "r_raw_lag_raw_k": n["r_raw_lag_raw_k"],
        "r_lds_raw_lag": n["r_lds_raw_lag"],
        "r_lds_raw_lag_k": n["r_lds_raw_lag_k"],
        "k_lds_raw_lag": n["k_lds_raw_lag"],
        "gain_lds": n["gain_lds"],
        "gain_pca": n["gain_pca"],
        "gain_k": n["gain_k"],
        "gt_k_lo": n["gt_k_lo"],
        "gt_k_hi": n["gt_k_hi"],
        "pen_k_pca": n["pen_k"]["pca"],
        "pen_k_dm": n["pen_k"]["dm"],
        "pen_k_lds": n["pen_k"]["lds"],
        "lat_cap": max(n["lds_p99"], n["dm_p99"]),
        "iso_p99": n["iso_p99"],
        "iso_ob_pct": 100 * n["iso_ob"],
        "r_lds_gpfa": n["r_lds_gpfa"],
        "k_lds_gpfa": n["k_lds_gpfa"],
        "d20": n["d20"],
        "dn": n["dn"],
        "d_story": n["d_story"],
        "lc_lds_rawlag_50": n["lc_lds_rawlag"][0.5],
        "r_tb_raw": n["r_tb"]["raw"],
        "r_tb_pca": n["r_tb"]["pca"],
        "r_tb_lds": n["r_tb"]["lds"],
        "tb_list": ", ".join(str(t) for t in n["tb"]),
        "knn_best_note": n.get("knn_best_note") or "",
        "matched_status_line": matched_status_line(
            st,
            panels=meta.get("panels_matched", "a′–d′"),
            design_present=meta.get("matched_mode") == "design",
            bare=True,
        ),
        "crit4p_lo": p8.get("crit4p_lo", float("nan")),
        "crit4p_hi": p8.get("crit4p_hi", float("nan")),
    }


def _fill_caption(template: str, ctx: dict) -> str:
    class _Safe(dict):
        def __missing__(self, key):
            return "{" + key + "}"

    # support {name:.1f} style via manual format for simple cases
    out = template
    for key, val in ctx.items():
        out = out.replace("{" + key + "}", str(val))
    # remaining format specs like {cvgap:+.1f}
    def _repl(m):
        expr = m.group(1)
        if ":" in expr:
            name, fmt = expr.split(":", 1)
            if name in ctx:
                try:
                    return format(ctx[name], fmt)
                except (ValueError, TypeError):
                    return str(ctx[name])
        return m.group(0)

    out = re.sub(r"\{([a-zA-Z0-9_]+(?::[^}]+)?)\}", _repl, out)
    return out


def word_count_html(text: str) -> int:
    plain = re.sub(r"<[^>]+>", " ", text)
    plain = re.sub(r"&[a-z]+;", " ", plain)
    return len(plain.split())


def _measure_caption_height(html: str, width: float) -> float:
    """Height needed for caption paragraph (pt)."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(width, 2000))
    f = Frame(0, 0, width, 2000, showBoundary=0,
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    story = [Paragraph(html, CAP)]
    f.addFromList(story, c)
    # unused height ≈ remaining; Frame doesn't expose easily — estimate by words
    # Prefer wrapping simulation via Paragraph.wrap
    p = Paragraph(html, CAP)
    _w, h = p.wrap(width, 2000)
    return float(h)


def _n5_stub_pdf(line: str, *, width: float, height: float) -> bytes:
    """One-line N=5 row (no frame — not an empty pending box)."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(width, height))
    c.setFont(BOLD, 11)
    c.setFillColor(colors.HexColor("#0b0b0b"))
    c.drawCentredString(width / 2, height / 2 - 4, line)
    c.save()
    return buf.getvalue()


def _compose_figure_page(
    name: str,
    meta: dict,
    n5_pdf: Path | bytes | None,
    matched_pdf: Path | None,
    caption_html: str,
    status_line: str,
    out_path: Path,
) -> dict:
    """Full-width page: title, status, figure band (≥85% target), caption."""
    printable_w = W - 2 * M
    printable_h = H - 2 * M
    title_html = f"<b>Figure {name.split('_')[0].replace('Fig', '')}.</b> {meta['takeaway']}"
    # Fix title: Fig1_design -> 1
    num = re.sub(r"^Fig", "", name.split("_")[0])
    title_html = f"<b>Figure {num}.</b> {meta['takeaway']}"

    title_p = Paragraph(title_html, TITLE)
    _tw, title_h = title_p.wrap(printable_w, 80)
    status_h = 11
    gap = 4
    cap_h = _measure_caption_height(caption_html, printable_w)
    cap_h = min(max(cap_h, 70.0), printable_h * 0.30)

    # Load figure page(s)
    pages_to_stack: list[tuple[object, float, float]] = []
    if isinstance(n5_pdf, (bytes, bytearray)):
        pg = PdfReader(io.BytesIO(n5_pdf)).pages[0]
        pages_to_stack.append(
            (pg, float(pg.mediabox.width), float(pg.mediabox.height))
        )
    elif n5_pdf is not None:
        pg = PdfReader(str(n5_pdf)).pages[0]
        pages_to_stack.append(
            (pg, float(pg.mediabox.width), float(pg.mediabox.height))
        )
    if matched_pdf is not None and matched_pdf.is_file():
        pg = PdfReader(str(matched_pdf)).pages[0]
        pages_to_stack.append(
            (pg, float(pg.mediabox.width), float(pg.mediabox.height))
        )
    if not pages_to_stack:
        raise RuntimeError(f"no figure content for {name}")

    n_rows = len(pages_to_stack)
    row_gap = 4 if n_rows > 1 else 0
    max_fig_h = printable_h - title_h - status_h - cap_h - 3 * gap
    stub_like = all(float(fh) < 100 for _, _, fh in pages_to_stack)
    if n_rows > 1:
        # Scale both rows to fill the band (no blank under titles).
        fig_band_h = max_fig_h
    elif stub_like:
        fig_band_h = min(max_fig_h, 22 * mm)
    else:
        fig_band_h = max_fig_h

    row_h = (fig_band_h - row_gap * (n_rows - 1)) / max(n_rows, 1)
    drawn = []
    for pg, fw, fh in pages_to_stack:
        s = min(printable_w / fw, row_h / fh)
        # Prefer width-fill when aspect allows (reduces letterboxing).
        if fw * (row_h / fh) <= printable_w * 1.001:
            s = row_h / fh
        else:
            s = printable_w / fw
        drawn.append((pg, fw * s, fh * s, s, fw, fh))
    total_fig_h = sum(d[2] for d in drawn) + row_gap * (n_rows - 1)
    # Reclaim unused vertical space into row height when stacked rows underfill.
    if n_rows > 1 and total_fig_h < fig_band_h - 1:
        boost = (fig_band_h - row_gap * (n_rows - 1)) / sum(d[2] for d in drawn)
        drawn = [
            (pg, dw * boost, dh * boost, s * boost, fw, fh)
            for pg, dw, dh, s, fw, fh in drawn
        ]
        total_fig_h = sum(d[2] for d in drawn) + row_gap * (n_rows - 1)

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    y = H - M
    title_p.drawOn(c, M, y - title_h)
    y -= title_h + gap
    c.setFont(FONT, 7.5)
    c.setFillColor(colors.HexColor("#52514e"))
    c.drawString(M, y - 8, status_line[:160])
    y -= status_h + gap

    # Centre stack in the figure band; caption sits under the band
    y_band_top = y
    y_band_bottom = y_band_top - fig_band_h
    y_cursor = y_band_top - max(0.0, (fig_band_h - total_fig_h) / 2)
    placed = []
    for i, (pg, dw, dh, s, fw, fh) in enumerate(drawn):
        x = M + (printable_w - dw) / 2
        y_cursor -= dh
        placed.append((pg, dw, dh, s, fw, fh, x, max(y_band_bottom, y_cursor)))
        if i < n_rows - 1:
            y_cursor -= row_gap

    cap_p = Paragraph(caption_html, CAP)
    _cw, true_cap_h = cap_p.wrap(printable_w, cap_h + 40)
    cap_y = max(M, y_band_bottom - gap - true_cap_h)
    # If caption would collide, pin to bottom margin
    if cap_y < M:
        cap_y = M
    cap_p.drawOn(c, M, cap_y)

    # Used = title + status + allocated figure band + caption (page fill).
    used_h = title_h + status_h + fig_band_h + true_cap_h + 3 * gap
    used_frac = used_h / printable_h

    c.setFont(FONT, 6.5)
    c.setFillColor(colors.HexColor("#8f8d87"))
    c.drawRightString(W - M, 5 * mm, "Report 1 revision · simulated data · internal draft")
    c.save()
    base = PdfReader(io.BytesIO(buf.getvalue())).pages[0]

    for pg, dw, dh, s, fw, fh, x, yb in placed:
        base.merge_transformed_page(
            pg, Transformation().scale(s).translate(x, yb),
        )

    writer = PdfWriter()
    writer.add_page(base)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        writer.write(f)

    wc = word_count_html(caption_html)
    ink_frac = (
        title_h + status_h + total_fig_h + true_cap_h + 3 * gap
    ) / printable_h
    return {
        "path": str(out_path),
        "used_area_fraction": round(min(1.0, used_frac), 3),
        "ink_area_fraction": round(min(1.0, ink_frac), 3),
        "caption_words": wc,
        "caption_ok": 120 <= wc <= 250,
        "n_rows": n_rows,
        "fig_band_h": round(fig_band_h, 1),
        "total_fig_h": round(total_fig_h, 1),
        "meets_85pct": used_frac >= 0.85,
    }


def build_all_combined(n: dict | None = None, st: dict | None = None) -> tuple[list[Path], list[dict]]:
    ensure_n5_arm()
    st = st or cohort_k_status()
    n = n or BS.numbers(str(N5_DATA))
    caps = yaml.safe_load(CAPTIONS_YAML.read_text())
    COMBINED.mkdir(parents=True, exist_ok=True)

    # Matched-arm rows (Fig1 design + decode figures when aggregates exist)
    fig1_matched_row.fig1_matched_lower(MATCHED_ARM)
    agg = REPO / "outputs" / "report1_revision" / "aggregates" / "data_errors.csv"
    if agg.is_file():
        from agents.report1_revision import figures_matched

        figures_matched.build_all()

    paths: list[Path] = []
    stats: list[dict] = []
    for name, n5_stem, matched_stem in SPECS:
        meta = caps[name]
        matched_pdf = (
            MATCHED_ARM / f"{matched_stem}.pdf" if matched_stem else None
        )
        filled = bool(matched_pdf and matched_pdf.is_file())
        ctx = _caption_context(n, st, meta)
        status = matched_status_line(
            st,
            panels=meta.get("panels_matched", "a′–d′"),
            design_present=meta.get("matched_mode") == "design",
            bare=False,
            filled=filled and name != "Fig7_sim_vs_lab",
        )
        ctx["matched_status_line"] = matched_status_line(
            st,
            panels=meta.get("panels_matched", "a′–d′"),
            design_present=meta.get("matched_mode") == "design",
            bare=True,
            filled=filled and name != "Fig7_sim_vs_lab",
        )
        caption_html = _fill_caption(meta["caption"], ctx)
        if not caption_html.strip().startswith("<b>"):
            caption_html = f"<b>{meta['takeaway']}</b> " + caption_html

        if name == "Fig6_beyond_position":
            # Full-page matched figure; N=5 note lives in the caption only.
            n5_pdf = None
        elif name == "Fig7_sim_vs_lab":
            # Single pending page until r1labhf; thin one-line note, not half a page.
            n5_pdf = _n5_stub_pdf(
                "Pending: lab MEC+SUB row (r1labhf) · N=5 is not unit-count-matched",
                width=W - 2 * M,
                height=18 * mm,
            )
        elif n5_stem:
            n5_pdf = N5_ARM / f"{n5_stem}.pdf"
        else:
            n5_pdf = None

        out = COMBINED / f"{name}.pdf"
        info = _compose_figure_page(
            name, meta, n5_pdf,
            matched_pdf if filled else None,
            caption_html, status, out,
        )
        info["name"] = name
        paths.append(out)
        stats.append(info)

    (COMBINED / "status.json").write_text(json.dumps(st, indent=2) + "\n")
    (COMBINED / "page_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return paths, stats


if __name__ == "__main__":
    paths, stats = build_all_combined()
    for s in stats:
        print(
            f"{s['name']}: used={s['used_area_fraction']:.1%} "
            f"words={s['caption_words']} ok={s['caption_ok']}"
        )
    for p in paths:
        print(p)
