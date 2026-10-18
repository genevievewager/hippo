"""Assemble short Report 1 revision draft (≤8 pages).

Structure (binding):
  1. Story stub
  2. Fig 1 two-column design (PNG embedded — not pypdf merge)
  3. ONE pending page (missing panels + ETA)
  4. S5 behaviour (M1C)
  5. S6 population / pipeline (M1B-lite)

Does **not** reprint frozen N=5 figures (cite tag only).
Writes under ``outputs/report1_revision/draft/`` (gitignored).
"""

from __future__ import annotations

import argparse
import io
from datetime import date
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from agents.report1_revision import figures_m1, figures_twocol

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "outputs" / "report1_revision"
FIG_DIR = OUT_DIR / "figures"
DRAFT_DIR = OUT_DIR / "draft"
SHIP_DIR = Path("/home/gmwager/projects/hippo/reports/report1")
N5_TAG = "quadrant-n5-figures-v1"
W, H = A4
M = 14 * mm


def _text_page(title: str, lines: list[str], footer: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(M, H - M - 2, title)
    c.setFont("Helvetica", 8.5)
    y = H - M - 20
    for line in lines:
        if y < M + 18:
            break
        if line.startswith("## "):
            c.setFont("Helvetica-Bold", 9.2)
            c.drawString(M, y, line[3:])
            c.setFont("Helvetica", 8.5)
            y -= 12
        elif line.startswith("|"):
            c.setFont("Courier", 7.2)
            c.drawString(M, y, line)
            c.setFont("Helvetica", 8.5)
            y -= 10
        elif line.startswith("• ") or line.startswith("- "):
            c.drawString(M + 3, y, line)
            y -= 11
        elif line == "":
            y -= 6
        else:
            c.drawString(M, y, line)
            y -= 11
    c.setFont("Helvetica", 7)
    c.setFillGray(0.4)
    c.drawString(M, M / 2, footer)
    c.showPage()
    c.save()
    return buf.getvalue()


def _png_figure_page(
    png_path: Path,
    title: str,
    caption: str,
    footer: str,
) -> bytes:
    """Embed a PNG so pdfimages -list sees raster content on the page."""
    if not png_path.is_file():
        raise FileNotFoundError(png_path)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(M, H - M, title)
    img = ImageReader(str(png_path))
    iw, ih = img.getSize()
    max_w = W - 2 * M
    max_h = H - 2 * M - 48
    scale = min(max_w / iw, max_h / ih)
    dw, dh = iw * scale, ih * scale
    x = (W - dw) / 2
    y = H - M - 14 - dh
    c.drawImage(img, x, y, width=dw, height=dh, preserveAspectRatio=True, mask="auto")
    c.setFont("Helvetica", 7.5)
    # wrap caption
    cap_y = max(M + 14, y - 12)
    for i in range(0, len(caption), 110):
        c.drawString(M, cap_y, caption[i : i + 110])
        cap_y -= 9
    c.setFont("Helvetica", 7)
    c.setFillGray(0.4)
    c.drawString(M, M / 2, footer)
    c.showPage()
    c.save()
    return buf.getvalue()


def _append_bytes(writer: PdfWriter, data: bytes) -> None:
    for page in PdfReader(io.BytesIO(data)).pages:
        writer.add_page(page)


def _pending_page(today: str) -> bytes:
    lines = [
        "Status: draft, number audit pending.",
        f"Assembled {today}. Do not fill with speculative numbers.",
        "",
        "## Missing main-body panels (fill as r1matched units complete)",
        "| Panel | Needs | ETA |",
        "| Fig 2 validity | A13 + audit, all targets; state k | after first full k |",
        "| Fig 3 quadrant answer | position contrasts + signs; state k | partial ok |",
        "| Fig 4 beyond position | secondaries + derived controls; state k | after §10 |",
        "| Fig 5 sim vs lab | lab MEC+SUB row + R2 v2 HF addendum | after R2 Phase B |",
        "",
        "## Missing supplement (after main)",
        "• Mechanism · deployability · trajectories · centre-pull",
        "• d-sweeps · A13 per target · speed sensitivity",
        "• Class balance · containment sensitivity",
        "",
        f"N=5 default arm: cite tag {N5_TAG} (tidy tables only; not reprinted).",
        "Every results caption must state completed subsample count k.",
        "Planning wall ~30 h @ ×6 workers (see §7).",
    ]
    return _text_page(
        "Pending panels — single checklist",
        lines,
        f"Draft {today} · Report 1 revision · option 2",
    )


def build_draft(
    out_pdf: Path | None = None,
    *,
    rebuild_figures: bool = True,
    ship: bool = True,
) -> Path:
    today = date.today().isoformat()
    DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = out_pdf or DRAFT_DIR / f"report1_revision_draft_{today}.pdf"
    footer = f"Draft {today} · Report 1 revision · option 2"

    if rebuild_figures:
        from agents.report1_revision.cohort_io import parse_cohort_local

        figures_twocol.fig1_design_twocol(FIG_DIR)
        cohort = parse_cohort_local()
        figures_m1.fig_m1b_lite(cohort, FIG_DIR)
        figures_m1.fig_m1c_behaviour(cohort, FIG_DIR)

    writer = PdfWriter()

    # 1 — story stub
    _append_bytes(
        writer,
        _text_page(
            "Report 1 revision — story (draft)",
            [
                "Status: draft, number audit pending.",
                "",
                "## One question, two arms",
                "Does the representation quadrant answer for realtime position",
                "decoding hold when the simulation is lab-matched (HF cohort,",
                "§10 multi-target) as well as on the frozen N=5 default sim?",
                "",
                "## Arms (identical panel layout)",
                "• Left: N=5 default sim — cite " + N5_TAG + " tidy tables only.",
                "• Right: lab-matched sim — Report 2 v2 HF cohort, MEC+SUB subsample,",
                "  shared E fits, §10 targets (importlib @ 9730510).",
                "",
                "## Pre-registration (short)",
                "• Base report2-v1 (3eeec648…). No rebase onto 9730510.",
                "• No 60/10 s re-trim. Speed = 250 ms position-derived.",
                "• Sim HD = movement_direction. spatial_context off.",
                "• Subsample-major loop; captions state completed k.",
                "",
                "## This draft",
                "Story · Fig 1 (design, both arms) · pending checklist · S5 · S6.",
                "Figs 2–5 fill as units complete. ≤8 pages until then.",
            ],
            footer,
        ),
    )

    # 2 — Fig 1
    fig1_png = FIG_DIR / "Fig1_design_twocol.png"
    _append_bytes(
        writer,
        _png_figure_page(
            fig1_png,
            "Figure 1 — Design (two columns)",
            "Left: N=5 default sim from tidy tables (cite "
            + N5_TAG
            + "). Right: lab-matched design — lab vs sim MEC/SUB counts S01–S10, "
            "pipeline, §10 targets. k = design only (no decode yet).",
            footer,
        ),
    )

    # 3 — single pending page
    _append_bytes(writer, _pending_page(today))

    # 4 — S5 behaviour
    _append_bytes(
        writer,
        _png_figure_page(
            FIG_DIR / "M1C_behaviour.png",
            "Figure S5 — Behaviour (matched-sim GT)",
            "Supplement S5: matched-sim paths (S01–S06 shown), 250 ms position-derived "
            "speed, wall-distance bins. HD labelled movement_direction.",
            footer,
        ),
    )

    # 5 — S6 population / pipeline
    _append_bytes(
        writer,
        _png_figure_page(
            FIG_DIR / "M1B_lite.png",
            "Figure S6 — Population / pipeline contract (matched-sim)",
            "Supplement S6: pre-registered subsample-major loop, seeding, and "
            "write-on-complete contract for the lab-matched arm.",
            footer,
        ),
    )

    with open(out_pdf, "wb") as f:
        writer.write(f)

    # SHA256SUMS beside PDF (no self-hash inside)
    import hashlib
    import shutil

    sums_path = out_pdf.parent / "SHA256SUMS"
    lines = []
    for p in [out_pdf, fig1_png, FIG_DIR / "M1C_behaviour.png", FIG_DIR / "M1B_lite.png"]:
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name if p.parent == out_pdf.parent else p.relative_to(OUT_DIR)}")
    sums_path.write_text("\n".join(lines) + "\n")

    if ship:
        SHIP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_pdf, SHIP_DIR / out_pdf.name)
        shutil.copy2(sums_path, SHIP_DIR / "SHA256SUMS")

    return out_pdf


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--no-ship", action="store_true")
    args = p.parse_args(argv)
    path = build_draft(
        args.out,
        rebuild_figures=not args.skip_figures,
        ship=not args.no_ship,
    )
    print(path)


if __name__ == "__main__":
    main()
