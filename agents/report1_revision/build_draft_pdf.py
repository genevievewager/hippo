"""Assemble Report 1 revision draft PDF (data-free docs + figures).

Contents:
  1. Frozen N=5 figure set (read-only copy from live hippo outputs)
  2. New section: "Lab-matched simulation: design and pre-registration"
     with M1 / M1B-lite / M1C figure pages
  3. Dated placeholder pages for M3 / M6 / M7 / M8 / MS5–MS8

Writes under ``outputs/report1_revision/`` (gitignored).
"""

from __future__ import annotations

import argparse
import io
import shutil
from datetime import date
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from agents.report1_revision import figures_m1

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "outputs" / "report1_revision"
FIG_DIR = OUT_DIR / "figures"
DRAFT_DIR = OUT_DIR / "draft"
FROZEN_SRC = Path(
    "/home/gmwager/projects/hippo/outputs/quadrant_n5/figures/quadrant_n5_figure_set.pdf"
)
W, H = A4
M = 15 * mm


def _text_page(title: str, lines: list[str], footer: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(M, H - M - 4, title)
    c.setFont("Helvetica", 8.5)
    y = H - M - 22
    for line in lines:
        if y < M + 20:
            break
        if line.startswith("## "):
            c.setFont("Helvetica-Bold", 9.5)
            c.drawString(M, y, line[3:])
            c.setFont("Helvetica", 8.5)
            y -= 13
        elif line.startswith("• ") or line.startswith("- "):
            c.drawString(M + 4, y, line)
            y -= 11
        elif line == "":
            y -= 6
        else:
            c.drawString(M, y, line)
            y -= 11
    c.setFont("Helvetica", 7)
    c.setFillColorRGB(0.35, 0.35, 0.32)
    c.drawString(M, M / 2, footer)
    c.showPage()
    c.save()
    return buf.getvalue()


def _placeholder_page(name: str, role: str, today: str) -> bytes:
    lines = [
        f"Placeholder for {name}.",
        "",
        f"Role: {role}",
        "",
        "Status: awaiting matched-sim results (r1matched).",
        f"Pre-registered {today}. Do not fill with speculative numbers.",
        "",
        "Will be replaced by the corresponding aggregate / figure once",
        "subsample-major units complete and A13 / number audit pass.",
    ]
    return _text_page(f"{name} — results (placeholder)", lines, f"Draft {today} · Report 1 revision")


def _figure_page(fig_pdf: Path, caption: str, footer: str) -> bytes:
    """One A4 page with figure PDF centered + caption."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    reader = PdfReader(str(fig_pdf))
    page = reader.pages[0]
    fw = float(page.mediabox.width)
    fh = float(page.mediabox.height)
    max_w = W - 2 * M
    max_h = H - 2 * M - 40
    scale = min(max_w / fw, max_h / fh)
    x = (W - fw * scale) / 2
    y = H - M - 10 - fh * scale
    c.setFont("Helvetica", 8)
    c.drawString(M, max(M + 8, y - 14), caption[:140])
    c.setFont("Helvetica", 7)
    c.setFillColorRGB(0.35, 0.35, 0.32)
    c.drawString(M, M / 2, footer)
    c.showPage()
    c.save()
    shell = PdfReader(io.BytesIO(buf.getvalue()))
    writer2 = PdfWriter()
    base = shell.pages[0]
    fig_page = page
    fig_page.add_transformation(Transformation().scale(scale).translate(x, y))
    base.merge_page(fig_page)
    writer2.add_page(base)
    out = io.BytesIO()
    writer2.write(out)
    return out.getvalue()


def _append_bytes(writer: PdfWriter, data: bytes) -> None:
    for page in PdfReader(io.BytesIO(data)).pages:
        writer.add_page(page)


def _append_pdf(writer: PdfWriter, path: Path) -> None:
    for page in PdfReader(str(path)).pages:
        writer.add_page(page)


def build_draft(
    out_pdf: Path | None = None,
    frozen_src: Path | None = None,
    rebuild_figures: bool = True,
) -> Path:
    today = date.today().isoformat()
    DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = out_pdf or DRAFT_DIR / f"report1_revision_draft_{today}.pdf"
    frozen_src = frozen_src or FROZEN_SRC

    if rebuild_figures:
        figures_m1.build_all(FIG_DIR)

    # Local copy of frozen N=5 set (do not modify source)
    frozen_copy = DRAFT_DIR / "frozen_n5_figure_set.pdf"
    if not frozen_src.is_file():
        raise FileNotFoundError(f"frozen N=5 PDF missing: {frozen_src}")
    shutil.copy2(frozen_src, frozen_copy)

    writer = PdfWriter()
    _append_bytes(
        writer,
        _text_page(
            "Report 1 revision — DRAFT (number audit pending)",
            [
                f"Assembled {today}.",
                "",
                "Status: draft, number audit pending.",
                "Frozen N=5 figure set is appended unchanged; new Lab-matched",
                "section + M1/M1B/M1C + result placeholders follow.",
                "Session labels in new figures are anonymised (S01…Sn).",
                "No draft-PDF self-hash is embedded in this file;",
                "see SHA256SUMS beside this PDF.",
            ],
            f"Draft {today} · Report 1 revision · option 2",
        ),
    )
    _append_pdf(writer, frozen_copy)

    section_lines = [
        "## Purpose",
        "Add an HF-aligned matched-simulation column to Report 1, mirroring",
        "Report 2 v2’s cohort and §10 multi-target decode — without changing",
        "the frozen N=5 simulation arm above.",
        "",
        "## Pre-registration (design lock)",
        "• Base sha: 3eeec648… (report2-v1). No rebase onto 9730510.",
        "• §10 targets: secondary_targets.py from RO worktree @ 9730510",
        "  (importlib; never on PYTHONPATH). Never realtime/decoding_targets.py.",
        "• Cohort: Report 2 v2 HF N=10; MANIFEST 8b25c5a1…; coverage 10/10.",
        "• Subsample units to lab MEC+SUB counts; 10 subsamples; subsample-major.",
        "• No 60/10 s re-trim. Shared E fits across targets. Ridge + kNN.",
        "• Sim HD labelled movement_direction; speed = 250 ms position-derived.",
        "• spatial_context dropped. Path-containment sensitivity at aggregate.",
        "",
        "## Figures in this section",
        "• M1_design — quadrant + pipeline + lab vs sim unit counts",
        "• M1B_lite — pipeline / seeding / write-on-complete contract",
        "• M1C_behaviour — matched-sim GT paths, speed, wall distance",
        "",
        "## Results placeholders follow",
        "M3 / M6 / M7 / M8 / MS5–MS8 pages are dated blanks until r1matched",
        "finishes and the number audit passes.",
        "",
        "Status: draft, number audit pending.",
    ]
    _append_bytes(
        writer,
        _text_page(
            "Lab-matched simulation: design and pre-registration",
            section_lines,
            f"Draft {today} · Report 1 revision · option 2",
        ),
    )

    captions = {
        "M1_design": "Figure M1 — Matched-sim design (HF cohort; lab MEC/SUB subsample targets).",
        "M1B_lite": "Figure M1B-lite — Pre-registered pipeline and subsample-major loop.",
        "M1C_behaviour": "Figure M1C — Matched-sim behaviour from ground-truth trajectories.",
    }
    for name, cap in captions.items():
        fig_path = FIG_DIR / f"{name}.pdf"
        if not fig_path.is_file():
            raise FileNotFoundError(fig_path)
        _append_bytes(writer, _figure_page(fig_path, cap, f"Draft {today} · Report 1 revision"))

    placeholders = [
        ("M3", "Primary (x,y) quadrant contrasts — matched-sim column"),
        ("M6", "Secondary-target summary (wall / speed / HD=movement_direction / …)"),
        ("M7", "Deployability / lag / EMA — matched-sim"),
        ("M8", "Trajectories and failure modes — matched-sim"),
        ("MS5", "Sensitivity: drop path-containment failures"),
        ("MS6", "d-selection / plateau — matched-sim"),
        ("MS7", "Lab MEC+SUB-only row (addendum; launch after R2 Phase B)"),
        ("MS8", "Report 2 v2 HF published numbers (addendum; not recomputed)"),
    ]
    for name, role in placeholders:
        _append_bytes(writer, _placeholder_page(name, role, today))

    with open(out_pdf, "wb") as f:
        writer.write(f)
    return out_pdf


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--frozen", type=Path, default=FROZEN_SRC)
    p.add_argument("--skip-figures", action="store_true")
    args = p.parse_args(argv)
    path = build_draft(args.out, args.frozen, rebuild_figures=not args.skip_figures)
    print(path)


if __name__ == "__main__":
    main()
