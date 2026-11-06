"""Required-pages manifest + number-audit extensions for Report 2 v2."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.real_quadrant.report import number_audit as NA
from analysis.real_quadrant.report.page_manifest import (
    BANNED_PROSE,
    PRIMARY_N_ANIMALS,
    PRIMARY_N_SESSIONS,
    REQUIRED_PAGES,
    check_required_figures,
    missing_required_pages,
    required_page_names,
)


def test_required_pages_are_sixteen():
    assert len(REQUIRED_PAGES) == 16
    names = required_page_names()
    assert names[0] == "Story"
    assert names[-1] == "Appendix"
    assert "Fig 1B" in names
    assert "Fig 8" in names
    assert "S5" in names


def test_missing_required_pages_names_the_page(tmp_path: Path):
    # Empty figs dir → every figure page fails by name
    fails = missing_required_pages(tmp_path)
    assert fails
    assert any(f.startswith("Fig 1:") for f in fails)
    assert any(f.startswith("Fig 8:") for f in fails)
    assert any(f.startswith("S5:") for f in fails)


def test_placeholder_figure_detected(tmp_path: Path):
    # Minimal PDF with PLACEHOLDER title via reportlab
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4

    stem = "Fig8_behaviours"
    pdf = tmp_path / f"{stem}.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    c.setFont("Helvetica", 14)
    c.drawString(72, 720, f"{stem} — PLACEHOLDER")
    c.drawString(72, 700, "Builder failed; no new compute in time-box.")
    c.save()

    checks = {c.name: c for c in check_required_figures(tmp_path)}
    assert checks["Fig 8"].ok is False
    assert "placeholder" in checks["Fig 8"].detail.lower()


def test_banned_prose_fails_pdf_audit(tmp_path: Path):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4

    pdf = tmp_path / "draft.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    c.setFont("Helvetica", 10)
    c.drawString(72, 720, "Behaviours and cell-type figure not yet included.")
    c.drawString(72, 700, "Phase B behaviours (code ready, ~3 h).")
    c.showPage()
    c.drawString(72, 720, "N = 6 animals. Primary cohort.")
    c.save()

    fails = NA.audit_pdf_text(pdf, n_ani=PRIMARY_N_ANIMALS, n_sess=PRIMARY_N_SESSIONS)
    assert any("not yet" in f for f in fails)
    assert any("code ready" in f for f in fails)
    for phrase in ("not yet", "code ready"):
        assert phrase in BANNED_PROSE


def test_conflicting_quantity_fails(tmp_path: Path):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4

    pdf = tmp_path / "conflict.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    c.setFont("Helvetica", 10)
    c.drawString(72, 720, "unit-set Δ raw+EMA = +0.0358")
    c.showPage()
    c.drawString(72, 720, "unit-set Δ raw+EMA = +0.0999")
    c.save()

    fails = NA.audit_pdf_text(pdf, n_ani=6, n_sess=10)
    assert any("unit_ema_delta" in f for f in fails)


def test_cohort_n_disagree_fails(tmp_path: Path):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4

    pdf = tmp_path / "cohort.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    c.setFont("Helvetica", 10)
    c.drawString(72, 720, "Primary cohort of 8 sessions across animals.")
    c.save()

    fails = NA.audit_pdf_text(pdf, n_ani=6, n_sess=10)
    assert any("cohort n disagree" in f for f in fails)


def test_cohort_swaps_not_flagged(tmp_path: Path):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4

    pdf = tmp_path / "swaps.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    c.setFont("Helvetica", 10)
    c.drawString(72, 720, "Cohort: M3 median rule on HF counts → two session swaps vs v1.")
    c.drawString(72, 700, "d unit-limited (0 sessions capped below d=80).")
    c.drawString(72, 680, "Phase B v2 primary cohort (10 sessions / 6 animals).")
    c.save()

    fails = NA.audit_pdf_text(pdf, n_ani=6, n_sess=12)
    assert fails == []


def test_clean_pdf_passes_text_audit(tmp_path: Path):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4

    pdf = tmp_path / "clean.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    c.setFont("Helvetica", 10)
    c.drawString(72, 720, "HF-only primary cohort. N = 6 animals / 10 sessions.")
    c.drawString(72, 700, "unit-set Δ raw+EMA = +0.0358")
    c.showPage()
    c.drawString(72, 720, "Same unit-set Δ raw+EMA = +0.0358 on figure caption.")
    c.drawString(72, 700, "N = 6.")
    c.save()

    fails = NA.audit_pdf_text(pdf, n_ani=6, n_sess=10)
    assert fails == []
