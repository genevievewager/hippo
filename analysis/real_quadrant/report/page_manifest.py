"""Required page set for Report 2 v2 (≤16 pages).

Build fails if any required page is absent or is a placeholder.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Display name → figure stem (None = generated in build_story_v2, not a Fig file).
# Order is the PDF page order after Story.
REQUIRED_PAGES: list[tuple[str, str | None]] = [
    ("Story", None),
    ("Fig 1", "Fig1_design"),
    ("Fig 1B", "Fig1B_hf_units"),
    ("Fig 2", "Fig2_validity"),
    ("Fig 3", "Fig3_quadrant_answer"),
    ("Fig 4", "Fig4_mechanism"),
    ("Fig 5", "Fig5_deployability"),
    ("Fig 6", "Fig6_answer"),
    ("Fig 7", "Fig7_trajectories"),
    ("Fig 8", "Fig8_behaviours"),
    ("S1", "FigS1_latent_d"),
    ("S2", "FigS2_a13_full"),
    ("S3", "FigS3_trajectories_ridge"),
    ("S4", "FigS4_failure_modes"),
    ("S5", "FigS5_behaviours"),
    ("Appendix", None),
]

PLACEHOLDER_MARKERS = (
    "PLACEHOLDER",
    "placeholder",
    "Builder failed",
    "(empty / missing tidy table)",
    "(PNG-only figure",
)

BANNED_PROSE = (
    "not yet",
    "pending",
    "code ready",
    "placeholder",
)

# Primary HF-only cohort size claimed on every page that states n.
PRIMARY_N_SESSIONS = 10
PRIMARY_N_ANIMALS = 6


@dataclass(frozen=True)
class PageCheck:
    name: str
    stem: str | None
    ok: bool
    detail: str = ""


def figure_path(figs_dir: Path, stem: str) -> Path | None:
    for ext in (".pdf", ".png"):
        p = figs_dir / f"{stem}{ext}"
        if p.is_file() and p.stat().st_size > 200:
            return p
    return None


def is_placeholder_figure(path: Path) -> str | None:
    """Return a reason string if the figure looks like a placeholder, else None."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader

            txt = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        except Exception as exc:
            return f"unreadable pdf ({exc})"
    else:
        # PNG: cheap size heuristic + optional OCR-free marker in sidecar
        if path.stat().st_size < 8_000:
            return "tiny png (<8KB)"
        txt = ""
        side = path.with_suffix(".txt")
        if side.is_file():
            txt = side.read_text(errors="replace")
    low = txt.lower()
    for m in PLACEHOLDER_MARKERS:
        if m.lower() in low:
            return f"contains {m!r}"
    # Title convention used by render_figs_v2._placeholder
    if "— PLACEHOLDER" in txt or "- PLACEHOLDER" in txt:
        return "PLACEHOLDER title"
    return None


def check_required_figures(figs_dir: Path | str) -> list[PageCheck]:
    figs = Path(figs_dir)
    out: list[PageCheck] = []
    for name, stem in REQUIRED_PAGES:
        if stem is None:
            continue
        path = figure_path(figs, stem)
        if path is None:
            out.append(PageCheck(name, stem, False, f"absent ({stem}.pdf/.png)"))
            continue
        reason = is_placeholder_figure(path)
        if reason:
            out.append(PageCheck(name, stem, False, f"placeholder: {reason}"))
        else:
            out.append(PageCheck(name, stem, True, str(path)))
    return out


def missing_required_pages(figs_dir: Path | str) -> list[str]:
    """Human-readable failures naming the page."""
    fails = []
    for c in check_required_figures(figs_dir):
        if not c.ok:
            fails.append(f"{c.name}: {c.detail}")
    return fails


def required_page_names() -> list[str]:
    return [name for name, _ in REQUIRED_PAGES]
