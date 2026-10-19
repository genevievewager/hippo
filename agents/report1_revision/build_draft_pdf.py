"""Assemble Report 1 revision draft — figure plan v3 layout correction.

Structure:
  story page(s) — N=5 prose + matched-arm extensions
  eight full-width figure pages (caption under figure; captions.yaml)

Does not touch r1matched. Drops frozen figure-set sha256 from text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

from pypdf import PdfWriter

from agents.quadrant_n5.figures import build_story as BS
from agents.report1_revision import compose_v3, story_v3

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "outputs" / "report1_revision"
FIG_DIR = OUT_DIR / "figures"
COMBINED = FIG_DIR / "combined_v3"
DRAFT_DIR = OUT_DIR / "draft"
SHIP_DIR = Path("/home/gmwager/projects/hippo/reports/report1")
N5_DATA = Path("/home/gmwager/projects/hippo/outputs/quadrant_n5/figures/data")


def build_draft(
    out_pdf: Path | None = None,
    *,
    rebuild_figures: bool = True,
    ship: bool = True,
) -> Path:
    today = date.today().isoformat()
    DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = out_pdf or DRAFT_DIR / f"report1_revision_draft_{today}.pdf"

    st = compose_v3.cohort_k_status()
    n = BS.numbers(str(N5_DATA))

    if rebuild_figures:
        compose_v3.build_all_combined(n=n, st=st)

    writer = PdfWriter()
    for page in story_v3.render_story_pages(n, st):
        writer.add_page(page)

    for name, *_ in compose_v3.SPECS:
        path = COMBINED / f"{name}.pdf"
        if not path.is_file():
            raise FileNotFoundError(path)
        from pypdf import PdfReader

        for page in PdfReader(str(path)).pages:
            writer.add_page(page)

    with open(out_pdf, "wb") as f:
        writer.write(f)

    # SHA256SUMS beside PDF (no self-hash inside PDF body)
    sums_path = out_pdf.parent / "SHA256SUMS"
    lines = []
    to_hash = [out_pdf]
    to_hash.extend(COMBINED / f"{name}.pdf" for name, *_ in compose_v3.SPECS)
    for extra in (
        COMBINED / "status.json",
        COMBINED / "page_stats.json",
        Path(__file__).resolve().parent / "captions.yaml",
    ):
        if extra.is_file():
            to_hash.append(extra)
    for p in to_hash:
        if not p.is_file():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if p.parent == out_pdf.parent:
            rel = p.name
        elif OUT_DIR in p.parents or p == OUT_DIR or str(p).startswith(str(OUT_DIR)):
            try:
                rel = str(p.relative_to(OUT_DIR))
            except ValueError:
                rel = str(p.relative_to(REPO))
        else:
            rel = str(p.relative_to(REPO))
        lines.append(f"{h}  {rel}")
    sums_path.write_text("\n".join(lines) + "\n")

    # also copy page_stats next to draft for area report
    stats_src = COMBINED / "page_stats.json"
    if stats_src.is_file():
        shutil.copy2(stats_src, out_pdf.parent / "page_stats.json")

    if ship:
        SHIP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_pdf, SHIP_DIR / out_pdf.name)
        shutil.copy2(sums_path, SHIP_DIR / "SHA256SUMS")
        if stats_src.is_file():
            shutil.copy2(stats_src, SHIP_DIR / "page_stats.json")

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
    stats_path = path.parent / "page_stats.json"
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text())
        for s in stats:
            print(
                f"  {s['name']}: used={s['used_area_fraction']:.1%} "
                f"words={s['caption_words']} ok={s['caption_ok']}"
            )


if __name__ == "__main__":
    main()
