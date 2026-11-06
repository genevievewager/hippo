"""Fail the build if tidy contrasts disagree with frozen grid20 / animal means.

Especially: dm_smooth - pca_smooth must match report2_contrasts.json
primary_contrasts_grid20 (matched d<=20 arms), not the mismatched final value.

Also (Report 2 v2):
- banned prose markers ("not yet", "pending", "code ready", "placeholder")
- cohort n must agree on every page that states it
- same quantity with two conflicting values across pages fails
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from agents.quadrant_n5.figures.build_story_real import numbers
from analysis.real_quadrant.report.page_manifest import (
    BANNED_PROSE,
    PRIMARY_N_ANIMALS,
    PRIMARY_N_SESSIONS,
)

REPO = Path(__file__).resolve().parents[3]
R2_JSON = REPO / "outputs" / "real_quadrant" / "m3" / "report2_contrasts.json"

# Named quantities whose printed values must not disagree across the PDF.
# Each entry: (canonical_name, regex with one capture group for the number).
# pdftotext may emit Δ (U+0394), ∆ (U+2206), or ASCII "delta".
_DELTA = r"(?:Δ|∆|δ|delta)"

_QUANTITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("n_animals", re.compile(r"\bN\s*=\s*(\d+)\b")),
    ("n_animals_slash", re.compile(r"\b(\d+)\s*/\s*(\d+)\s+animals?\b", re.I)),
    ("unit_ema_delta", re.compile(
        rf"unit[- ]set\s*{_DELTA}\s*raw\+?EMA\s*=\s*([+-]?\d+\.\d+)", re.I
    )),
    ("cohort_ema_delta", re.compile(
        rf"cohort\s+(?:swap\s+)?{_DELTA}\s*raw\+?EMA\s*=\s*([+-]?\d+\.\d+)", re.I
    )),
    ("chance_floor_cm", re.compile(
        r"chance(?:\s+floor)?(?:\s*[:=]\s*|\s+)(\d+\.\d+)\s*cm", re.I
    )),
]


def _round_eq(a: float, b: float, tol: float = 1e-3) -> bool:
    if not np.isfinite(a) or not np.isfinite(b):
        return False
    return abs(float(a) - float(b)) <= tol


def _pdf_text(pdf: Path) -> str:
    return subprocess.check_output(
        ["pdftotext", "-layout", str(pdf), "-"],
        text=True,
        stderr=subprocess.DEVNULL,
    )


def _split_pages(text: str) -> list[str]:
    # pdftotext -layout uses form feed between pages
    pages = text.split("\f")
    return [p for p in pages if p.strip()]


def audit_pdf_text(pdf: Path, *, n_ani: int, n_sess: int) -> list[str]:
    """Banned phrases, cohort-n agreement, conflicting quantity values."""
    failures: list[str] = []
    if not pdf.is_file():
        return [f"pdf missing: {pdf}"]
    try:
        text = _pdf_text(pdf)
    except Exception as exc:
        return [f"pdftotext failed: {exc}"]

    pages = _split_pages(text)
    if not pages:
        pages = [text]

    # Banned prose anywhere in the PDF
    low = text.lower()
    for phrase in BANNED_PROSE:
        if phrase.lower() in low:
            # locate page
            page_i = next(
                (i + 1 for i, p in enumerate(pages) if phrase.lower() in p.lower()),
                "?",
            )
            failures.append(
                f"banned prose {phrase!r} on page {page_i}"
            )

    # Cohort n agreement: every page that mentions session/animal counts
    sess_pat = re.compile(
        r"\b(\d+)\s+sessions?\b|\bN\s*=\s*(\d+)\s+sessions?\b|"
        r"\bprimary\s+cohort[^.]{0,40}?(\d+)\s+sessions?\b",
        re.I,
    )
    ani_pat = re.compile(
        r"\b(\d+)\s+animals?\b|\bN\s*=\s*(\d+)\b(?!\s*sessions)",
        re.I,
    )
    expect_sess = int(n_sess) if n_sess else PRIMARY_N_SESSIONS
    expect_ani = int(n_ani) if n_ani else PRIMARY_N_ANIMALS

    for i, page in enumerate(pages, start=1):
        for m in sess_pat.finditer(page):
            val = next(g for g in m.groups() if g is not None)
            # Ignore "2 sessions/animal" style local counts
            ctx = page[max(0, m.start() - 20): m.end() + 20].lower()
            if "per animal" in ctx or "/animal" in ctx or "sessions/animal" in ctx:
                continue
            if "two session swaps" in ctx or "session swaps" in ctx:
                continue
            if int(val) not in (expect_sess, expect_ani):
                # N=6 animals often written as N=6 without "animals"
                if int(val) == expect_ani and "session" not in m.group(0).lower():
                    continue
                if int(val) != expect_sess:
                    failures.append(
                        f"cohort n disagree page {i}: saw {m.group(0)!r} "
                        f"(expected {expect_sess} sessions)"
                    )

        # Explicit "N = k" when near cohort wording. Prefer the nearest noun
        # ("animals" vs "sessions") so "N = 6 animals / 10 sessions" is fine.
        for m in re.finditer(r"\bN\s*=\s*(\d+)\b", page):
            val = int(m.group(1))
            after = page[m.end(): m.end() + 40].lower()
            before = page[max(0, m.start() - 40): m.start()].lower()
            if re.match(r"\s*animals?\b", after) or "animals" in after[:20]:
                if val != expect_ani:
                    failures.append(
                        f"cohort n disagree page {i}: N={val} animals "
                        f"(expected {expect_ani})"
                    )
                continue
            if re.match(r"\s*sessions?\b", after) or (
                "session" in after[:20] and "animal" not in after[:20]
            ):
                if val != expect_sess:
                    failures.append(
                        f"cohort n disagree page {i}: N={val} sessions "
                        f"(expected {expect_sess})"
                    )
                continue
            # Bare N= with "session" only in a distant clause — ignore if
            # animals/sessions slash form is on the same line.
            line = page[max(0, m.start() - 80): m.end() + 80]
            if re.search(r"\b\d+\s+animals?\s*/\s*\d+\s+sessions?\b", line, re.I):
                continue
            if "session" in (before + after) and "animal" not in (before + after):
                if val != expect_sess:
                    failures.append(
                        f"cohort n disagree page {i}: N={val} sessions "
                        f"(expected {expect_sess})"
                    )

    # Same quantity, two values on two pages
    seen: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, page in enumerate(pages, start=1):
        for qname, pat in _QUANTITY_PATTERNS:
            for m in pat.finditer(page):
                if qname == "n_animals_slash":
                    # use denominator (total animals)
                    val = m.group(2)
                else:
                    val = m.group(1)
                # normalize float/int strings
                try:
                    key = f"{float(val):.6g}"
                except ValueError:
                    key = val
                seen[qname][key].append(i)

    for qname, vals in seen.items():
        if len(vals) <= 1:
            continue
        # Allow N=6 and N=10 both (animals vs sessions) for bare N= patterns
        if qname == "n_animals":
            allowed = {str(float(expect_ani)), str(float(expect_sess))}
            unexpected = [v for v in vals if v not in allowed]
            if not unexpected and set(vals) <= allowed:
                continue
        detail = ", ".join(
            f"{v} on pages {sorted(set(pages_))}" for v, pages_ in sorted(vals.items())
        )
        failures.append(f"quantity {qname} has conflicting values: {detail}")

    return failures


def audit(data_dir: Path, *, pdf: Path | None = None) -> list[str]:
    n = numbers(str(data_dir))
    failures: list[str] = []
    if n["n_ani"] < 1:
        failures.append("n_animals < 1")

    # Internal: contrast mean == animal-mean delta for same grid_mode arms
    # (already baked into data_contrasts.csv by extract).
    for key, block in n["contrasts"].items():
        if block["n"] < n["n_ani"] - 1:
            failures.append(
                f"contrast {key}: n={block['n']} animals (expected ~{n['n_ani']})"
            )

    # Grid20 gold: dm_smooth - pca_smooth must match frozen report2_contrasts
    # (v1 only — Report 2 v2 has its own HF-only cohort / contrasts).
    meta_p = data_dir / "data_meta.json"
    is_v2 = False
    if meta_p.is_file():
        import json as _json
        is_v2 = _json.loads(meta_p.read_text()).get("report_version") == "v2"
    if R2_JSON.is_file() and not is_v2:
        r2 = json.loads(R2_JSON.read_text())
        gold = None
        for c in r2.get("primary_contrasts_grid20") or []:
            if c.get("contrast") == "dm_smooth - pca_smooth":
                gold = c
                break
        got = n["contrasts"].get("dm_smooth - pca_smooth")
        if gold is None:
            failures.append("frozen report2_contrasts.json missing dm_smooth - pca_smooth grid20")
        elif got is None:
            failures.append("tidy contrasts missing dm_smooth - pca_smooth")
        else:
            if not _round_eq(got["mean"], float(gold["mean"]), tol=1e-3):
                failures.append(
                    f"dm_smooth - pca_smooth mean {got['mean']:.4f} != "
                    f"grid20 gold {gold['mean']:.4f} "
                    f"(mismatched final would be ~0.052 — audit must use grid20)"
                )
            if int(got["k"]) != int(gold.get("n_a_better", -1)):
                # n_a_better = first term lower = delta < 0
                # our k = neg(delta) = first lower
                if int(got["k"]) != int(gold.get("n_a_better", got["k"])):
                    failures.append(
                        f"dm_smooth - pca_smooth k={got['k']} != "
                        f"grid20 n_a_better={gold.get('n_a_better')}"
                    )
            # Guard against the known wrong value
            if abs(got["mean"] - 0.0517) < 0.002 and abs(got["mean"] - float(gold["mean"])) > 0.01:
                failures.append(
                    "dm_smooth - pca_smooth still looks like the mismatched final-grid value"
                )

    for rep in ("raw", "raw_smooth", "pca", "lds"):
        if rep not in n["mean_rn"] or not np.isfinite(n["mean_rn"][rep]):
            failures.append(f"missing ridge_norm mean for {rep}")

    # Path-containment QC: record failures (do not fail the build for the
    # frozen cohort — list them). Require the table to exist.
    cont_path = data_dir / "data_path_containment.csv"
    if not cont_path.is_file():
        failures.append("missing data_path_containment.csv (path-in-polygon QC)")
    else:
        import pandas as pd
        C = pd.read_csv(cont_path)
        if "pass_qc" not in C.columns or "path_containment_frac" not in C.columns:
            failures.append("data_path_containment.csv missing pass_qc / path_containment_frac")
        else:
            bad = C[~C.pass_qc.astype(bool)]
            if len(bad):
                print(
                    "path containment QC failures (< "
                    f"{float(C.path_containment_min.iloc[0]):.2f}): "
                    + "; ".join(
                        f"{r.session}={float(r.path_containment_frac):.3f}"
                        for _, r in bad.iterrows()
                    ),
                    flush=True,
                )

    # Tidy cohort size must match primary claim
    if is_v2:
        if int(n["n_ani"]) != PRIMARY_N_ANIMALS:
            failures.append(
                f"cohort n_animals={n['n_ani']} != primary {PRIMARY_N_ANIMALS}"
            )
        if int(n["n_sess"]) != PRIMARY_N_SESSIONS:
            failures.append(
                f"cohort n_sessions={n['n_sess']} != primary {PRIMARY_N_SESSIONS}"
            )

    if pdf is not None:
        failures.extend(audit_pdf_text(pdf, n_ani=n["n_ani"], n_sess=n["n_sess"]))

    return failures


def write_claims(data_dir: Path, out: Path) -> Path:
    n = numbers(str(data_dir))
    claims = {
        "n_ani": n["n_ani"],
        "n_sess": n["n_sess"],
        "floor_lo": round(n["floor_lo"], 3),
        "floor_hi": round(n["floor_hi"], 3),
        "floor_mean": round(n["floor_mean"], 3),
        "mean_cm": {k: round(v, 1) for k, v in n["mean_cm"].items()},
        "mean_rn": {k: round(v, 3) for k, v in n["mean_rn"].items()},
        "contrasts": {
            k: {"mean": round(v["mean"], 3), "k": v["k"], "n": v["n"], "grid": v.get("grid")}
            for k, v in n["contrasts"].items()
        },
        "aggregation": n["aggregation"],
    }
    out.write_text(json.dumps(claims, indent=2) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pdf", type=Path, default=None)
    ap.add_argument("--write-claims", type=Path, default=None)
    a = ap.parse_args()
    if a.write_claims:
        write_claims(a.data, a.write_claims)
        print("wrote", a.write_claims)
    fails = audit(a.data, pdf=a.pdf)
    if fails:
        print("NUMBER AUDIT FAILED:", file=sys.stderr)
        for f in fails:
            print(" -", f, file=sys.stderr)
        sys.exit(1)
    print("number audit OK")
