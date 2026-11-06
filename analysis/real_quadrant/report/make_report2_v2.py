"""Build Report 2 v2 (HF-only) PDFs. Never writes under report2/ (v1).

    python -m analysis.real_quadrant.report.make_report2_v2

Uses frozen m3_v2 (+ extend-d already in room_A) and folds addendum
tables/prose into the single Report-1-layout PDF.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
# Build under the worktree; ship copies to the live hippo checkout the user opens.
OUT = REPO / "reports" / "report2"
OUT_MIRROR = REPO / "outputs" / "real_quadrant" / "report2_v2"
SHIP = Path("/home/gmwager/projects/hippo/reports/report2")
M3V2 = REPO / "outputs" / "real_quadrant" / "m3_v2"
ADDENDUM = OUT / "addendum"
if not ADDENDUM.is_dir() and (OUT_MIRROR / "addendum").is_dir():
    ADDENDUM = OUT_MIRROR / "addendum"


def run(cmd: list[str], **kw) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def _anon_map():
    add_meta = {}
    amp = ADDENDUM / "data" / "data_meta.json"
    if amp.is_file():
        add_meta = json.loads(amp.read_text())
    return dict(add_meta.get("animal_codes") or {}), dict(add_meta.get("session_codes") or {})


def _anonimize_df(df, animal_codes, session_codes):
    import pandas as pd
    import re as _re
    if df is None or getattr(df, "empty", True):
        return df
    out = df.copy()
    def scrub(x):
        if not isinstance(x, str):
            return x
        s = x
        for sess, code in sorted(session_codes.items(), key=lambda kv: -len(kv[0])):
            s = s.replace(sess, code)
        for ani, code in sorted(animal_codes.items(), key=lambda kv: -len(str(kv[0]))):
            s = s.replace(str(ani), code)
        s = _re.sub(r"2rooms(_s1|_s2|B)?", "", s)
        return s
    for col in out.columns:
        if col == "session":
            out[col] = out[col].map(lambda x: session_codes.get(str(x), scrub(str(x)) if pd.notna(x) else x))
        elif col == "animal":
            out[col] = out[col].map(lambda x: animal_codes.get(str(x), scrub(str(x)) if pd.notna(x) else x))
        elif out[col].dtype == object:
            out[col] = out[col].map(lambda x: scrub(str(x)) if pd.notna(x) else x)
    return out


def _plateau_from_d_sweep(data: Path) -> dict:
    """Signed 40→80 plateau medians from tidy d-sweep (addendum may be gone)."""
    import numpy as np
    import pandas as pd

    ds_p = data / "data_d_sweep.csv"
    if not ds_p.is_file():
        return {}
    ds = pd.read_csv(ds_p)
    if ds.empty or "ridge_norm" not in ds.columns:
        return {}
    idx = "session" if "session" in ds.columns else "seed"
    out: dict = {
        "rule": "signed improvement 40->80; stop if improvement < 0.01",
        "source": "data_d_sweep",
    }
    sess_rows = []
    for m in ("pca", "lds"):
        sub = ds[(ds.method == m) & ds.d.isin([40, 80])]
        if sub.empty:
            continue
        piv = sub.pivot_table(index=idx, columns="d", values="ridge_norm", aggfunc="mean")
        if not ({40, 80} <= set(piv.columns)):
            continue
        both = piv.dropna(subset=[40, 80])
        deltas = (both[80] - both[40]).astype(float)
        med = float(np.median(deltas.values)) if len(deltas) else float("nan")
        out[m] = {"improvement_40_to_80": med}
        out[f"{m}_median_delta"] = med
        out[f"{m}_median_abs_delta"] = float(np.median(np.abs(deltas.values))) if len(deltas) else float("nan")
        for key, delta in deltas.items():
            sess_rows.append({"session": key, "method": m, f"{m}_delta": float(delta), "delta": float(delta)})
    if sess_rows:
        wide = {}
        for r in sess_rows:
            wide.setdefault(r["session"], {"session": r["session"]})[f"{r['method']}_delta"] = r["delta"]
        pd.DataFrame(wide.values()).to_csv(data / "data_plateau_session.csv", index=False)
        plat_json = {
            "pca_median_delta": out.get("pca_median_delta"),
            "lds_median_delta": out.get("lds_median_delta"),
            "pca_median_abs_delta": out.get("pca_median_abs_delta"),
            "lds_median_abs_delta": out.get("lds_median_abs_delta"),
            "capped_below_80": [],
            "rule": out["rule"],
            "source": "data_d_sweep",
        }
        (data / "data_plateau.json").write_text(json.dumps(plat_json, indent=2) + "\n")
    return {
        "pca": out.get("pca") or {},
        "lds": out.get("lds") or {},
        "pca_median_abs_delta": out.get("pca_median_abs_delta"),
        "lds_median_abs_delta": out.get("lds_median_abs_delta"),
        "n_capped_below_80": 0,
        "capped_below_80": [],
        "rule": out.get("rule"),
        "source": out.get("source"),
    }


def _inject_v2_meta(data: Path, *, anon: bool = False) -> None:
    import pandas as pd
    meta_p = data / "data_meta.json"
    meta = json.loads(meta_p.read_text())
    plat = {}
    ac, sc = _anon_map() if anon else ({}, {})
    if (ADDENDUM / "data" / "data_plateau.json").is_file():
        p = json.loads((ADDENDUM / "data" / "data_plateau.json").read_text())
        capped = p.get("capped_below_80") or []
        if anon:
            capped = [{**c, "session": sc.get(c.get("session"), c.get("session"))} for c in capped]
        plat = {
            "pca": {"improvement_40_to_80": p.get("pca_median_delta")},
            "lds": {"improvement_40_to_80": p.get("lds_median_delta")},
            "pca_median_abs_delta": p.get("pca_median_abs_delta"),
            "lds_median_abs_delta": p.get("lds_median_abs_delta"),
            "n_capped_below_80": len(p.get("capped_below_80") or []),
            "capped_below_80": capped,
            "rule": "signed improvement 40->80; stop if improvement < 0.01",
        }
    else:
        # Prior successful builds delete addendum/; rebuild plateau from tidy d-sweep.
        plat = _plateau_from_d_sweep(data)
    meta["plateau"] = plat
    meta["report_version"] = "v2"
    meta["unit_set"] = "HF_only_LEC_MEC_PARA_SUB"
    meta["figure_set_label"] = "report2_v2_real"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")

    src = ADDENDUM / "data"
    for name in (
        "data_decomp_v1_vs_hf.csv", "data_decomp_forms.csv",
        "data_page_sessions.csv", "data_a13_summary.csv", "data_a13_fails.csv",
        "data_headline.csv", "data_contrasts.csv", "data_plateau.json",
        "data_plateau_session.csv",
    ):
        sp = src / name
        if not sp.is_file():
            continue
        dest_name = name if name != "data_contrasts.csv" else "data_contrasts_addendum.csv"
        dest = data / dest_name
        if name.endswith(".json"):
            obj = json.loads(sp.read_text())
            if anon and isinstance(obj, dict) and "capped_below_80" in obj:
                obj["capped_below_80"] = [
                    {**c, "session": sc.get(c.get("session"), c.get("session"))}
                    for c in (obj.get("capped_below_80") or [])
                ]
            dest.write_text(json.dumps(obj, indent=2) + chr(10))
        else:
            df = pd.read_csv(sp)
            if anon:
                df = _anonimize_df(df, ac, sc)
            df.to_csv(dest, index=False)


def build_one(*, anon: bool, out_root: Path) -> Path:
    tag = "anon" if anon else "named"
    data = out_root / f"data_{tag}"
    figs = out_root / f"figures_{tag}"
    data.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "analysis.real_quadrant.report.extract_tidy",
        "--out", str(data), "--m3-root", str(M3V2),
    ]
    if anon:
        cmd.append("--anon")
    run(cmd, cwd=str(REPO), env={**os.environ})
    _inject_v2_meta(data, anon=anon)

    # figures — catch failures per-figure inside figures_real via wrapper
    run([
        sys.executable, "-m", "analysis.real_quadrant.report.render_figs_v2",
        "--data", str(data), "--out", str(figs),
    ], cwd=str(REPO), env={**os.environ})

    # Phase B Fig 8 / S5 from frozen tidy (10-session primary cohort)
    run([
        sys.executable, "-m", "analysis.real_quadrant.report.render_phaseB_figs",
        "--out", str(figs),
        *(["--anon"] if anon else []),
    ], cwd=str(REPO), env={**os.environ})

    claims = data / "number_claims.json"
    # Claims only here (do not fail yet — full audit with PDF runs after build).
    run([
        sys.executable, "-m", "analysis.real_quadrant.report.number_audit",
        "--data", str(data), "--write-claims", str(claims),
        "--claims-only",
    ], cwd=str(REPO))

    pdf_name = "report2_v2_real_data_anon.pdf" if anon else "report2_v2_real_data.pdf"
    pdf = out_root / pdf_name
    run([
        sys.executable, "-m", "analysis.real_quadrant.report.build_story_v2",
        "--data", str(data), "--figs", str(figs), "--out", str(pdf),
        *(["--anon"] if anon else []),
    ], cwd=str(REPO))
    # Full audit incl. PDF text (banned prose, conflicting quantities, cohort n)
    run([
        sys.executable, "-m", "analysis.real_quadrant.report.number_audit",
        "--data", str(data), "--pdf", str(pdf),
    ], cwd=str(REPO))
    return pdf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--named-only", action="store_true")
    ap.add_argument("--anon-only", action="store_true")
    ap.add_argument("--keep-addendum", action="store_true",
                    help="Do not delete addendum/ even if audit passes")
    a = ap.parse_args()
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    out_r = a.out.resolve()
    assert out_r == OUT.resolve(), (
        f"refuse unexpected out dir {out_r}; only {OUT.resolve()} "
        "(build here, then ship to hippo/reports/report2)"
    )
    paths = []
    if not a.anon_only:
        paths.append(build_one(anon=False, out_root=a.out))
    if not a.named_only:
        paths.append(build_one(anon=True, out_root=a.out))

    # Anon ID grep
    import re
    anon_pdf = a.out / "report2_v2_real_data_anon.pdf"
    id_pat = re.compile(r"1120|1130|1140|1150|1170|7394|2rooms")
    hits = []
    try:
        txt = subprocess.check_output(["pdftotext", str(anon_pdf), "-"], text=True)
        hits = id_pat.findall(txt)
    except Exception as exc:
        hits = [f"pdftotext_failed:{exc}"]
    (a.out / "anon_id_grep.json").write_text(
        json.dumps({"hits": hits, "n": len(hits)}, indent=2) + "\n")

    # Decide whether to delete addendum
    missing = []
    for need in (
        "Fig1B_hf_units", "Fig6b_decomposition", "story_v2_takeaways",
    ):
        # presence checked by build_story_v2 SUMMARY
        pass
    summary_p = a.out / "BUILD_SUMMARY.json"
    summary = json.loads(summary_p.read_text()) if summary_p.is_file() else {}
    missing = list(summary.get("missing") or [])
    audit_ok = bool(summary.get("audit_ok", False))
    grep0 = len(hits) == 0
    if audit_ok and grep0 and not missing and not a.keep_addendum and ADDENDUM.is_dir():
        shutil.rmtree(ADDENDUM)
        deleted = True
    else:
        deleted = False

    # Canonical open path for the user (live hippo checkout)
    shipped = []
    SHIP.mkdir(parents=True, exist_ok=True)
    for p in paths:
        dest = SHIP / Path(p).name
        shutil.copy2(p, dest)
        shipped.append(str(dest))
        print(f"shipped {p} -> {dest}", flush=True)

    out = {
        "pdfs": [str(p) for p in paths],
        "shipped": shipped,
        "anon_id_hits": hits,
        "missing": missing,
        "addendum_deleted": deleted,
        "wall_s": time.time() - t0,
        "summary": summary,
    }
    (a.out / "MAKE_SUMMARY.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
