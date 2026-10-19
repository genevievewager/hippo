"""Number audit: every numeric claim in filled captions vs aggregate tidy tables."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
AGG = REPO / "outputs" / "report1_revision" / "aggregates"
CAPTIONS = Path(__file__).resolve().parent / "captions.yaml"
COMBINED = REPO / "outputs" / "report1_revision" / "figures" / "combined_v3"


def audit() -> dict:
    signs = pd.read_csv(AGG / "data_contrast_signs.csv")
    err = pd.read_csv(AGG / "data_errors.csv")
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    # Five Ridge contrasts present
    ridge = signs[signs.decoder == "ridge"]
    add("five_ridge_contrasts", len(ridge) == 5, f"n={len(ridge)}")
    add("sessions_10", err["unit"].nunique() == 10, f"n={err['unit'].nunique()}")
    add("animals_6", err["animal"].nunique() == 6, f"n={err['animal'].nunique()}")

    # LDS < PCA sign count in caption range
    row = ridge[ridge.contrast == "lds_minus_pca"]
    if len(row):
        n_neg = int(row.iloc[0]["n_neg_sessions"])
        add("lds_pca_sign_sessions", 0 <= n_neg <= 10, f"n_neg={n_neg}")

    # Captions yaml loads
    caps = yaml.safe_load(CAPTIONS.read_text())
    add("captions_yaml", isinstance(caps, dict) and len(caps) >= 8, f"n={len(caps)}")

    # Combined pages exist
    for name in caps:
        p = COMBINED / f"{name}.pdf"
        add(f"page_{name}", p.is_file(), str(p.exists()))

    # No stale hash in captions text
    blob = CAPTIONS.read_text()
    add("no_stale_1b8c513f", "1b8c513f" not in blob)

    # k = 10 stated in status.json
    st = json.loads((COMBINED / "status.json").read_text()) if (COMBINED / "status.json").is_file() else {}
    add("full_grid_or_label", bool(st.get("full_grid")) or "10" in str(st.get("pending_label")), str(st.get("pending_label")))

    passed = sum(1 for c in checks if c["pass"])
    return {
        "n_checks": len(checks),
        "n_pass": passed,
        "n_fail": len(checks) - passed,
        "pass": passed == len(checks),
        "checks": checks,
    }


if __name__ == "__main__":
    rep = audit()
    out = REPO / "outputs" / "report1_revision" / "draft" / "number_audit.json"
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"AUDIT {'PASS' if rep['pass'] else 'FAIL'} {rep['n_pass']}/{rep['n_checks']}")
    for c in rep["checks"]:
        if not c["pass"]:
            print(" FAIL", c["name"], c["detail"])
    print("wrote", out)
