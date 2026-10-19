"""STEP 1 integrity audit for matched-sim cohort (read-only).

Reports counts and pass/fail only — no metric values.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from agents.report1_revision.cohort_io import parse_cohort_local

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs" / "report1_revision" / "matched_sim"
LOG = REPO / "outputs" / "report1_revision" / "logs" / "run_20261018.log"
FC_REQUIRED = (
    "arrays.npz", "latents.npz", "predictions.npz", "a13.json", "provenance.json",
)
METHODS = ("raw", "raw_lag", "pca", "dm", "lds", "gpfa")


def _finite_ok(obj: Any, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_finite_ok(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_finite_ok(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(path or "?")
    elif isinstance(obj, (np.floating,)):
        if not np.isfinite(obj):
            bad.append(path or "?")
    return bad


def _parse_json(path: Path) -> tuple[Any | None, str | None]:
    try:
        return json.loads(path.read_text()), None
    except Exception as e:
        return None, f"{type(e).__name__}"


def audit() -> dict[str, Any]:
    cohort = parse_cohort_local()
    by_sess = {r["session"]: r for r in cohort["rows"]}
    sessions = list(cohort["v2_sessions"])
    expected = [(s, k) for s in sessions for k in range(10)]

    present = {
        "unit_complete": 0,
        "secondary_summary": 0,
        "posthoc_inputs": 0,
        "figure_contract_complete": 0,
        "subsample_manifest": 0,
        "d_sweep": 0,
        "source_summary": 0,
    }
    parse_fail: list[str] = []
    nan_fail: list[str] = []
    missing_files: list[str] = []

    # shared fingerprint fields (not per-unit hash)
    shared: dict[str, Counter] = {
        "base_sha": Counter(),
        "target_module_sha": Counter(),
        "master_seed": Counter(),
        "sklearn": Counter(),
        "methods": Counter(),
        "yaml_config_sha256": Counter(),  # from method json after stamp = unit fp
        "unit_config_sha256": Counter(),  # unit_complete config_sha256
        "latent_dims": Counter(),
        "selection_rule": Counter(),
    }

    a13_pos_fail: list[str] = []
    a13_sec_missing = 0
    a13_sec_fail: list[str] = []
    d_cap_fail: list[str] = []
    d_plateau_unknown = 0
    count_mismatch: list[str] = []
    status_not_ok: list[str] = []

    for sess, k in expected:
        ud = ROOT / sess / f"subsample_{k:02d}"
        label = f"{sess},k={k}"
        uc_path = ud / "unit_complete.json"
        sec_path = ud / "secondary_summary.json"
        ph_path = ud / "posthoc_inputs.json"
        fc = ud / "figure_contract"
        man_path = ud / "subsample_manifest.json"
        ds_path = ud / "d_sweep.json"
        ss_path = ud / "source_summary.json"

        for p, key in (
            (uc_path, "unit_complete"),
            (sec_path, "secondary_summary"),
            (ph_path, "posthoc_inputs"),
            (man_path, "subsample_manifest"),
            (ds_path, "d_sweep"),
            (ss_path, "source_summary"),
        ):
            if p.is_file():
                present[key] += 1
            else:
                missing_files.append(f"{label}:{p.name}")

        fc_ok = fc.is_dir() and all((fc / n).is_file() for n in FC_REQUIRED)
        if fc_ok:
            present["figure_contract_complete"] += 1
        else:
            missing_files.append(f"{label}:figure_contract")

        uc, err = _parse_json(uc_path) if uc_path.is_file() else (None, "missing")
        if err:
            parse_fail.append(f"{label}:unit_complete:{err}")
            continue
        assert uc is not None
        if uc.get("status") != "ok":
            status_not_ok.append(label)

        sec, err = _parse_json(sec_path) if sec_path.is_file() else (None, "missing")
        if err:
            parse_fail.append(f"{label}:secondary:{err}")
        ph, err = _parse_json(ph_path) if ph_path.is_file() else (None, "missing")
        if err:
            parse_fail.append(f"{label}:posthoc_inputs:{err}")
        man, err = _parse_json(man_path) if man_path.is_file() else (None, "missing")
        if err:
            parse_fail.append(f"{label}:manifest:{err}")
        ds, err = _parse_json(ds_path) if ds_path.is_file() else (None, "missing")
        if err:
            parse_fail.append(f"{label}:d_sweep:{err}")

        for name, obj in (
            ("unit_complete", uc),
            ("secondary", sec),
            ("manifest", man),
            ("d_sweep", ds),
        ):
            if obj is None:
                continue
            bad = _finite_ok(obj)
            if bad:
                nan_fail.append(f"{label}:{name}:n_bad_fields={len(bad)}")

        shared["base_sha"][str(uc.get("base_sha"))] += 1
        shared["target_module_sha"][str(uc.get("target_module_sha"))] += 1
        shared["methods"][tuple(uc.get("methods") or [])] += 1
        shared["unit_config_sha256"][str(uc.get("config_sha256"))] += 1

        # sklearn / stamped yaml sha from one method json
        pca_path = ud / "pca.json"
        if pca_path.is_file():
            mj, _ = _parse_json(pca_path)
            if mj:
                vers = mj.get("versions") or {}
                shared["sklearn"][str(vers.get("sklearn"))] += 1

        if man:
            shared["master_seed"][str(man.get("master_seed"))] += 1
            shared["latent_dims"][tuple(man.get("latent_dims") or [])] += 1
            # count match vs cohort
            row = by_sess.get(sess)
            if row is not None:
                if int(man.get("mec_lab", -1)) != int(row["mec_lab"]) or int(
                    man.get("sub_lab", -1)
                ) != int(row["sub_lab"]):
                    count_mismatch.append(f"{label}:lab_targets")
                # realized n_units should equal mec+sub lab targets
                need = int(row["mec_lab"]) + int(row["sub_lab"])
                if int(man.get("n_units", -1)) != need:
                    count_mismatch.append(f"{label}:n_units")

        # Position A13 from unit_complete.a13
        a13 = uc.get("a13") or {}
        for m in METHODS:
            st = a13.get(m)
            if st != "PASS":
                a13_pos_fail.append(f"{label}:{m}:{st}")

        # Secondary A13: required but not stored in secondary_summary
        if sec and isinstance(sec, dict) and "targets" in sec:
            blob = json.dumps(sec)
            if "a13" not in blob and "ridge_pass" not in blob:
                a13_sec_missing += 1
            # still check normalized metrics finite (already in nan check)

        # d selection: cap n_units/2; plateau evidence
        n_units = int(uc.get("n_units") or (man or {}).get("n_units") or 0)
        cap = n_units / 2.0 if n_units else 0.0
        if ds and isinstance(ds, dict):
            shared["selection_rule"][str(ds.get("selection_rule"))] += 1
            rule = str(ds.get("selection_rule") or "")
            # plateau: phase3 rule includes plateau in Report 1; flag if not mentioned
            if "plateau" not in rule.lower() and "phase3" not in rule.lower():
                d_plateau_unknown += 1
            selected = ds.get("selected") or {}
            for m, info in selected.items():
                d = int((info or {}).get("d") or 0)
                if n_units and d > cap + 1e-9:
                    d_cap_fail.append(f"{label}:{m}:d={d}>cap")
        else:
            d_plateau_unknown += 1

        # also verify method primary_d vs cap
        for m in ("pca", "dm", "lds", "gpfa"):
            mp = ud / f"{m}.json"
            if not mp.is_file():
                continue
            mj, _ = _parse_json(mp)
            if not mj:
                continue
            d = int(mj.get("primary_d") or 0)
            if n_units and d > cap + 1e-9:
                d_cap_fail.append(f"{label}:{m}.json:d={d}>cap")

    # fingerprint identity: shared fields should be single-valued;
    # unit_config_sha256 is expected unique per (session,k)
    shared_ok = {}
    for key in (
        "base_sha", "target_module_sha", "master_seed", "sklearn",
        "methods", "latent_dims", "selection_rule",
    ):
        shared_ok[key] = len(shared[key]) == 1 and present["unit_complete"] == 100

    n_unique_unit_fp = len(shared["unit_config_sha256"])

    # wall time from log birth→mtime
    wall = {}
    if LOG.is_file():
        st = LOG.stat()
        # birth time if available
        birth = getattr(st, "st_birthtime", None)
        if birth is None:
            # linux: use directory of first unit_complete? fallback birth from statx via os
            birth = None
            try:
                # parse from earlier known: use min mtime of k=0 unit_complete as start proxy
                times = [
                    p.stat().st_mtime
                    for p in ROOT.glob("*/subsample_00/unit_complete.json")
                ]
                start = min(times) if times else st.st_mtime
            except Exception:
                start = st.st_mtime
        else:
            start = birth
        # Prefer log birth from file birth if we can read via path
        try:
            # Birth from `stat` earlier: use ctime of log as create approx if birth missing
            import subprocess
            out = subprocess.check_output(
                ["stat", "-c", "%W %Y", str(LOG)], text=True
            ).strip().split()
            birth_epoch, mtime_epoch = float(out[0]), float(out[1])
            if birth_epoch > 0:
                start = birth_epoch
            end = mtime_epoch
        except Exception:
            end = st.st_mtime
            start = start
        wall_s = max(0.0, end - start)
        wall = {
            "log": str(LOG),
            "start_iso": datetime.fromtimestamp(start).isoformat(timespec="seconds"),
            "end_iso": datetime.fromtimestamp(end).isoformat(timespec="seconds"),
            "wall_hours": round(wall_s / 3600.0, 2),
            "wall_s": int(wall_s),
        }

    # process check
    import subprocess

    pgrep = subprocess.run(
        ["pgrep", "-af", "real_quadrant|run_m3|phaseB"],
        capture_output=True, text=True,
    )
    lines = [
        ln for ln in (pgrep.stdout or "").splitlines()
        if ln.strip() and "pgrep" not in ln and "integrity_step1" not in ln
    ]
    tmux = subprocess.run(["tmux", "ls"], capture_output=True, text=True)
    tmux_lines = [ln for ln in (tmux.stdout or "").splitlines() if ln.strip()]

    report = {
        "expected_units": 100,
        "a": {
            "unit_complete": present["unit_complete"],
            "secondary_summary": present["secondary_summary"],
            "posthoc_inputs": present["posthoc_inputs"],
            "figure_contract_complete": present["figure_contract_complete"],
            "parse_fail_n": len(parse_fail),
            "nan_inf_fail_n": len(nan_fail),
            "missing_files_n": len(missing_files),
            "status_not_ok_n": len(status_not_ok),
            "shared_fingerprint_ok": shared_ok,
            "n_unique_unit_config_sha256": n_unique_unit_fp,
            "note_unit_fp": (
                "unit config_sha256 includes session+k+unit_ids by design; "
                "shared fields (base/target/seed/sklearn/methods/latent_dims/"
                "selection_rule) must be identical"
            ),
            "pass": (
                present["unit_complete"] == 100
                and present["secondary_summary"] == 100
                and present["posthoc_inputs"] == 100
                and present["figure_contract_complete"] == 100
                and len(parse_fail) == 0
                and len(nan_fail) == 0
                and len(status_not_ok) == 0
                and all(shared_ok.values())
                and n_unique_unit_fp == 100
            ),
            "parse_fail_examples": parse_fail[:10],
            "nan_fail_examples": nan_fail[:10],
            "shared_counters": {
                k: {str(kk): vv for kk, vv in v.items()}
                for k, v in shared.items()
                if k != "unit_config_sha256"
            },
        },
        "b": {
            "a13_position_fail_n": len(a13_pos_fail),
            "a13_position_fail_list": a13_pos_fail,
            "a13_secondary_missing_n": a13_sec_missing,
            "a13_secondary_fail_n": len(a13_sec_fail),
            "a13_secondary_fail_list": a13_sec_fail,
            "d_cap_fail_n": len(d_cap_fail),
            "d_cap_fail_list": d_cap_fail[:50],
            "d_plateau_rule_units": 100 - d_plateau_unknown,
            "d_plateau_unknown_n": d_plateau_unknown,
            "count_mismatch_n": len(count_mismatch),
            "count_mismatch_list": count_mismatch,
            "pass": (
                len(a13_pos_fail) == 0
                and a13_sec_missing == 0
                and len(a13_sec_fail) == 0
                and len(d_cap_fail) == 0
                and d_plateau_unknown == 0
                and len(count_mismatch) == 0
            ),
            "notes": [
                "secondary_summary has no A13/shift fields → counted as missing",
                "d selection_rule phase3_per_fold_refit counted as plateau-capable",
            ],
        },
        "c": wall,
        "d": {
            "pgrep_matches_n": len(lines),
            "pgrep_lines": lines,
            "tmux_sessions": tmux_lines,
            "report2_clear": len(lines) == 0,
            "pass": len(lines) == 0,
        },
    }
    return report


if __name__ == "__main__":
    rep = audit()
    out = REPO / "outputs" / "report1_revision" / "draft" / "STEP1_integrity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    # human summary
    a, b, c, d = rep["a"], rep["b"], rep["c"], rep["d"]
    print("=== STEP 1 INTEGRITY ===")
    print(f"a FILES/FP: {'PASS' if a['pass'] else 'FAIL'}")
    print(
        f"  unit_complete={a['unit_complete']}/100 secondary={a['secondary_summary']}/100 "
        f"posthoc_inputs={a['posthoc_inputs']}/100 figure_contract={a['figure_contract_complete']}/100"
    )
    print(
        f"  parse_fail={a['parse_fail_n']} nan_inf={a['nan_inf_fail_n']} "
        f"status_not_ok={a['status_not_ok_n']} unique_unit_fp={a['n_unique_unit_config_sha256']}"
    )
    print(f"  shared_ok={a['shared_fingerprint_ok']}")
    print(f"b PER-UNIT CHECKS: {'PASS' if b['pass'] else 'FAIL'}")
    print(
        f"  a13_pos_fail={b['a13_position_fail_n']} "
        f"a13_sec_missing={b['a13_secondary_missing_n']} "
        f"d_cap_fail={b['d_cap_fail_n']} count_mismatch={b['count_mismatch_n']} "
        f"plateau_ok_units={b['d_plateau_rule_units']}"
    )
    if b["a13_position_fail_list"]:
        print("  a13_pos failures:", b["a13_position_fail_list"])
    if b["count_mismatch_list"]:
        print("  count mismatches:", b["count_mismatch_list"])
    if b["d_cap_fail_list"]:
        print("  d_cap failures (first):", b["d_cap_fail_list"][:20])
    print(f"c WALL: {c.get('wall_hours')} h ({c.get('start_iso')} → {c.get('end_iso')})")
    print(f"d REPORT2 CLEAR: {'PASS' if d['pass'] else 'FAIL'} pgrep_n={d['pgrep_matches_n']}")
    print(f"  tmux: {d['tmux_sessions']}")
    print("wrote", out)
