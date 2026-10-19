"""Lab MEC+SUB row for Report 1 revision (real data).

Uses Report 2 RO code @ 9730510 for ``build_segment_bundle`` (regions =
{MEC, SUB} only) and §10 secondaries via importlib. Fits/decodes through
hippo-r1 ``analyze_source`` (report2-v1 base). Outputs under
``outputs/report1_revision/labhf/`` (gitignored via ``outputs/``).

Resumable: skip session if ``session_complete.json`` matches config hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from agents.report1_revision.cohort_io import parse_cohort_local
from agents.report1_revision.ro_modules import ensure_ro_modules, RO_ROOT
from realtime.quadrant_n5 import load_quadrant_n5_yaml

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "outputs" / "report1_revision" / "labhf"
BASE_SHA = "3eeec6484d83c803028da68dd851495350a51bce"
TARGET_SHA = "9730510f801c7ee943d9a69cbac5ce22467b6ee2"
MEC_SUB = frozenset({"MEC", "SUB"})
METHODS = ("raw", "raw_lag", "pca", "dm", "lds", "gpfa")


def _cfg_hash(session: str, n_units: int, methods: tuple[str, ...]) -> str:
    cfg = load_quadrant_n5_yaml()
    payload = {
        "base_sha": BASE_SHA,
        "target_module_sha": TARGET_SHA,
        "session": session,
        "regions": sorted(MEC_SUB),
        "n_units": n_units,
        "methods": list(methods),
        "latent_dims": list(cfg["latent_dims"]),
        "window_s": cfg["features"]["window_s"],
        "train_frac": cfg["split"]["train_frac"],
        "gap_s": cfg["split"]["gap_s"],
        "yaml_config_sha256": cfg.get("config_sha256"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()


def _cap_dims(cfg: dict[str, Any], n_units: int) -> dict[str, Any]:
    ensure_ro_modules(include_ro_analyze_source=False)
    lc = sys.modules["analysis.real_quadrant.latent_cache"]
    dims, nested = lc.cap_latent_dims(list(cfg["latent_dims"]), n_units)
    out = dict(cfg)
    out["latent_dims"] = dims
    out["nested_fit_d"] = nested
    return out


def run_session(session: str, seed_index: int, methods: tuple[str, ...]) -> dict[str, Any]:
    ensure_ro_modules(include_ro_analyze_source=True)
    from analysis.real_quadrant.adapter import build_segment_bundle  # type: ignore
    from realtime.quadrant_n5_run import analyze_source

    data_root = Path(os.environ["HIPPO_DATA_ROOT"])
    out_dir = OUT_ROOT / "room_A" / session
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "session_complete.json"

    t0 = time.perf_counter()
    bundle = build_segment_bundle(
        session,
        room="A",
        data_root=data_root,
        regions=MEC_SUB,
        require_path_containment=False,
    )
    n_units = int(len(bundle["unit_ids"]))
    cfg_h = _cfg_hash(session, n_units, methods)
    if marker.is_file():
        prev = json.loads(marker.read_text())
        if prev.get("config_sha256") == cfg_h and prev.get("status") == "ok":
            return {**prev, "skipped": True}

    cfg = dict(load_quadrant_n5_yaml())
    cfg["phase3"] = dict(cfg.get("phase3") or {}, learning_curve_source="__skip__")
    cfg = _cap_dims(cfg, n_units)
    cfg["config_sha256"] = cfg_h

    # Redirect RO OUTPUT_ROOT if present for gpfa models
    ro_qnr = sys.modules.get("realtime.quadrant_n5_run")
    prev_out = getattr(ro_qnr, "OUTPUT_ROOT", None) if ro_qnr else None
    if ro_qnr is not None:
        ro_qnr.OUTPUT_ROOT = out_dir

    try:
        analyze_source(
            bundle,
            cfg,
            spike_source="real",
            seed_index=int(seed_index),
            out_dir=out_dir,
            method_keys=list(methods),
            save_figure_contract=True,
            save_latent_cache=True,
        )
    finally:
        if ro_qnr is not None and prev_out is not None:
            ro_qnr.OUTPUT_ROOT = prev_out

    # §10 secondaries (shared E via latent cache)
    from agents.report1_revision.run_matched_sim import _run_secondaries
    import pandas as pd

    beh = bundle.get("behaviour")
    if beh is None and "beh" in bundle:
        beh = bundle["beh"]
    if not isinstance(beh, pd.DataFrame):
        beh = pd.DataFrame(beh) if beh is not None else pd.DataFrame()
    sec = _run_secondaries(out_dir, bundle, beh, cfg, methods)

    a13 = {}
    for m in methods:
        mp = out_dir / f"{m}.json"
        if mp.is_file():
            a13[m] = (json.loads(mp.read_text()).get("a13") or {}).get("status")

    result = {
        "session": session,
        "status": "ok",
        "n_units": n_units,
        "regions": sorted(MEC_SUB),
        "config_sha256": cfg_h,
        "a13": a13,
        "secondary_ran": True,
        "secondary_n_targets": len(sec.get("targets") or {}),
        "elapsed_s": time.perf_counter() - t0,
        "base_sha": BASE_SHA,
        "target_module_sha": TARGET_SHA,
        "ro_root": str(RO_ROOT),
        "seed_index": int(seed_index),
        "skipped": False,
    }
    marker.write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def _worker(args: tuple) -> dict[str, Any]:
    session, seed_index, methods = args
    try:
        return run_session(session, seed_index, methods)
    except Exception as e:
        return {
            "session": session,
            "status": "fail",
            "error": f"{type(e).__name__}: {e}",
            "elapsed_s": None,
        }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true", help="1 session only")
    p.add_argument("--session", type=str, default=None)
    args = p.parse_args(argv)
    if "HIPPO_DATA_ROOT" not in os.environ:
        raise SystemExit("HIPPO_DATA_ROOT must be set")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # confirm gitignore
    gi = REPO / ".gitignore"
    if gi.is_file() and "outputs/" not in gi.read_text():
        print("WARNING: outputs/ not in .gitignore", flush=True)
    else:
        print(f"OUT_ROOT={OUT_ROOT} (under gitignored outputs/)", flush=True)

    cohort = parse_cohort_local()
    sessions = list(cohort["v2_sessions"])
    if args.session:
        sessions = [args.session]
    elif args.smoke:
        sessions = sessions[:1]

    jobs = [
        (sess, i, METHODS) for i, sess in enumerate(sessions)
    ]
    print(
        f"LABHF_START n={len(jobs)} workers={args.max_workers} "
        f"regions={sorted(MEC_SUB)}",
        flush=True,
    )
    n_ok = n_fail = n_skip = 0
    with ProcessPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        futs = {ex.submit(_worker, j): j[0] for j in jobs}
        for fut in as_completed(futs):
            row = fut.result()
            if row.get("skipped"):
                n_skip += 1
                st = "skip"
            elif row.get("status") == "ok":
                n_ok += 1
                st = "ok"
            else:
                n_fail += 1
                st = "fail"
            print(
                f"LABHF {row.get('session')} status={st} "
                f"n_units={row.get('n_units')} elapsed={row.get('elapsed_s')} "
                f"err={row.get('error')}",
                flush=True,
            )
    print(
        f"LABHF_EXIT n_ok={n_ok} n_fail={n_fail} n_skip={n_skip}",
        flush=True,
    )


if __name__ == "__main__":
    main()
