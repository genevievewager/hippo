"""Secondary-target A13 (circular label shifts) on cached latents.

Pre-registered: 20 shifts, fracs 0.25–0.75, ridge + kNN, all methods ×
§10 targets, all 100 matched-sim units. Writes ``a13`` into
``secondary_summary.json`` and a slim ``a13_secondary.json`` per unit.
Skip-if-done when every target×method already has ``a13.status``.

Usage::

    python -m agents.report1_revision.run_a13_secondary --all-completed
    python -m agents.report1_revision.run_a13_secondary --unit-dir <path>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from agents.report1_revision.cohort_io import sim_dir
from agents.report1_revision.ro_modules import ensure_ro_modules
from agents.report1_revision.run_matched_sim import (
    _movement_direction_deg,
    square_polygon,
)
from realtime.quadrant_n5 import load_quadrant_n5_yaml
from realtime.train_decoder import align_behavior_to_decoder_times

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "outputs" / "report1_revision" / "matched_sim"
METHODS = ("raw", "raw_lag", "pca", "dm", "lds", "gpfa")
TARGET_KINDS = (
    ("distance_to_wall", "continuous"),
    ("wall_distance_bin", "categorical"),
    ("speed", "continuous"),
    ("acceleration", "continuous"),
    ("head_direction", "circular"),
    ("movement_state", "categorical"),
)


def _apis():
    ensure_ro_modules(include_ro_analyze_source=False)
    st = sys.modules["analysis.real_quadrant.secondary_targets"]
    sd = sys.modules["analysis.real_quadrant.secondary_decode"]
    sm = sys.modules["analysis.real_quadrant.secondary_metrics"]
    lc = sys.modules["analysis.real_quadrant.latent_cache"]
    return st, sd, sm, lc


_HD_CACHE: dict[str, np.ndarray] = {}


def _hd_for_session(session: str, decode_times: np.ndarray, cfg: dict) -> np.ndarray:
    """Behavior-only load (no spikes) — HD = sim movement_direction."""
    del cfg  # unused; signature kept for call-site stability
    if session in _HD_CACHE and len(_HD_CACHE[session]) == len(decode_times):
        return _HD_CACHE[session]
    import pandas as pd

    beh_path = sim_dir(session) / "behavior.csv"
    beh_raw = pd.read_csv(beh_path)
    beh = align_behavior_to_decoder_times(beh_raw, decode_times)
    hd = _movement_direction_deg(beh)
    _HD_CACHE[session] = hd
    return hd


def _arena_cm(session: str, cfg: dict) -> float:
    summary = json.loads((sim_dir(session) / "summary.json").read_text())
    return float(summary.get("arena_size_cm") or cfg["session"]["arena_size_cm"])


def _unit_done(sec: dict) -> bool:
    targets = sec.get("targets") or {}
    for m in METHODS:
        mt = targets.get(m) or {}
        for tname, _kind in TARGET_KINDS:
            rec = mt.get(tname) or {}
            if rec.get("status") != "ok":
                continue
            a13 = rec.get("a13") or {}
            if a13.get("status") not in ("PASS", "FAIL"):
                return False
    # at least one ok target with a13
    n = 0
    for m in METHODS:
        for tname, _ in TARGET_KINDS:
            a13 = ((targets.get(m) or {}).get(tname) or {}).get("a13") or {}
            if a13.get("status") in ("PASS", "FAIL"):
                n += 1
    return n >= len(METHODS) * len(TARGET_KINDS)


def run_unit(unit_dir: Path) -> dict[str, Any]:
    st, sd, sm, lc = _apis()
    unit_dir = Path(unit_dir)
    uc_path = unit_dir / "unit_complete.json"
    sec_path = unit_dir / "secondary_summary.json"
    if not uc_path.is_file() or not sec_path.is_file():
        return {"unit_dir": str(unit_dir), "status": "skip", "reason": "missing"}
    uc = json.loads(uc_path.read_text())
    sec = json.loads(sec_path.read_text())
    if _unit_done(sec):
        return {
            "unit_dir": str(unit_dir),
            "session": uc.get("session"),
            "k": uc.get("k"),
            "status": "skip",
            "reason": "done",
        }

    cfg = load_quadrant_n5_yaml()
    a13cfg = (cfg.get("phase3") or {}).get("a13") or {}
    n_shifts = int(a13cfg.get("n_shifts", 20))
    lo = float(a13cfg.get("shift_frac_lo", 0.25))
    hi = float(a13cfg.get("shift_frac_hi", 0.75))
    shift_fracs = list(np.linspace(lo, hi, n_shifts))
    pass_min = float(a13cfg.get("pass_min_cm", -2.0))

    arrays = np.load(unit_dir / "figure_contract" / "arrays.npz")
    times = np.asarray(arrays["decode_times"], dtype=float)
    y = np.asarray(arrays["y"], dtype=float)
    train_ok = np.asarray(arrays["train_ok"], dtype=bool)
    eval_mask = np.asarray(arrays["eval_mask"], dtype=bool)
    valid = np.asarray(arrays["valid"], dtype=bool) if "valid" in arrays.files else np.isfinite(y).all(1)

    session = str(uc["session"])
    hd = _hd_for_session(session, times, cfg)
    poly = square_polygon(_arena_cm(session, cfg))
    table = st.build_secondary_target_table(
        x=y[:, 0], y=y[:, 1], times=times,
        polygon_xy_local=poly, hd_deg=hd, tracker_v=None, valid=valid,
    )
    wall_bin, wall_meta = sd.prepare_categorical_target(
        table["wall_distance_bin"], train_ok, eval_mask,
    )
    move_st, move_meta = sd.prepare_categorical_target(
        table["movement_state"], train_ok, eval_mask,
    )
    target_y = {
        "distance_to_wall": table["distance_to_wall"],
        "wall_distance_bin": wall_bin,
        "speed": table["speed"],
        "acceleration": table["acceleration"],
        "head_direction": table["head_direction_sincos"],
        "movement_state": move_st,
    }
    kinds = {t: k for t, k in TARGET_KINDS}

    cache_dir = lc.cache_root(unit_dir)
    slim: dict[str, Any] = {
        "session": session,
        "k": int(uc["k"]),
        "n_shifts": n_shifts,
        "pass_min": pass_min,
        "targets": {},
    }
    t0 = time.perf_counter()
    n_ok = 0
    n_fail = 0
    for method in METHODS:
        sec["targets"].setdefault(method, {})
        slim["targets"].setdefault(method, {})
        for tname, kind in TARGET_KINDS:
            rec = sec["targets"][method].get(tname) or {}
            if rec.get("status") != "ok":
                continue
            if (rec.get("a13") or {}).get("status") in ("PASS", "FAIL"):
                slim["targets"][method][tname] = {
                    "status": rec["a13"]["status"],
                    "ridge_pass": rec["a13"].get("ridge_pass"),
                    "knn_pass": rec["a13"].get("knn_pass"),
                }
                n_ok += 1 if rec["a13"]["status"] == "PASS" else 0
                n_fail += 1 if rec["a13"]["status"] == "FAIL" else 0
                continue
            hp = rec.get("hparams") or {}
            alpha = float(hp["ridge_alpha"])
            knn_k = int(hp["knn_k"])
            d = hp.get("primary_d")
            final = lc.load_final_latent(cache_dir, method)
            Z = final["Z"]
            if d is not None and Z.shape[1] > int(d):
                Z = Z[:, : int(d)]
            y_t = np.asarray(target_y[tname], dtype=float)
            a13 = sm.a13_scalar_shifts(
                Z, y_t, train_ok, eval_mask,
                alpha=alpha, k=knn_k, shift_fracs=shift_fracs,
                kind=kinds[tname], pass_min=pass_min,
            )
            # Drop per-shift rows from secondary_summary to keep file small
            a13_store = {k: v for k, v in a13.items() if k != "shifts"}
            a13_store["n_shifts"] = len(a13.get("shifts") or [])
            rec["a13"] = a13_store
            sec["targets"][method][tname] = rec
            slim["targets"][method][tname] = {
                "status": a13_store.get("status"),
                "ridge_pass": a13_store.get("ridge_pass"),
                "knn_pass": a13_store.get("knn_pass"),
                "ridge_median_minus_floor": a13_store.get("ridge_median_minus_floor"),
                "knn_median_minus_floor": a13_store.get("knn_median_minus_floor"),
                "ridge_null_norm": a13_store.get("ridge_null_norm"),
                "knn_null_norm": a13_store.get("knn_null_norm"),
            }
            if a13_store.get("status") == "PASS":
                n_ok += 1
            else:
                n_fail += 1

    sec["a13_secondary"] = {
        "n_shifts": n_shifts,
        "pass_min": pass_min,
        "wall_bin_meta": wall_meta,
        "move_meta": move_meta,
        "elapsed_s": time.perf_counter() - t0,
    }
    sec_path.write_text(json.dumps(sec, indent=2, default=str) + "\n")
    (unit_dir / "a13_secondary.json").write_text(
        json.dumps(slim, indent=2, default=str) + "\n"
    )
    return {
        "unit_dir": str(unit_dir),
        "session": session,
        "k": int(uc["k"]),
        "status": "ok",
        "n_pass_cells": n_ok,
        "n_fail_cells": n_fail,
        "elapsed_s": time.perf_counter() - t0,
    }


def _worker(path: str) -> dict[str, Any]:
    return run_unit(Path(path))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--unit-dir", type=Path, default=None)
    p.add_argument("--all-completed", action="store_true")
    p.add_argument("--max-workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)

    if args.unit_dir:
        print(json.dumps(run_unit(args.unit_dir), indent=2))
        return

    units = sorted(
        d.parent for d in OUT_ROOT.glob("*/subsample_*/unit_complete.json")
    )
    if args.limit:
        units = units[: args.limit]
    print(f"A13SEC_START n_todo={len(units)} workers={args.max_workers}", flush=True)
    n_ok = n_fail = n_skip = 0
    with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
        futs = {ex.submit(_worker, str(u)): u for u in units}
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                n_fail += 1
                print(f"FAIL {futs[fut]} {type(exc).__name__}: {exc}", flush=True)
                continue
            st = r.get("status")
            if st == "skip":
                n_skip += 1
            elif st == "ok":
                n_ok += 1
                print(
                    f"{r['session']} k={r['k']} ok "
                    f"pass_cells={r['n_pass_cells']} fail_cells={r['n_fail_cells']} "
                    f"{r['elapsed_s']:.1f}s",
                    flush=True,
                )
            else:
                n_fail += 1
                print(f"FAIL {r}", flush=True)
    print(f"A13SEC_EXIT n_ok={n_ok} n_fail={n_fail} n_skip={n_skip}", flush=True)


if __name__ == "__main__":
    main()
