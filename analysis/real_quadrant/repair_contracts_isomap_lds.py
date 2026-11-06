"""Rebuild figure_contract + session_report after a partial isomap_lds Phase A.

The isomap_lds-only cohort run overwrote session_report / figure_contract to
raw_lag + isomap_lds. Method JSONs and latent_cache/final still hold the full
grid. This script rebuilds latents, predictions, a13, session_report, and
posthoc *_smooth (including isomap_lds_smooth) from those artifacts — no refit.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from analysis.real_quadrant import latent_cache as lcache
from analysis.real_quadrant.posthoc_smooth import (
    EMA_TAUS_S,
    apply_smoothed_method,
    effective_lag_s,
)
from analysis.real_quadrant.run_m3 import (
    GPFA_CAUSAL_VERIFIED,
    LAG_MAX_S,
    UPDATE_DT_S,
    _git_sha,
    _is_failed_or_skipped,
)
from realtime.quadrant_n5 import load_quadrant_n5_yaml
from realtime.quadrant_n5_run import _fit_predict_knn, _fit_predict_ridge

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "outputs" / "real_quadrant" / "m3_v2"
ROOM = OUT_ROOT / "room_A"

BASE_METHODS = (
    "raw", "raw_lag", "pca", "dm", "lds", "isomap", "isomap_lds", "gpfa",
)
SMOOTH_BASES = ("raw", "pca", "dm", "lds", "isomap_lds")
ORDERED = (
    "raw", "raw_smooth", "raw_lag", "pca", "pca_smooth", "dm", "dm_smooth",
    "lds", "lds_smooth", "isomap", "isomap_lds", "isomap_lds_smooth",
    "gpfa_causal", "gpfa",
)


def _euclid_median(pred: np.ndarray, y: np.ndarray) -> float:
    err = np.linalg.norm(np.asarray(pred) - np.asarray(y), axis=1)
    return float(np.median(err[np.isfinite(err)]))


def _load_Z(cache: Path, method: str, primary_d: int | None) -> np.ndarray:
    blob = lcache.load_final_latent(cache, method)
    Z = np.asarray(blob["Z"], dtype=float)
    if primary_d is not None and Z.shape[1] > int(primary_d):
        Z = Z[:, : int(primary_d)]
    return Z


def repair_session(session: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = ROOM / session
    contract = out_dir / "figure_contract"
    cache = lcache.cache_root(out_dir)
    arrays_path = contract / "arrays.npz"
    if not arrays_path.is_file():
        raise FileNotFoundError(arrays_path)
    if not cache.is_dir():
        raise FileNotFoundError(cache)

    arrays = np.load(arrays_path)
    times = np.asarray(arrays["decode_times"], dtype=float)
    y = np.asarray(arrays["y"], dtype=float)
    train_ok = np.asarray(arrays["train_ok"], dtype=bool)
    eval_mask = np.asarray(arrays["eval_mask"], dtype=bool)
    yte = y[eval_mask]

    summary_path = out_dir / "source_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    floor_med = float(
        (summary.get("floor") or {}).get("median")
        or json.loads((out_dir / "session_report.json").read_text())["floor_median_cm"]
    )
    cfg = load_quadrant_n5_yaml()
    n_blocks = int(cfg["split"]["inner_cv_blocks"])
    gap_s = float(cfg["split"]["gap_s"])

    latents: dict[str, np.ndarray] = {}
    pred_store: dict[str, np.ndarray] = {}
    a13_by: dict[str, Any] = {}
    method_rows: dict[str, dict[str, Any]] = {}
    succeeded: list[str] = []

    for method in BASE_METHODS:
        rec_path = out_dir / f"{method}.json"
        if not rec_path.is_file():
            continue
        rec = json.loads(rec_path.read_text())
        if _is_failed_or_skipped(rec) or rec.get("status") == "failed":
            continue
        if not (cache / "final" / f"{method}.npz").is_file():
            continue
        primary_d = rec.get("primary_d")
        alpha = float(rec["ridge_alpha"])
        knn_k = int(rec.get("knn_k") or 5)
        Z = _load_Z(cache, method, primary_d if method not in ("raw", "raw_lag") else None)
        Ztr, Zte = Z[train_ok], Z[eval_mask]
        ytr = y[train_ok]
        pred_r = _fit_predict_ridge(Ztr, ytr, Zte, alpha)
        pred_k = _fit_predict_knn(Ztr, ytr, Zte, knn_k)
        ridge_med = float(rec.get("ridge", {}).get("median") or _euclid_median(pred_r, yte))
        knn_med = float(rec.get("knn", {}).get("median") or _euclid_median(pred_k, yte))
        latents[method] = Z
        pred_store[f"pred_{method}_ridge"] = pred_r
        pred_store[f"pred_{method}_knn"] = pred_k
        a13_by[method] = rec.get("a13") or {}
        method_rows[method] = {
            "method": method,
            "status": "ok",
            "selected_d": primary_d,
            "ridge_median_cm": ridge_med,
            "normalized_error": ridge_med / floor_med if floor_med > 0 else None,
            "knn_median_cm": knn_med,
            "ridge_alpha": alpha,
            "knn_k": knn_k,
            "a13_status": (rec.get("a13") or {}).get("status"),
            "causal": method != "gpfa",
            "ema_tau_s": None,
        }
        if method == "gpfa":
            method_rows[method]["display_name"] = (
                "offline reference (non-causal smoother)"
            )
            method_rows[method]["role"] = "offline_reference"
        succeeded.append(method)

    # gpfa_causal from cache if present (often no standalone JSON on disk)
    if (cache / "final" / "gpfa_causal.npz").is_file() and GPFA_CAUSAL_VERIFIED:
        blob = lcache.load_final_latent(cache, "gpfa_causal")
        primary_d = blob.get("primary_d")
        alpha = float(blob.get("ridge_alpha") or 1.0)
        a13_by["gpfa_causal"] = {}
        gc_path = out_dir / "gpfa_causal.json"
        if gc_path.is_file():
            gc = json.loads(gc_path.read_text())
            if not _is_failed_or_skipped(gc):
                primary_d = gc.get("primary_d", primary_d)
                alpha = float(gc.get("ridge_alpha", alpha))
                a13_by["gpfa_causal"] = gc.get("a13") or {}
        Z = _load_Z(cache, "gpfa_causal", primary_d)
        latents["gpfa_causal"] = Z
        pred_r = _fit_predict_ridge(Z[train_ok], y[train_ok], Z[eval_mask], alpha)
        ridge_med = _euclid_median(pred_r, yte)
        if gc_path.is_file():
            gc = json.loads(gc_path.read_text())
            if (gc.get("ridge") or {}).get("median") is not None:
                ridge_med = float(gc["ridge"]["median"])
        pred_store["pred_gpfa_causal_ridge"] = pred_r
        method_rows["gpfa_causal"] = {
            "method": "gpfa_causal",
            "status": "ok",
            "selected_d": primary_d,
            "ridge_median_cm": ridge_med,
            "normalized_error": ridge_med / floor_med if floor_med > 0 else None,
            "knn_median_cm": None,
            "ridge_alpha": alpha,
            "causal": True,
            "ema_tau_s": None,
            "a13_status": (a13_by.get("gpfa_causal") or {}).get("status"),
        }
        succeeded.append("gpfa_causal")

    for base in SMOOTH_BASES:
        if base not in latents or base not in method_rows:
            continue
        rec = json.loads((out_dir / f"{base}.json").read_text())
        out = apply_smoothed_method(
            latents[base], y, times, train_ok, eval_mask,
            float(rec["ridge_alpha"]),
            n_blocks=n_blocks, gap_s=gap_s,
        )
        name = f"{base}_smooth"
        ridge_med = float(out["ridge"]["median"])
        method_rows[name] = {
            "method": name,
            "base_method": base,
            "status": "ok",
            "selected_d": rec.get("primary_d"),
            "ridge_median_cm": ridge_med,
            "normalized_error": ridge_med / floor_med if floor_med > 0 else None,
            "knn_median_cm": None,
            "a13_status": None,
            "causal": True,
            "ema_tau_s": out["tau_s"],
            "inner_cv_median_cm": out["inner_cv_median_cm"],
        }
        pred_store[f"pred_{name}_ridge"] = np.asarray(out["pred_eval"], dtype=float)

    for name, row in list(method_rows.items()):
        if row.get("status") not in (None, "ok"):
            continue
        key = f"pred_{name}_ridge"
        if key not in pred_store:
            continue
        lag = effective_lag_s(np.asarray(pred_store[key]), yte)
        # Match run_m3 sign convention: positive = prediction behind truth
        lag_s = lag.get("lag_s")
        if lag_s is not None and np.isfinite(lag_s):
            row["effective_lag_s"] = float(-lag_s)
            row["effective_lag_corr"] = lag.get("corr")
            row["lag_sign_convention"] = "positive_means_prediction_behind_truth"

    ordered = [method_rows[k] for k in ORDERED if k in method_rows]
    for k, row in method_rows.items():
        if k not in {r["method"] for r in ordered}:
            ordered.append(row)

    # Write contract artifacts
    np.savez_compressed(
        contract / "latents.npz",
        **{f"Z_{k}": np.asarray(v, dtype=float) for k, v in latents.items()},
        subsample_rule=np.asarray(["repair_from_latent_cache"]),
    )
    np.savez_compressed(
        contract / "predictions.npz",
        **{k: np.asarray(v, dtype=float) for k, v in pred_store.items()},
    )
    np.savez_compressed(
        out_dir / "predictions.npz",
        **{k: np.asarray(v, dtype=float) for k, v in pred_store.items()},
    )
    (contract / "a13.json").write_text(json.dumps(a13_by, indent=2, default=str) + "\n")

    report = {
        "session": session,
        "seed_index": int(summary.get("seed_index") or 0),
        "n_units": int(summary.get("n_units") or 0),
        "n_train": int(summary.get("n_train") or int(train_ok.sum())),
        "n_eval": int(summary.get("n_eval") or int(eval_mask.sum())),
        "floor_median_cm": floor_med,
        "methods": ordered,
        "failed_methods": {},
        "gpfa_causal_verified": bool(GPFA_CAUSAL_VERIFIED),
        "posthoc_smooth_taus_s": list(EMA_TAUS_S),
        "effective_lag_search": {
            "dt_s": UPDATE_DT_S,
            "max_lag_s": LAG_MAX_S,
            "rule": "argmax mean axis-wise Pearson corr of pred vs truth",
            "sign_convention": "positive_means_prediction_behind_truth",
        },
        "figure_contract_dir": str(contract),
        "config_sha256": summary.get("config_sha256"),
        "git_sha": summary.get("git_sha") or _git_sha(),
        "git_sha_run": _git_sha(),
        "repair_note": "rebuilt from latent_cache + method JSONs after isomap_lds partial Phase A",
    }
    (out_dir / "session_report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )

    # Expand source_summary methods list for bookkeeping (scores stay in JSONs).
    if summary:
        summary["methods"] = [
            {
                "method": m,
                "primary_d": method_rows[m].get("selected_d"),
                "ridge": {"median": method_rows[m]["ridge_median_cm"]},
                "knn": {"median": method_rows[m].get("knn_median_cm")},
                "ridge_alpha": method_rows[m].get("ridge_alpha"),
                "knn_k": method_rows[m].get("knn_k"),
                "a13": a13_by.get(m) or {},
            }
            for m in succeeded
            if m in method_rows
        ]
        summary["repair_note"] = report["repair_note"]
        summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")

    return {
        "ok": True,
        "session": session,
        "n_methods": len(ordered),
        "methods": [m["method"] for m in ordered],
        "wall_s": time.perf_counter() - t0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=str, default=None)
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    cohort = json.loads((OUT_ROOT / "cohort_manifest.json").read_text())
    sessions = [s["session"] for s in cohort["selected_sessions"]]
    if args.session:
        sessions = [args.session]
    elif args.smoke:
        sessions = sessions[:1]

    print(f"repair n={len(sessions)} workers={args.max_workers}", flush=True)
    results: list[dict[str, Any]] = []
    if args.max_workers <= 1 or len(sessions) == 1:
        for s in sessions:
            print(f"repair start {s}", flush=True)
            results.append(repair_session(s))
            print(f"repair done {s} methods={results[-1]['n_methods']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(args.max_workers)) as ex:
            futs = {ex.submit(repair_session, s): s for s in sessions}
            for fut in as_completed(futs):
                s = futs[fut]
                try:
                    r = fut.result()
                except Exception as exc:
                    r = {"ok": False, "session": s, "error": f"{type(exc).__name__}: {exc}"}
                results.append(r)
                print(
                    f"PROGRESS repair session={r.get('session')} ok={r.get('ok')} "
                    f"n_methods={r.get('n_methods')} err={r.get('error')}",
                    flush=True,
                )
    n_ok = sum(1 for r in results if r.get("ok"))
    print(f"repair finished {n_ok}/{len(results)}", flush=True)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
