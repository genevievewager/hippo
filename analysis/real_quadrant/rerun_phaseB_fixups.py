#!/usr/bin/env python3
"""Re-run Phase B fixups on cached latents only (no new latent fits).

1. Categorical: wall_distance_bin + movement_state (logreg+kNN+EMA+A13)
2. Learned + analytic derived baselines for wall dist/bin and movement_state
3. Exploratory speed_1s target (1 s position-derived)

Merges into existing ``phaseB_results.json`` per session; leaves other targets.
"""
from __future__ import annotations

import argparse
import json
import os
# Avoid OpenBLAS/OMP oversubscription under ProcessPoolExecutor.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from analysis.real_quadrant.adapter import (
    HF_REGION_ALLOWLIST,
    _room_boundary,
    _room_polygon_global,
)
from analysis.real_quadrant.posthoc_smooth import EMA_TAUS_S
from analysis.real_quadrant.run_m3_v2_phaseB import (
    PHASE_A_ROOT,
    PHASE_B_ROOT,
    _load_align_extras,
    _load_v2_cohort,
    _phase_a_session_dir,
    _phase_b_out,
    _slim_ema,
)
from analysis.real_quadrant.secondary_decode import (
    beyond_position_control,
    beyond_speed_control,
    decode_target_from_cache,
    learned_beyond_position,
    learned_beyond_speed,
    oof_ridge_predict,
    prepare_categorical_target,
    select_hparams_from_fold_cache,
)
from analysis.real_quadrant.secondary_metrics import (
    fit_predict_ridge_scaled,
    normalized_continuous_error,
)
from analysis.real_quadrant.secondary_targets import (
    SPEED_1S_WINDOW_S,
    SPEED_WINDOW_S,
    build_secondary_target_table,
    position_derived_speed,
)
from realtime.quadrant_n5 import load_quadrant_n5_yaml
from realtime.quadrant_n5_run import _git_sha, require_clean_git_for_real_data


def _load_pred_xy(
    contract: Path, method: str, n_eval: int, *, prefer_smooth: bool = True,
) -> np.ndarray | None:
    """Load Phase A eval-block position predictions (raw+EMA Ridge preferred)."""
    pred_path = contract / "predictions.npz"
    if not pred_path.is_file():
        return None
    preds = np.load(pred_path)
    keys = [
        f"pred_{method}_smooth_ridge", f"pred_{method}_ridge",
        f"ridge_{method}", method,
    ]
    if not prefer_smooth:
        keys = [f"pred_{method}_ridge", f"pred_{method}_smooth_ridge",
                f"ridge_{method}", method]
    for key in keys:
        if key in preds.files:
            arr = np.asarray(preds[key], dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) == n_eval:
                return arr[:, :2]
    return None


def _position_tau_s(contract: Path, method: str, default: float = 0.25) -> float:
    """EMA τ used for Phase A position raw_smooth / method_smooth if recorded."""
    # prefer provenance / results beside contract
    for name in ("results.json", "source_summary.json"):
        p = contract.parent / name
        if not p.is_file():
            continue
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        # common shapes
        for path in (
            ["by_method", method, "ridge_ema", "tau_s"],
            ["methods", method, "ema_tau_s"],
        ):
            cur = obj
            ok = True
            for k in path:
                if not isinstance(cur, dict) or k not in cur:
                    ok = False
                    break
                cur = cur[k]
            if ok and cur is not None:
                return float(cur)
    return float(default)


def _oof_xy_ema(
    Z: np.ndarray,
    y_xy: np.ndarray,
    train_ok: np.ndarray,
    times: np.ndarray,
    *,
    alpha: float,
    tau_s: float,
) -> np.ndarray:
    """OOF Ridge position on train blocks, then causal EMA (full-length)."""
    from analysis.real_quadrant.posthoc_smooth import causal_ema

    xy_oof = oof_ridge_predict(Z, y_xy, train_ok, times, alpha=alpha)
    # fill any train gaps left by incomplete folds with NaN-safe hold
    out = np.asarray(xy_oof, dtype=float).copy()
    if out.ndim == 1:
        out = out.reshape(-1, 1)
    # causal EMA ignores NaN poorly — interpolate train OOF along time lightly
    for d in range(out.shape[1]):
        col = out[:, d]
        ok = np.isfinite(col)
        if ok.sum() < 10:
            continue
        # linear fill only within train_ok span for EMA continuity
        idx = np.arange(len(col))
        col2 = col.copy()
        if (~ok).any():
            col2[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
        out[:, d] = col2
    sm = causal_ema(out, times, float(tau_s))
    # restore NaN outside train (g must not see test)
    sm = np.asarray(sm, dtype=float)
    sm[~train_ok] = np.nan
    return sm


def _room_poly_local(session: str, x_g: np.ndarray, y_g: np.ndarray) -> np.ndarray:
    from analysis.real_quadrant.m2_diagnostics import _room_outline_local
    return _room_outline_local(session, "A")


def fixup_session(
    session: str, *, bridge: bool = False, derived_only: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    phase_a_dir = _phase_a_session_dir(session, bridge=bridge)
    contract = phase_a_dir / "figure_contract"
    cache_dir = phase_a_dir / "latent_cache"
    phase_b_dir = _phase_b_out(session)
    results_path = phase_b_dir / "phaseB_results.json"
    if not results_path.is_file():
        raise FileNotFoundError(results_path)
    results = json.loads(results_path.read_text())

    arrays = np.load(contract / "arrays.npz")
    decode_times = np.asarray(arrays["decode_times"], float)
    train_ok = np.asarray(arrays["train_ok"], bool)
    eval_mask = np.asarray(arrays["eval_mask"], bool)
    y_xy = np.asarray(arrays["y"], float)
    valid = np.asarray(arrays["valid"], bool)

    extras = _load_align_extras(session, decode_times)
    # room-local xy already in arrays["y"]
    poly = _room_poly_local(session, extras["x_global"], extras["y_global"])
    targets = build_secondary_target_table(
        x=y_xy[:, 0], y=y_xy[:, 1], times=decode_times,
        polygon_xy_local=poly,
        hd_deg=extras["hd_deg"], tracker_v=extras["tracker_v"],
        valid=valid,
    )
    # noise estimate for caption (per session; cohort median later)
    sp250 = targets["speed"]
    sp1s = targets["speed_1s"]
    ok_sp = np.isfinite(sp250) & np.isfinite(sp1s) & valid
    noise_med = float(np.median(np.abs(sp250[ok_sp] - sp1s[ok_sp]))) if ok_sp.any() else float("nan")

    wall_bin, wall_meta = prepare_categorical_target(
        targets["wall_distance_bin"], train_ok, eval_mask,
    )
    move_st, move_meta = prepare_categorical_target(
        targets["movement_state"], train_ok, eval_mask,
    )

    cfg = load_quadrant_n5_yaml()
    from realtime.quadrant_n5_run import ridge_alpha_grid
    a13cfg = (cfg.get("audits") or {}).get("a13") or {}
    n_shifts = int(a13cfg.get("n_shifts", 5))
    lo = float(a13cfg.get("shift_frac_lo", 0.25))
    hi = float(a13cfg.get("shift_frac_hi", 0.75))
    shift_fracs = list(np.linspace(lo, hi, n_shifts))
    pass_min = float(a13cfg.get("pass_min_cm", 0.0))
    meta = json.loads((cache_dir / "meta.json").read_text())
    latent_dims = list(meta.get("latent_dims") or [3, 5, 10, 20, 40, 80])
    nested_fit_d = meta.get("nested_fit_d")
    alphas = [float(a) for a in ridge_alpha_grid(cfg)]
    ks = [int(k) for k in cfg["decoders"]["knn_k"]]

    methods = list(results.get("methods") or [])
    results["class_merge"] = {
        "wall_distance_bin": wall_meta,
        "movement_state": move_meta,
    }
    results["git_sha_phaseB_fixup"] = _git_sha()
    results["sklearn_version"] = sklearn.__version__
    results["speed_noise_median_abs_250ms_minus_1s"] = noise_med
    results["fixup_note"] = (
        "categorical re-decode without multi_class; learned derived; speed_1s exploratory"
    )

    n_eval = int(eval_mask.sum())
    eval_index_full = np.where(eval_mask)[0]

    for method in methods:
        method_out = results["by_method"].setdefault(method, {})
        # load final Z for OOF position/speed
        from analysis.real_quadrant import latent_cache as lcache
        try:
            final = lcache.load_final_latent(cache_dir, method)
        except Exception as exc:
            method_out["_fixup_error"] = f"no final latent: {exc}"
            continue
        Z_full = np.asarray(final["Z"], float)

        # seed d from an existing continuous target (target-independent latents);
        # categorical still selects k via fold cache on a short dim list
        seed_d = None
        for seed_t in ("distance_to_wall", "speed", "pc_v"):
            hp0 = ((method_out.get(seed_t) or {}).get("hparams") or {})
            if hp0.get("primary_d") is not None or method in ("raw", "raw_lag"):
                seed_d = hp0.get("primary_d")
                seed_alpha = float(hp0.get("ridge_alpha") or 1000.0)
                break
        else:
            seed_alpha = 1000.0

        # --- categorical targets ---
        if derived_only:
            pass  # leave existing categorical / speed_1s rows untouched
        for tname, y_t, meta_c in (
            ("wall_distance_bin", wall_bin, wall_meta),
            ("movement_state", move_st, move_meta),
        ) if not derived_only else ():
            if not meta_c.get("evaluable", True):
                method_out[tname] = {"skipped": True, "reason": meta_c}
                continue
            try:
                # restrict d grid: seed ± neighbors (or raw None)
                if method in ("raw", "raw_lag"):
                    dims_use = [None]
                elif seed_d is not None:
                    nearby = sorted({
                        int(d) for d in latent_dims
                        if abs(int(d) - int(seed_d)) <= max(int(seed_d), 10) // 2
                        or int(d) == int(seed_d)
                    } | {int(seed_d)})
                    dims_use = nearby[:5] if nearby else [int(seed_d)]
                else:
                    dims_use = [int(d) for d in latent_dims if int(d) <= 40][:5]
                hp = select_hparams_from_fold_cache(
                    cache_dir, method, y_t, train_ok,
                    latent_dims=[d for d in dims_use if d is not None] or [2, 3, 5],
                    nested_fit_d=(None if method in ("raw", "raw_lag") else nested_fit_d),
                    alphas=[seed_alpha], ks=ks, kind="categorical",
                )
                if method in ("raw", "raw_lag"):
                    hp["primary_d"] = None
                dec = decode_target_from_cache(
                    cache_dir, method, y_t, train_ok, eval_mask,
                    kind="categorical", hparams=hp, times=decode_times,
                    shift_fracs=shift_fracs, pass_min=pass_min,
                    apply_ema=True, ema_taus_s=EMA_TAUS_S,
                )
                slim = {
                    k: v for k, v in dec.items()
                    if k not in ("pred_ridge", "pred_knn", "eval_index", "pred_full")
                }
                for ek in ("ridge_ema", "knn_ema"):
                    if ek in slim:
                        # keep confusion; slim scores only for size
                        conf = (slim[ek] or {}).get("confusion")
                        slim[ek] = _slim_ema(slim[ek])
                        if conf is not None:
                            slim[ek]["confusion"] = conf
                method_out[tname] = slim
            except Exception as exc:
                method_out[tname] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # --- speed_1s exploratory (reuse speed d/alpha/k; retune EMA τ only) ---
        if not derived_only:
            try:
                y_s1 = targets["speed_1s"]
                hp_speed = dict((method_out.get("speed") or {}).get("hparams") or {})
                if not hp_speed:
                    hp_speed = select_hparams_from_fold_cache(
                        cache_dir, method, y_s1, train_ok,
                        latent_dims=[int(d) for d in latent_dims if int(d) <= 40][:5] or [5, 10, 20],
                        nested_fit_d=(None if method in ("raw", "raw_lag") else nested_fit_d),
                        alphas=alphas[::3] or [1.0, 100.0, 1000.0], ks=ks, kind="continuous",
                    )
                dec = decode_target_from_cache(
                    cache_dir, method, y_s1, train_ok, eval_mask,
                    kind="continuous", hparams=hp_speed, times=decode_times,
                    shift_fracs=shift_fracs, pass_min=pass_min,
                    apply_ema=True, ema_taus_s=EMA_TAUS_S,
                )
                slim = {
                    k: v for k, v in dec.items()
                    if k not in ("pred_ridge", "pred_knn", "eval_index")
                }
                for ek in ("ridge_ema", "knn_ema"):
                    if ek in slim:
                        slim[ek] = _slim_ema(slim[ek])
                slim["exploratory"] = True
                slim["note"] = (
                    f"1s position-derived speed (window={SPEED_1S_WINDOW_S}s); "
                    f"primary remains {SPEED_WINDOW_S}s; "
                    f"tracking-noise |speed_250ms-speed_1s| median={noise_med:.3f} cm/s"
                )
                method_out["speed_1s"] = slim
            except Exception as exc:
                method_out["speed_1s"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # --- learned + analytic derived (same raw+EMA Ridge xy for both) ---
        wall_rec = method_out.get("distance_to_wall") or {}
        hp_wall = (wall_rec.get("hparams") or {})
        alpha = float(hp_wall.get("ridge_alpha") or seed_alpha)
        d_sel = hp_wall.get("primary_d")
        Z = Z_full if d_sel is None else Z_full[:, : int(d_sel)]
        tau_xy = _position_tau_s(contract, method, default=0.25)

        # (a) OOF Ridge on train blocks → causal EMA; non-train stay NaN
        xy_oof = _oof_xy_ema(
            Z, y_xy, train_ok, decode_times, alpha=alpha, tau_s=tau_xy,
        )
        # (c) test: Phase A pred_*_smooth_ridge (raw+EMA) preferred
        xy_te = _load_pred_xy(contract, method, n_eval, prefer_smooth=True)
        if xy_te is None:
            mtr = train_ok & np.isfinite(y_xy).all(1)
            xy_te_raw = fit_predict_ridge_scaled(
                Z[mtr], y_xy[mtr], Z[eval_mask], alpha,
            )
            from analysis.real_quadrant.posthoc_smooth import causal_ema
            # EMA over eval times only (causal within eval block)
            xy_te = causal_ema(
                np.asarray(xy_te_raw, float), decode_times[eval_mask], float(tau_xy),
            )

        try:
            analytic = beyond_position_control(
                xy_te, targets["distance_to_wall"], wall_bin, poly, eval_index_full,
            )
            tr = train_ok & valid & np.isfinite(targets["distance_to_wall"])
            d_true_te = targets["distance_to_wall"][eval_index_full]
            sc_a = normalized_continuous_error(
                np.asarray(analytic["pred_wall_dist"], float),
                np.asarray(d_true_te, float),
                targets["distance_to_wall"][tr],
                use_median_floor=True,
            )
            analytic["derived_distance_mae"] = float(sc_a["median_error"])
            analytic["derived_distance_normalized_error"] = float(sc_a["normalized_error"])
            analytic_slim = {
                k: v for k, v in analytic.items()
                if k not in ("pred_wall_dist", "pred_wall_bin")
            }
            learned = learned_beyond_position(
                xy_oof, xy_te, targets["distance_to_wall"], wall_bin,
                train_ok, eval_index_full, decode_times, polygon_xy_local=poly,
            )
            learned_slim = {
                k: v for k, v in learned.items()
                if k not in ("pred_wall_dist", "pred_wall_bin")
            }
            learned_attach = {
                "label": learned_slim.get("label"),
                "g_distance": learned_slim.get("g_distance"),
                "knn_k_distance": learned_slim.get("knn_k_distance"),
                "derived_distance_mae": learned_slim.get("derived_distance_mae"),
                "derived_distance_normalized_error": learned_slim.get(
                    "derived_distance_normalized_error"
                ),
                "oof_note": learned_slim.get("oof_note"),
                "xy_source": {
                    "train": "OOF Ridge on train-block latents + causal EMA",
                    "test": "pred_*_smooth_ridge (raw+EMA) or fallback Ridge+EMA",
                    "tau_s": tau_xy,
                    "ridge_alpha": alpha,
                },
            }
            if "distance_to_wall" in method_out and isinstance(method_out["distance_to_wall"], dict):
                method_out["distance_to_wall"]["beyond_position_analytic"] = analytic_slim
                method_out["distance_to_wall"]["beyond_position_learned"] = learned_attach
            if "wall_distance_bin" in method_out and isinstance(method_out["wall_distance_bin"], dict):
                method_out["wall_distance_bin"]["beyond_position_analytic"] = {
                    "label": analytic_slim.get("label"),
                    "derived_wall_bin": analytic_slim.get("derived_wall_bin"),
                }
                method_out["wall_distance_bin"]["beyond_position_learned"] = {
                    "label": learned_slim.get("label"),
                    "g_bin": learned_slim.get("g_bin"),
                    "knn_k_bin": learned_slim.get("knn_k_bin"),
                    "derived_wall_bin": learned_slim.get("derived_wall_bin"),
                }
        except Exception as exc:
            method_out["_beyond_wall_error"] = f"{type(exc).__name__}: {exc}"

        try:
            speed_true = np.asarray(targets["speed"], float)
            speed_y = speed_true.reshape(-1, 1)
            speed_oof = _oof_xy_ema(
                Z, speed_y, train_ok, decode_times, alpha=alpha, tau_s=tau_xy,
            )
            if np.asarray(speed_oof).ndim == 2:
                speed_oof = np.asarray(speed_oof)[:, 0]
            mtr = train_ok & np.isfinite(speed_true)
            speed_te_raw = fit_predict_ridge_scaled(
                Z[mtr], speed_true[mtr], Z[eval_mask], alpha,
            )
            from analysis.real_quadrant.posthoc_smooth import causal_ema
            speed_te = causal_ema(
                np.asarray(speed_te_raw, float).reshape(-1, 1),
                decode_times[eval_mask], float(tau_xy),
            )[:, 0]
            analytic_m = beyond_speed_control(speed_te, move_st, eval_index_full)
            analytic_m_slim = {
                k: v for k, v in analytic_m.items() if k != "pred_movement_state"
            }
            learned_m = learned_beyond_speed(
                speed_oof, speed_te, move_st, train_ok, eval_index_full, decode_times,
            )
            learned_m_slim = {
                k: v for k, v in learned_m.items() if k != "pred_movement_state"
            }
            if "movement_state" in method_out and isinstance(method_out["movement_state"], dict):
                method_out["movement_state"]["beyond_speed_analytic"] = analytic_m_slim
                method_out["movement_state"]["beyond_speed_learned"] = learned_m_slim
        except Exception as exc:
            method_out["_beyond_speed_error"] = f"{type(exc).__name__}: {exc}"

    # refresh secondary_targets.npz with speed_1s + merged labels
    npz_path = phase_b_dir / "secondary_targets.npz"
    prev = dict(np.load(npz_path)) if npz_path.is_file() else {}
    np.savez_compressed(
        npz_path,
        distance_to_wall=targets["distance_to_wall"],
        wall_distance_bin=wall_bin,
        speed=targets["speed"],
        speed_1s=targets["speed_1s"],
        acceleration=targets["acceleration"],
        movement_state=move_st,
        head_direction_sincos=targets["head_direction_sincos"],
        pc_v=targets["pc_v"] if targets["pc_v"] is not None else np.array([]),
        valid=targets["valid"],
        decode_times=decode_times,
        speed_noise_median_abs_250ms_minus_1s=np.array([noise_med]),
    )

    results_path.write_text(json.dumps(results, indent=2, default=str) + "\n")
    wall = time.perf_counter() - t0
    return {
        "ok": True, "session": session, "bridge": bridge, "wall_s": wall,
        "noise_med": noise_med, "sklearn": sklearn.__version__,
        "git_sha_phaseB": _git_sha(),
    }


def _job(sel: dict[str, Any]) -> dict[str, Any]:
    session = sel["session"]
    bridge = bool(sel.get("bridge", False))
    derived_only = bool(sel.get("derived_only", False))
    print(f"FIXUP start {session} bridge={bridge} derived_only={derived_only}", flush=True)
    try:
        rec = fixup_session(session, bridge=bridge, derived_only=derived_only)
        print(
            f"PROGRESS fixup session={session} ok=True wall_s={rec['wall_s']:.1f} "
            f"noise={rec['noise_med']:.3f}",
            flush=True,
        )
        return rec
    except Exception as exc:
        print(f"PROGRESS fixup session={session} ok=False err={exc}", flush=True)
        return {
            "ok": False, "session": session, "bridge": bridge,
            "error": f"{type(exc).__name__}: {exc}", "wall_s": 0.0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=str, default=None)
    ap.add_argument("--bridge", action="store_true")
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--derived-only", action="store_true",
        help="Recompute learned/analytic derived baselines only (skip cat/speed_1s)",
    )
    args = ap.parse_args(argv)

    print(f"sklearn.__version__={sklearn.__version__}", flush=True)
    require_clean_git_for_real_data()
    print(f"git_sha_phaseB={_git_sha()}", flush=True)
    print(f"PHASE_B_ROOT={PHASE_B_ROOT}", flush=True)

    cohort = _load_v2_cohort(include_bridge=bool(args.bridge))
    selected = list(cohort["selected_sessions"])
    if args.session:
        selected = [s for s in selected if s["session"] == args.session] or [
            {"session": args.session, "animal": args.session.split("_", 1)[0], "bridge": False}
        ]
    elif args.smoke:
        selected = selected[:1]
    for s in selected:
        s["derived_only"] = bool(args.derived_only)

    print(
        f"COHORT n={len(selected)} workers={args.max_workers} "
        f"derived_only={args.derived_only}",
        flush=True,
    )
    t0 = time.perf_counter()
    results = []
    workers = max(1, int(args.max_workers))
    if workers == 1 or len(selected) == 1:
        for sel in selected:
            results.append(_job(sel))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_job, sel): sel["session"] for sel in selected}
            for fut in as_completed(futs):
                results.append(fut.result())
        order = {s["session"]: i for i, s in enumerate(selected)}
        results.sort(key=lambda r: order.get(r["session"], 999))

    # update top-level index
    top_path = PHASE_B_ROOT / "phaseB_results.json"
    top = json.loads(top_path.read_text()) if top_path.is_file() else {"results": []}
    by_sess = {r["session"]: r for r in top.get("results") or []}
    for r in results:
        prev = by_sess.get(r["session"]) or {}
        by_sess[r["session"]] = {
            **prev,
            "ok": bool(r.get("ok")),
            "session": r["session"],
            "bridge": r.get("bridge"),
            "error": r.get("error"),
            "wall_s_fixup": r.get("wall_s"),
            "git_sha_phaseB": r.get("git_sha_phaseB") or prev.get("git_sha_phaseB"),
            "sklearn_version": sklearn.__version__,
            "fixup": True,
        }
    top["results"] = [by_sess[s["session"]] for s in selected if s["session"] in by_sess]
    # keep any sessions not in this run
    for sess, row in by_sess.items():
        if sess not in {s["session"] for s in selected}:
            top["results"].append(row)
    top["git_sha_phaseB_fixup"] = _git_sha()
    top["sklearn_version"] = sklearn.__version__
    top["n_ok"] = sum(1 for r in top["results"] if r.get("ok"))
    top["n_total"] = len(top["results"])
    top["wall_s_fixup"] = time.perf_counter() - t0
    top_path.write_text(json.dumps(top, indent=2, default=str) + "\n")
    print(json.dumps({
        "n_ok": top["n_ok"], "n_total": top["n_total"],
        "sklearn": sklearn.__version__, "wall_s": top["wall_s_fixup"],
    }, indent=2), flush=True)
    return 0 if top["n_ok"] == top["n_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
