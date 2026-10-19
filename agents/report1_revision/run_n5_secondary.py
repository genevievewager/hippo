"""Priority 0: §10 secondary decode on frozen N=5 sims (addendum).

Reads live ``hippo/outputs/quadrant_n5/seed_*/sim`` read-only (or extracted
archive under ``n5_inputs/``). Writes caches + secondaries under
``outputs/report1_revision/n5_sec/`` only — never mutates the frozen N=5
tree. Position tidy tables stay byte-identical (checked via SHA baseline).

Pipeline per seed:
  1. Build observation bundle (full N=5 population, 100 cm square).
  2. RO ``analyze_source`` with ``save_latent_cache`` + figure_contract
     into a writable unit dir (fold latents were never on disk for N=5).
  3. §10 secondaries with per-target d / inner CV, ridge+kNN, A13
     (20 shifts), then derived-from-decoded baselines.
  4. Tidy rows with ``arm = "n5"``.

Usage::

    python -m agents.report1_revision.run_n5_secondary --max-workers 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agents.report1_revision.ro_modules import (
    BASE_SHA,
    TARGET_SHA,
    latent_cache,
    ro_analyze_source,
    secondary_decode,
    secondary_targets,
)
from agents.report1_revision.run_matched_sim import (
    _movement_direction_deg,
    square_polygon,
)
from realtime.data_loading import load_simulation_data, make_decode_times
from realtime.quadrant_n5 import load_quadrant_n5_yaml
from realtime.quadrant_n5_run import _position, prepared_source_bundle
from realtime.spike_binner import build_causal_spike_matrix
from realtime.timing import extract_behavior_times
from realtime.train_decoder import align_behavior_to_decoder_times, causal_train_test_split

REPO = Path(__file__).resolve().parents[2]
# Live frozen tree (read-only). Prefer over archive extract when present.
LIVE_N5 = Path("/home/gmwager/projects/hippo/outputs/quadrant_n5")
N5_INPUTS = REPO / "outputs" / "report1_revision" / "n5_inputs"
OUT_ROOT = REPO / "outputs" / "report1_revision" / "n5_sec"
AGG = REPO / "outputs" / "report1_revision" / "aggregates"
LOG_DIR = REPO / "outputs" / "report1_revision" / "logs"
TIDY_BASELINE = REPO / "outputs" / "report1_revision" / "draft" / "n5_tidy_sha_baseline.txt"
FROZEN_TIDY = Path("/home/gmwager/projects/hippo/outputs/quadrant_n5/figures/data")

METHODS = ("raw", "raw_lag", "pca", "dm", "lds", "gpfa")
def _n5_root() -> Path:
    if (N5_INPUTS / "seed_0" / "sim").is_dir():
        return N5_INPUTS
    if (LIVE_N5 / "seed_0" / "sim").is_dir():
        return LIVE_N5
    raise FileNotFoundError(
        f"No N=5 sim at {N5_INPUTS} or {LIVE_N5}; extract archive first"
    )


def assert_frozen_tidy_unchanged() -> None:
    if not TIDY_BASELINE.is_file():
        return
    for line in TIDY_BASELINE.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        expect, name = parts[0], parts[-1]
        path = FROZEN_TIDY / name
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h != expect:
            raise RuntimeError(f"frozen tidy mutated: {name}")


def _load_seed_bundle(seed: int, cfg: dict[str, Any]) -> tuple[dict, dict, pd.DataFrame]:
    root = _n5_root()
    sdir = root / f"seed_{seed}" / "sim"
    regions = list(cfg["unit_inclusion"]["regions"])
    data = load_simulation_data(sdir, "sorted", include_regions=regions)
    units_df = data["units_df"]
    unit_ids = list(units_df["unit_id"].astype(str))
    W = float(cfg["features"]["window_s"])
    update_dt = float(cfg["features"]["update_dt"])
    behavior_times = extract_behavior_times(data["behavior_df"])
    decode_times = make_decode_times(
        data["session_duration"], W, update_dt, behavior_times=behavior_times,
    )
    X_counts = build_causal_spike_matrix(
        data["spikes_df"], unit_ids, decode_times, W,
    )
    beh = align_behavior_to_decoder_times(data["behavior_df"], decode_times)
    y = _position(beh)
    summary = json.loads((sdir / "summary.json").read_text())
    arena = float(summary.get("arena_size_cm") or 100.0)
    # Prefer frozen seed streams so RNGs align with N=5
    frozen_ss = root / f"seed_{seed}" / "sorted" / "source_summary.json"
    if not frozen_ss.is_file():
        raise FileNotFoundError(f"missing frozen source_summary: {frozen_ss}")
    streams = json.loads(frozen_ss.read_text())["seed_streams"]
    methods_seed = int(streams["methods"])
    if int(len(unit_ids)) != 86:
        # Soft check — frozen N=5 is 86 units; refuse silent wrong inclusion
        raise RuntimeError(
            f"seed_{seed}: expected 86 units after inclusion, got {len(unit_ids)}"
        )
    bundle = prepared_source_bundle(
        X_counts=X_counts,
        y=y,
        decode_times=decode_times,
        unit_ids=unit_ids,
        units_df=units_df,
        arena_cm=arena,
        segment_t0=float(decode_times[0]),
        segment_t1=float(decode_times[-1]) + update_dt,
        apply_segment_trims=False,
        y_is_room_local=True,
        meta={"seed": seed, "arm": "n5", "methods_seed": methods_seed},
    )
    beh = beh.copy()
    beh["movement_direction_deg"] = _movement_direction_deg(beh)
    return bundle, streams, beh


def _run_secondaries_with_a13(
    out_dir: Path,
    bundle: dict[str, Any],
    beh: pd.DataFrame,
    cfg: dict[str, Any],
    methods: tuple[str, ...],
) -> dict[str, Any]:
    st = secondary_targets()
    sd = secondary_decode()
    lc = latent_cache()
    y = np.asarray(bundle["y"], float)
    times = np.asarray(bundle["decode_times"], float)
    poly = square_polygon(float(bundle["arena_cm"]))
    hd = np.asarray(beh["movement_direction_deg"], float)
    table = st.build_secondary_target_table(
        x=y[:, 0], y=y[:, 1], times=times,
        polygon_xy_local=poly, hd_deg=hd, tracker_v=None,
        valid=np.asarray(bundle["target_valid"], bool),
    )
    train_mask, test_mask = causal_train_test_split(
        times, float(cfg["split"]["train_frac"]), gap_s=float(cfg["split"]["gap_s"]),
    )
    train_ok = train_mask & np.asarray(bundle["target_valid"], bool)
    eval_mask = test_mask & np.asarray(bundle["target_valid"], bool)
    cache_dir = lc.cache_root(out_dir)
    alphas = [
        float(a) for a in np.logspace(
            np.log10(float(cfg["decoders"]["ridge_alpha_lo"])),
            np.log10(float(cfg["decoders"]["ridge_alpha_hi"])),
            int(cfg["decoders"]["ridge_alpha_n"]),
        )
    ]
    ks = [int(k) for k in cfg["decoders"]["knn_k"]]
    dims = [int(d) for d in cfg["latent_dims"]]
    nested_fit_d = int(cfg["nested_fit_d"])
    a13cfg = (cfg.get("phase3") or {}).get("a13") or {}
    n_shifts = int(a13cfg.get("n_shifts", 20))
    lo = float(a13cfg.get("shift_frac_lo", 0.25))
    hi = float(a13cfg.get("shift_frac_hi", 0.75))
    shift_fracs = list(np.linspace(lo, hi, n_shifts))
    pass_min = float(a13cfg.get("pass_min_cm", -2.0))

    target_specs = [
        ("distance_to_wall", table["distance_to_wall"], "continuous"),
        ("wall_distance_bin", table["wall_distance_bin"], "categorical"),
        ("speed", table["speed"], "continuous"),
        ("acceleration", table["acceleration"], "continuous"),
        ("head_direction", table["head_direction_sincos"], "circular"),
        ("movement_state", table["movement_state"], "categorical"),
    ]
    out: dict[str, Any] = {
        "targets": {},
        "hd_label": "movement_direction",
        "arm": "n5",
        "a13_n_shifts": n_shifts,
        "a13_pass_min": pass_min,
    }
    for method in methods:
        out["targets"].setdefault(method, {})
        for tname, y_t, kind in target_specs:
            try:
                if kind == "categorical":
                    y_use, prep = sd.prepare_categorical_target(
                        y_t, train_ok, eval_mask,
                    )
                    if not prep.get("evaluable", True):
                        out["targets"][method][tname] = {
                            "status": "skip", "prep": prep,
                        }
                        continue
                else:
                    y_use = y_t
                hparams = sd.select_hparams_from_fold_cache(
                    cache_dir, method, y_use, train_ok,
                    latent_dims=dims, nested_fit_d=nested_fit_d,
                    alphas=alphas, ks=ks, kind=kind,
                )
                dec = sd.decode_target_from_cache(
                    cache_dir, method, y_use, train_ok, eval_mask,
                    kind=kind, hparams=hparams, times=times,
                    shift_fracs=shift_fracs, pass_min=pass_min,
                )
                a13 = dec.get("a13") or {}
                a13_store = {k: v for k, v in a13.items() if k != "shifts"}
                a13_store["n_shifts"] = len(a13.get("shifts") or [])
                out["targets"][method][tname] = {
                    "status": "ok",
                    "hparams": {
                        k: hparams.get(k)
                        for k in ("primary_d", "ridge_alpha", "knn_k")
                    },
                    "ridge": dec.get("ridge"),
                    "knn": dec.get("knn"),
                    "a13": a13_store,
                    "pred_ridge": None,  # drop arrays from JSON
                    "eval_index": None,
                }
                # keep preds for derived on disk
                npz_path = out_dir / "secondary_preds" / f"{method}_{tname}.npz"
                npz_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    npz_path,
                    pred_ridge=np.asarray(dec.get("pred_ridge")),
                    pred_knn=np.asarray(dec.get("pred_knn")),
                    eval_index=np.asarray(dec.get("eval_index")),
                )
            except Exception as exc:  # noqa: BLE001
                out["targets"][method][tname] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
    (out_dir / "secondary_summary.json").write_text(
        json.dumps(out, indent=2, default=str) + "\n"
    )
    return out


def _seed_done(out_dir: Path) -> bool:
    marker = out_dir / "n5_secondary_complete.json"
    sec = out_dir / "secondary_summary.json"
    cache = out_dir / "latent_cache" / "final" / "lds.npz"
    return marker.is_file() and sec.is_file() and cache.is_file()


def run_seed(seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert_frozen_tidy_unchanged()
    cfg = load_quadrant_n5_yaml()
    out_dir = OUT_ROOT / f"seed_{seed}" / "sorted"
    out_dir.mkdir(parents=True, exist_ok=True)
    if _seed_done(out_dir):
        return {"seed": seed, "status": "skip", "reason": "done"}

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    bundle, streams, beh = _load_seed_bundle(seed, cfg)
    analyze_source = ro_analyze_source()
    import sys
    ro_qnr = sys.modules["agents.report1_revision._ro_quadrant_n5_run"]
    prev_out = ro_qnr.OUTPUT_ROOT
    ro_qnr.OUTPUT_ROOT = OUT_ROOT  # models under n5_sec/models/seed_*/
    t_fit = time.perf_counter()
    try:
        analyze_source(
            cfg,
            None,
            "sorted",
            streams,
            seed_index=seed,
            bundle=bundle,
            output_dir=out_dir,
            method_keys=list(METHODS),
            save_figure_contract=True,
            save_latent_cache=True,
        )
    finally:
        ro_qnr.OUTPUT_ROOT = prev_out
    fit_s = time.perf_counter() - t_fit

    # Augment arrays with X_counts like matched (for derived / posthoc)
    arr_path = out_dir / "figure_contract" / "arrays.npz"
    if arr_path.is_file():
        arrays = dict(np.load(arr_path))
        arrays["X_counts"] = np.asarray(bundle["X_counts"], float)
        np.savez_compressed(arr_path, **arrays)

    t_sec = time.perf_counter()
    secondary = _run_secondaries_with_a13(
        out_dir, bundle, beh, cfg, METHODS,
    )
    sec_s = time.perf_counter() - t_sec

    complete = {
        "seed": seed,
        "status": "ok",
        "arm": "n5",
        "n_units": int(len(bundle["unit_ids"])),
        "arena_cm": float(bundle["arena_cm"]),
        "fit_elapsed_s": fit_s,
        "secondary_elapsed_s": sec_s,
        "elapsed_s": time.perf_counter() - t0,
        "base_sha": BASE_SHA,
        "target_module_sha": TARGET_SHA,
        "methods": list(METHODS),
        "hd_label": "movement_direction",
    }
    (out_dir / "n5_secondary_complete.json").write_text(
        json.dumps(complete, indent=2) + "\n"
    )
    assert_frozen_tidy_unchanged()
    return complete


def _worker(seed: int) -> dict[str, Any]:
    return run_seed(seed)


def write_tidy() -> Path:
    """Aggregate n5_sec secondaries → aggregates/data_secondary_n5.csv."""
    from agents.report1_revision.ro_modules import ensure_ro_modules
    import sys

    ensure_ro_modules(include_ro_analyze_source=False)
    st = sys.modules["analysis.real_quadrant.secondary_targets"]
    sm = sys.modules["analysis.real_quadrant.secondary_metrics"]

    rows: list[dict[str, Any]] = []
    for seed in range(5):
        out_dir = OUT_ROOT / f"seed_{seed}" / "sorted"
        sec_path = out_dir / "secondary_summary.json"
        if not sec_path.is_file():
            continue
        sec = json.loads(sec_path.read_text())
        for m, tmap in (sec.get("targets") or {}).items():
            for tname, block in tmap.items():
                if not isinstance(block, dict) or block.get("status") != "ok":
                    continue
                a13 = block.get("a13") or {}
                hp = block.get("hparams") or {}
                for dec in ("ridge", "knn"):
                    dblock = block.get(dec) or {}
                    rows.append({
                        "arm": "n5",
                        "unit": f"seed_{seed}",
                        "animal": f"seed_{seed}",
                        "seed": seed,
                        "rep": m,
                        "target": tname,
                        "decoder": dec,
                        "median_error": dblock.get("median_error") or dblock.get("median_error_rad"),
                        "floor_median_error": (
                            dblock.get("floor_median_error")
                            or dblock.get("floor_median_error_rad")
                        ),
                        "normalized_error": dblock.get("normalized_error"),
                        "balanced_accuracy": dblock.get("balanced_accuracy"),
                        "primary_d": hp.get("primary_d"),
                        "a13_status": a13.get("status"),
                        "hd_label": sec.get("hd_label"),
                    })

        # derived from position predictions
        pred_path = out_dir / "figure_contract" / "predictions.npz"
        arr_path = out_dir / "figure_contract" / "arrays.npz"
        if not pred_path.is_file() or not arr_path.is_file():
            continue
        preds = np.load(pred_path)
        arrays = np.load(arr_path)
        # N=5 predictions.npz uses eval-only arrays; build masks from arrays if present
        if "eval_mask" in arrays.files:
            eval_mask = np.asarray(arrays["eval_mask"], bool)
            train_ok = np.asarray(arrays["train_ok"], bool)
            times = np.asarray(arrays["decode_times"], float)
            y = np.asarray(arrays["y"], float)
        else:
            # fallback: predictions are eval-only
            y = np.asarray(preds["y_true"], float)
            times = np.asarray(preds["t_s"], float)
            eval_mask = np.ones(len(y), bool)
            train_ok = np.zeros(len(y), bool)  # weak — skip derived if no train
        if "y" in arrays.files:
            y_full = np.asarray(arrays["y"], float)
            times_full = np.asarray(arrays["decode_times"], float)
            train_ok = np.asarray(arrays["train_ok"], bool)
            eval_mask = np.asarray(arrays["eval_mask"], bool)
            poly = square_polygon(100.0)
            table = st.build_secondary_target_table(
                x=y_full[:, 0], y=y_full[:, 1], times=times_full,
                polygon_xy_local=poly, hd_deg=None, valid=np.isfinite(y_full).all(1),
            )
            idx_te = np.where(eval_mask)[0]
            idx_tr = np.where(train_ok)[0]
            for m in METHODS:
                for dec in ("ridge", "knn"):
                    key = f"pred_{m}_{dec}"
                    if key not in preds.files:
                        continue
                    yhat = np.asarray(preds[key], float)
                    if yhat.shape[0] != len(idx_te):
                        continue
                    d_hat, b_hat = st.derived_wall_from_xy(
                        yhat[:, 0], yhat[:, 1], poly,
                    )
                    sc = sm.normalized_continuous_error(
                        d_hat, table["distance_to_wall"][idx_te],
                        table["distance_to_wall"][idx_tr], use_median_floor=True,
                    )
                    rows.append({
                        "arm": "n5", "unit": f"seed_{seed}", "animal": f"seed_{seed}",
                        "seed": seed, "rep": f"{m}_derived",
                        "target": "distance_to_wall", "decoder": dec,
                        "median_error": sc["median_error"],
                        "floor_median_error": sc["floor_median_error"],
                        "normalized_error": sc["normalized_error"],
                        "source": "derived_from_decoded_xy",
                    })
                    okb = np.isfinite(b_hat) & np.isfinite(table["wall_distance_bin"][idx_te])
                    if okb.sum() >= 5:
                        scb = sm.categorical_chance_normalized(
                            b_hat[okb].astype(int),
                            table["wall_distance_bin"][idx_te][okb].astype(int),
                        )
                        rows.append({
                            "arm": "n5", "unit": f"seed_{seed}", "animal": f"seed_{seed}",
                            "seed": seed, "rep": f"{m}_derived",
                            "target": "wall_distance_bin", "decoder": dec,
                            "normalized_error": scb["normalized_error"],
                            "balanced_accuracy": scb.get("balanced_accuracy"),
                            "source": "derived_from_decoded_xy",
                        })
                    sp = st.position_derived_speed(yhat[:, 0], yhat[:, 1], times_full[idx_te])
                    scs = sm.normalized_continuous_error(
                        sp, table["speed"][idx_te], table["speed"][idx_tr],
                        use_median_floor=True,
                    )
                    rows.append({
                        "arm": "n5", "unit": f"seed_{seed}", "animal": f"seed_{seed}",
                        "seed": seed, "rep": f"{m}_derived",
                        "target": "speed", "decoder": dec,
                        "median_error": scs["median_error"],
                        "floor_median_error": scs["floor_median_error"],
                        "normalized_error": scs["normalized_error"],
                        "source": "speed_from_decoded_trajectory",
                    })
                    move_hat = st.derived_movement_from_speed(sp)
                    okm = np.isfinite(move_hat) & np.isfinite(table["movement_state"][idx_te])
                    if okm.sum() >= 5:
                        scm = sm.categorical_chance_normalized(
                            move_hat[okm].astype(int),
                            table["movement_state"][idx_te][okm].astype(int),
                        )
                        rows.append({
                            "arm": "n5", "unit": f"seed_{seed}", "animal": f"seed_{seed}",
                            "seed": seed, "rep": f"{m}_derived",
                            "target": "movement_state", "decoder": dec,
                            "normalized_error": scm["normalized_error"],
                            "balanced_accuracy": scm.get("balanced_accuracy"),
                            "source": "derived_from_decoded_speed",
                        })

    AGG.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    path = AGG / "data_secondary_n5.csv"
    df.to_csv(path, index=False)
    assert_frozen_tidy_unchanged()
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-workers", type=int, default=2)
    p.add_argument("--seeds", type=str, default="0,1,2,3,4")
    p.add_argument("--tidy-only", action="store_true")
    args = p.parse_args(argv)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.tidy_only:
        path = write_tidy()
        print(f"TIDY {path}", flush=True)
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    print(
        f"N5SEC_START n_seeds={len(seeds)} workers={args.max_workers} "
        f"root={_n5_root()} out={OUT_ROOT}",
        flush=True,
    )
    assert_frozen_tidy_unchanged()
    n_ok = n_skip = n_fail = 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
        futs = {ex.submit(_worker, s): s for s in seeds}
        for fut in as_completed(futs):
            seed = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                n_fail += 1
                print(f"FAIL seed={seed} {type(exc).__name__}: {exc}", flush=True)
                continue
            if r.get("status") == "skip":
                n_skip += 1
                print(f"seed_{seed} skip", flush=True)
            elif r.get("status") == "ok":
                n_ok += 1
                print(
                    f"seed_{seed} ok fit={r['fit_elapsed_s']:.0f}s "
                    f"sec={r['secondary_elapsed_s']:.0f}s "
                    f"wall={r['elapsed_s']:.0f}s",
                    flush=True,
                )
            else:
                n_fail += 1
                print(f"FAIL {r}", flush=True)
    path = write_tidy()
    wall = time.perf_counter() - t0
    assert_frozen_tidy_unchanged()
    print(
        f"N5SEC_EXIT n_ok={n_ok} n_skip={n_skip} n_fail={n_fail} "
        f"wall_s={wall:.0f} tidy={path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
