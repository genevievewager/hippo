"""Matched-sim driver for Report 1 revision (HF cohort, §10 multi-target).

Subsample-major loop: for k in 0..K-1, all sessions at subsample k, then k+1.
Resumable: skip completed (session, k) units with matching config hash.

Usage::

    python -m agents.report1_revision.run_matched_sim --smoke
    python -m agents.report1_revision.run_matched_sim --n-subsamples 10 --max-workers 6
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

from agents.report1_revision.cohort_io import (
    MATCHED_ROOT,
    parse_cohort_local,
    sim_dir,
)
from agents.report1_revision.ro_modules import (
    BASE_SHA,
    TARGET_SHA,
    latent_cache,
    ro_analyze_source,
    secondary_decode,
    secondary_targets,
)
from agents.report1_revision.subsample_units import (
    MASTER_SEED,
    N_SUBSAMPLES,
    child_rng,
    child_seed,
    subsample_unit_ids,
)
from realtime.data_loading import load_simulation_data, make_decode_times
from realtime.quadrant_n5 import derive_seed_streams, load_quadrant_n5_yaml
from realtime.quadrant_n5_run import _position, prepared_source_bundle
from realtime.spike_binner import build_causal_spike_matrix
from realtime.timing import extract_behavior_times
from realtime.train_decoder import align_behavior_to_decoder_times, causal_train_test_split

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "outputs" / "report1_revision" / "matched_sim"
LOG_DIR = REPO / "outputs" / "report1_revision" / "logs"

FULL_METHODS = (
    "raw", "raw_lag", "pca", "dm", "lds", "gpfa",
)
SMOKE_METHODS = ("raw", "pca")
PRIMARY_TARGETS = ("x", "y")  # handled as position in analyze_source
# §10 secondaries (spatial_context dropped)
SECONDARY_KEYS = (
    "distance_to_wall",
    "wall_distance_bin",
    "speed",
    "acceleration",
    "head_direction",
    "movement_state",
)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_json(obj: Any) -> str:
    return _sha_bytes(json.dumps(obj, sort_keys=True, default=str).encode())


def config_fingerprint(
    cfg: dict[str, Any],
    *,
    session: str,
    k: int,
    methods: tuple[str, ...],
    n_units: int,
    unit_ids_hash: str,
) -> str:
    payload = {
        "base_sha": BASE_SHA,
        "target_module_sha": TARGET_SHA,
        "master_seed": MASTER_SEED,
        "session": session,
        "subsample_k": int(k),
        "methods": list(methods),
        "n_units": int(n_units),
        "unit_ids_sha256": unit_ids_hash,
        "config_sha256": cfg.get("config_sha256"),
        "latent_dims": list(cfg["latent_dims"]),
        "nested_fit_d": cfg.get("nested_fit_d"),
        "train_frac": cfg["split"]["train_frac"],
        "gap_s": cfg["split"]["gap_s"],
        "window_s": cfg["features"]["window_s"],
        "no_retrim": True,
        "secondary_keys": list(SECONDARY_KEYS),
    }
    return _sha_json(payload)


def unit_ids_hash(ids: list[int]) -> str:
    return _sha_bytes((",".join(str(i) for i in ids) + "\n").encode())


def square_polygon(arena_cm: float) -> np.ndarray:
    a = float(arena_cm)
    return np.array([[0.0, 0.0], [a, 0.0], [a, a], [0.0, a]], dtype=float)


def _movement_direction_deg(beh: pd.DataFrame) -> np.ndarray:
    """Sim HD column is movement direction — convert rad → deg for §10 table."""
    for col in ("head_direction_rad", "head_direction", "hd_rad"):
        if col in beh.columns:
            vals = np.asarray(beh[col], dtype=float)
            # Aligned frame may already be radians under head_direction.
            if col.endswith("_rad") or np.nanmax(np.abs(vals)) <= 2 * np.pi + 0.1:
                return np.rad2deg(vals)
            return vals
    return np.full(len(beh), np.nan)


def load_subsampled_bundle(
    cfg: dict[str, Any],
    session: str,
    *,
    mec_lab: int,
    sub_lab: int,
    session_index: int,
    k: int,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Load matched sim, subsample units, build features — no 60/10 re-trim."""
    sdir = sim_dir(session)
    regions = list(cfg["unit_inclusion"]["regions"])
    data = load_simulation_data(
        sdir, "sorted", include_regions=regions,
    )
    rng = child_rng(session_index, k)
    chosen, sub_meta = subsample_unit_ids(
        data["units_df"], mec_lab=mec_lab, sub_lab=sub_lab, rng=rng,
    )
    units_df = data["units_df"][data["units_df"]["unit_id"].isin(chosen)].copy()
    spikes_df = data["spikes_df"][data["spikes_df"]["unit_id"].isin(chosen)].copy()

    lc = latent_cache()
    capped, nested_fit_d = lc.cap_latent_dims(cfg["latent_dims"], len(chosen))
    cfg = dict(cfg)
    cfg["latent_dims"] = capped
    cfg["nested_fit_d"] = nested_fit_d

    W = float(cfg["features"]["window_s"])
    update_dt = float(cfg["features"]["update_dt"])
    behavior_times = extract_behavior_times(data["behavior_df"])
    decode_times = make_decode_times(
        data["session_duration"], W, update_dt, behavior_times=behavior_times,
    )
    X_counts = build_causal_spike_matrix(spikes_df, chosen, decode_times, W)
    beh = align_behavior_to_decoder_times(data["behavior_df"], decode_times)
    y = _position(beh)
    summary = json.loads((sdir / "summary.json").read_text())
    arena = float(summary.get("arena_size_cm") or cfg["session"]["arena_size_cm"])
    bundle = prepared_source_bundle(
        X_counts=X_counts,
        y=y,
        decode_times=decode_times,
        unit_ids=chosen,
        units_df=units_df,
        arena_cm=arena,
        segment_t0=float(decode_times[0]),
        segment_t1=float(decode_times[-1]) + update_dt,
        apply_segment_trims=False,
        y_is_room_local=True,
        meta={
            "session": session,
            "subsample_k": int(k),
            "subsample": sub_meta,
            "child_seed": child_seed(session_index, k),
        },
    )
    beh_aligned = beh.copy()
    beh_aligned["movement_direction_deg"] = _movement_direction_deg(beh)
    return bundle, cfg, beh_aligned


def unit_out_dir(session: str, k: int) -> Path:
    return OUT_ROOT / session / f"subsample_{k:02d}"


def unit_done(out_dir: Path, cfg_hash: str) -> bool:
    marker = out_dir / "unit_complete.json"
    if not marker.is_file():
        return False
    try:
        meta = json.loads(marker.read_text())
    except json.JSONDecodeError:
        return False
    return meta.get("config_sha256") == cfg_hash and meta.get("status") == "ok"


def run_unit(
    session: str,
    session_index: int,
    k: int,
    *,
    mec_lab: int,
    sub_lab: int,
    methods: tuple[str, ...],
    run_secondaries: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    base_cfg = load_quadrant_n5_yaml()
    bundle, cfg, beh = load_subsampled_bundle(
        base_cfg, session,
        mec_lab=mec_lab, sub_lab=sub_lab,
        session_index=session_index, k=k,
    )
    unit_ids = list(bundle["unit_ids"])
    uhash = unit_ids_hash(unit_ids)
    cfg_hash = config_fingerprint(
        cfg, session=session, k=k, methods=methods,
        n_units=len(unit_ids), unit_ids_hash=uhash,
    )
    out_dir = unit_out_dir(session, k)
    out_dir.mkdir(parents=True, exist_ok=True)

    if unit_done(out_dir, cfg_hash):
        return {
            "session": session, "k": k, "status": "skip",
            "config_sha256": cfg_hash, "elapsed_s": 0.0,
        }

    # Persist subsample manifest
    (out_dir / "subsample_manifest.json").write_text(
        json.dumps(
            {
                "session": session,
                "subsample_k": int(k),
                "master_seed": MASTER_SEED,
                "child_seed": child_seed(session_index, k),
                "unit_ids": unit_ids,
                "unit_ids_sha256": uhash,
                "n_units": len(unit_ids),
                "mec_lab": mec_lab,
                "sub_lab": sub_lab,
                "latent_dims": list(cfg["latent_dims"]),
                "nested_fit_d": cfg["nested_fit_d"],
                "config_sha256": cfg_hash,
                "base_sha": BASE_SHA,
                "target_module_sha": TARGET_SHA,
            },
            indent=2,
        )
        + "\n"
    )

    analyze_source = ro_analyze_source()
    streams = derive_seed_streams(
        MASTER_SEED, max(N_SUBSAMPLES, int(k) + 1), int(k),
        ["trajectory", "neural", "recording_noise", "sorting_errors", "methods"],
    )
    # Cap BLAS threads inside worker
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

    # Stamp unit fingerprint into cfg so analyze_source resume cannot reuse
    # smoke / N=5 JSONs that share the yaml config_sha256.
    cfg = dict(cfg)
    cfg["config_sha256"] = cfg_hash

    t_fit = time.perf_counter()
    analyze_source(
        cfg,
        None,
        "sorted",
        streams,
        seed_index=int(k),
        bundle=bundle,
        output_dir=out_dir,
        method_keys=list(methods),
        save_figure_contract=False,
        save_latent_cache=True,
    )
    fit_s = time.perf_counter() - t_fit

    a13_status = {}
    for m in methods:
        mpath = out_dir / f"{m}.json"
        if mpath.is_file():
            mj = json.loads(mpath.read_text())
            a13_status[m] = (mj.get("a13") or {}).get("status")

    secondary_summary: dict[str, Any] = {"ran": False}
    if run_secondaries:
        t_sec = time.perf_counter()
        secondary_summary = _run_secondaries(
            out_dir, bundle, beh, cfg, methods,
        )
        secondary_summary["elapsed_s"] = time.perf_counter() - t_sec
        secondary_summary["ran"] = True

    result = {
        "session": session,
        "k": int(k),
        "status": "ok",
        "config_sha256": cfg_hash,
        "unit_ids_sha256": uhash,
        "n_units": len(unit_ids),
        "methods": list(methods),
        "a13": a13_status,
        "fit_elapsed_s": fit_s,
        "secondary": secondary_summary,
        "elapsed_s": time.perf_counter() - t0,
        "base_sha": BASE_SHA,
        "target_module_sha": TARGET_SHA,
        "git_sha": BASE_SHA,
    }
    (out_dir / "unit_complete.json").write_text(
        json.dumps(result, indent=2, default=str) + "\n"
    )
    return result


def _run_secondaries(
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

    target_specs: list[tuple[str, Any, str]] = [
        ("distance_to_wall", table["distance_to_wall"], "continuous"),
        ("wall_distance_bin", table["wall_distance_bin"], "categorical"),
        ("speed", table["speed"], "continuous"),
        ("acceleration", table["acceleration"], "continuous"),
        ("head_direction", table["head_direction_sincos"], "circular"),
        ("movement_state", table["movement_state"], "categorical"),
    ]
    out: dict[str, Any] = {"targets": {}, "hd_label": "movement_direction"}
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
                )
                out["targets"][method][tname] = {
                    "status": "ok",
                    "hparams": {
                        k: hparams.get(k)
                        for k in ("primary_d", "ridge_alpha", "knn_k")
                    },
                    "ridge": dec.get("ridge"),
                    "knn": dec.get("knn"),
                }
            except Exception as exc:  # noqa: BLE001 — record per-target failure
                out["targets"][method][tname] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
    (out_dir / "secondary_summary.json").write_text(
        json.dumps(out, indent=2, default=str) + "\n"
    )
    return out


def _append_progress(row: dict[str, Any]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_ROOT / "cohort_progress.jsonl"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _worker(args: tuple) -> dict[str, Any]:
    (session, session_index, k, mec_lab, sub_lab, methods, run_secondaries) = args
    return run_unit(
        session, session_index, k,
        mec_lab=mec_lab, sub_lab=sub_lab,
        methods=tuple(methods),
        run_secondaries=run_secondaries,
    )


def run_cohort(
    *,
    n_subsamples: int = N_SUBSAMPLES,
    max_workers: int = 1,
    methods: tuple[str, ...] = FULL_METHODS,
    sessions: list[str] | None = None,
    run_secondaries: bool = True,
) -> list[dict[str, Any]]:
    cohort = parse_cohort_local()
    sessions = sessions or list(cohort["v2_sessions"])
    by_sess = {r["session"]: r for r in cohort["rows"]}
    results: list[dict[str, Any]] = []
    # Subsample-major
    for k in range(int(n_subsamples)):
        jobs = []
        for i, sid in enumerate(sessions):
            row = by_sess[sid]
            jobs.append(
                (
                    sid, i, k,
                    int(row["mec_lab"]), int(row["sub_lab"]),
                    list(methods), run_secondaries,
                )
            )
        if max_workers <= 1:
            for job in jobs:
                r = _worker(job)
                _append_progress(r)
                results.append(r)
                print(
                    f"[k={k}] {r['session']} status={r['status']} "
                    f"elapsed={r.get('elapsed_s', 0):.1f}s a13={r.get('a13')}",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(_worker, job): job for job in jobs}
                for fut in as_completed(futs):
                    r = fut.result()
                    _append_progress(r)
                    results.append(r)
                    print(
                        f"[k={k}] {r['session']} status={r['status']} "
                        f"elapsed={r.get('elapsed_s', 0):.1f}s a13={r.get('a13')}",
                        flush=True,
                    )
    return results


def run_smoke() -> dict[str, Any]:
    """1 session × 1 subsample × raw+pca, d∈{2,5}, then A13."""
    cohort = parse_cohort_local()
    session = cohort["v2_sessions"][0]
    row = next(r for r in cohort["rows"] if r["session"] == session)
    cfg = load_quadrant_n5_yaml()
    # Force smoke d grid before load (load_subsampled also caps)
    print(f"SMOKE session_index=0 k=0 methods={SMOKE_METHODS} d_grid→cap", flush=True)
    # Patch yaml dims for smoke via env of cfg in run_unit: temporarily write overlay
    # Easiest: monkeypatch load_quadrant_n5_yaml locally
    import realtime.quadrant_n5 as qn5

    orig = qn5.load_quadrant_n5_yaml

    def _smoke_cfg():
        c = dict(orig())
        c["latent_dims"] = [2, 5]
        c["nested_fit_d"] = 5
        c["phase3"] = dict(c.get("phase3") or {}, learning_curve_source="__skip__")
        # Smaller decoder grids for speed
        c["decoders"] = dict(c["decoders"])
        c["decoders"]["ridge_alpha_n"] = 5
        c["decoders"]["knn_k"] = [5, 10]
        return c

    qn5.load_quadrant_n5_yaml = _smoke_cfg  # type: ignore[assignment]
    try:
        t0 = time.perf_counter()
        result = run_unit(
            session, 0, 0,
            mec_lab=int(row["mec_lab"]),
            sub_lab=int(row["sub_lab"]),
            methods=SMOKE_METHODS,
            run_secondaries=True,
        )
        result["smoke_wall_s"] = time.perf_counter() - t0
    finally:
        qn5.load_quadrant_n5_yaml = orig  # type: ignore[assignment]
    safe = {
        k: result[k]
        for k in (
            "k", "status", "config_sha256", "unit_ids_sha256", "n_units",
            "methods", "a13", "fit_elapsed_s", "elapsed_s", "smoke_wall_s",
            "base_sha", "target_module_sha",
        )
        if k in result
    }
    print(json.dumps(safe, indent=2))
    print("secondary_status:", {
        m: {
            t: v.get("status")
            for t, v in (result.get("secondary") or {}).get("targets", {}).get(m, {}).items()
        }
        for m in SMOKE_METHODS
    })
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n-subsamples", type=int, default=N_SUBSAMPLES)
    p.add_argument("--max-workers", type=int, default=1)
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--no-secondaries", action="store_true")
    args = p.parse_args(argv)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        run_smoke()
        return
    methods = tuple(args.methods) if args.methods else FULL_METHODS
    run_cohort(
        n_subsamples=args.n_subsamples,
        max_workers=args.max_workers,
        methods=methods,
        run_secondaries=not args.no_secondaries,
    )


if __name__ == "__main__":
    main()
