#!/usr/bin/env python3
"""Cohort runner for V2_PLAN §13 kalman_readout (raw + pca rows).

Reads frozen Phase A latent caches; writes method JSONs, patches
session_report methods, aggregates Ridge-normalised contrasts.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from realtime.dynamic_latents.kalman_readout import (
    block_reset_mask,
    fit_kalman_readout,
)
from realtime.quadrant_n5 import load_quadrant_n5_yaml
from realtime.quadrant_n5_run import _euclid, record_a13

REPO = Path(__file__).resolve().parents[2]
M3V2 = REPO / "outputs" / "real_quadrant" / "m3_v2"
ROOM_A = M3V2 / "room_A"
OUT_ROOT = M3V2 / "kalman_readout"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True,
        ).strip()
    except Exception:
        return "unknown"


def _session_animal_map(cohort: dict) -> dict[str, str]:
    return {s["session"]: str(s["animal"]) for s in cohort["selected_sessions"]}


def _s_labels(sessions: list[str]) -> dict[str, str]:
    return {s: f"S{i + 1:02d}" for i, s in enumerate(sorted(sessions))}


def _load_session(session: str) -> dict[str, Any]:
    d = ROOM_A / session
    arr = np.load(d / "figure_contract" / "arrays.npz")
    raw_z = np.load(d / "latent_cache" / "final" / "raw.npz")
    pca_z = np.load(d / "latent_cache" / "final" / "pca.npz")
    pca_json = json.loads((d / "pca.json").read_text())
    report = json.loads((d / "session_report.json").read_text())
    return {
        "dir": d,
        "times": np.asarray(arr["decode_times"], float),
        "xy": np.asarray(arr["y"], float),
        "train_ok": np.asarray(arr["train_ok"], bool),
        "eval_mask": np.asarray(arr["eval_mask"], bool),
        "Z_raw": np.asarray(raw_z["Z"], float),
        "Z_pca": np.asarray(pca_z["Z"], float),
        "pca_d": int(pca_json.get("primary_d") or pca_z["primary_d"]),
        "floor_median_cm": float(report["floor_median_cm"]),
        "report": report,
    }


def _boundary_resets(train_ok: np.ndarray, eval_mask: np.ndarray) -> np.ndarray:
    """Reset at the first eval sample and any train→non-train edges."""
    n = len(train_ok)
    idx = []
    ev = np.where(eval_mask)[0]
    if len(ev):
        idx.append(int(ev[0]))
    for t in range(1, n):
        if train_ok[t] and not train_ok[t - 1]:
            idx.append(t)
        if eval_mask[t] and not eval_mask[t - 1]:
            idx.append(t)
    return np.asarray(sorted(set(idx)), dtype=int)


def _a13_kalman(
    Y: np.ndarray,
    xy: np.ndarray,
    times: np.ndarray,
    train_ok: np.ndarray,
    eval_mask: np.ndarray,
    cfg: dict[str, Any],
    *,
    observed_median: float,
    floor_median: float,
    dt: float = 0.05,
) -> dict[str, Any]:
    a13 = cfg["phase3"]["a13"]
    session_s = float(cfg["session"]["session_s"])
    update_dt = float(cfg["features"]["update_dt"])
    n_shifts = int(a13["n_shifts"])
    lo = float(a13["shift_frac_lo"])
    hi = float(a13["shift_frac_hi"])
    fracs = np.linspace(lo, hi, n_shifts)
    boundaries = _boundary_resets(train_ok, eval_mask)
    rows = []
    for f in fracs:
        k = int(round(f * session_s / update_dt))
        xy_s = np.roll(xy, k, axis=0)
        tr = train_ok & np.isfinite(xy_s).all(axis=1)
        te = eval_mask & np.isfinite(xy_s).all(axis=1)
        if tr.sum() < 8 or te.sum() < 4:
            continue
        try:
            model = fit_kalman_readout(Y, xy_s, times, tr, dt=dt)
        except Exception:
            continue
        reset = block_reset_mask(times, boundary_indices=boundaries)
        pred = model.filter_xy(Y, times, block_reset=reset)
        floor = _euclid(
            np.repeat(np.mean(xy_s[tr], axis=0, keepdims=True), int(te.sum()), axis=0),
            xy_s[te],
        )
        err = _euclid(pred[te], xy_s[te])
        rows.append({
            "frac": float(f),
            "shift_s": float(k * update_dt),
            "floor_median": floor["median"],
            "ridge_median": err["median"],
            "ridge_minus_floor": err["median"] - floor["median"],
        })
    if not rows:
        return record_a13({
            "shifts": [],
            "ridge_median_minus_floor": float("nan"),
            "knn_median_minus_floor": float("nan"),
            "ridge_pass": False,
            "knn_pass": True,
            "pass_min_cm": float(a13["pass_min_cm"]),
            "n_shifts": 0,
            "observed_below_floor_ridge": False,
            "observed_below_floor_knn": True,
            "note": "kalman_readout decoder-only circular-shift null",
        })
    pass_min = float(a13["pass_min_cm"])
    ridge_delta = float(np.median([r["ridge_minus_floor"] for r in rows]))
    ridge_null_ok = ridge_delta >= pass_min
    ridge_obs_ok = float(observed_median) < float(floor_median)
    return record_a13({
        "shifts": rows,
        "ridge_median_minus_floor": ridge_delta,
        "knn_median_minus_floor": float("nan"),
        "ridge_pass": bool(ridge_null_ok and ridge_obs_ok),
        "knn_pass": True,
        "pass_min_cm": pass_min,
        "n_shifts": len(rows),
        "observed_below_floor_ridge": bool(ridge_obs_ok),
        "observed_below_floor_knn": True,
        "note": "kalman_readout decoder-only circular-shift null",
    })


def run_one_arm(
    pack: dict[str, Any],
    *,
    method: str,
    Y: np.ndarray,
    cfg: dict[str, Any],
    dt: float = 0.05,
) -> dict[str, Any]:
    times = pack["times"]
    xy = pack["xy"]
    train_ok = pack["train_ok"]
    eval_mask = pack["eval_mask"]
    floor = float(pack["floor_median_cm"])
    t0 = time.time()
    model = fit_kalman_readout(Y, xy, times, train_ok, dt=dt)
    fit_s = time.time() - t0
    boundaries = _boundary_resets(train_ok, eval_mask)
    reset = block_reset_mask(times, boundary_indices=boundaries)
    t1 = time.time()
    pred = model.filter_xy(Y, times, block_reset=reset)
    transform_s = time.time() - t1
    err = _euclid(pred[eval_mask], xy[eval_mask])
    med = float(err["median"])
    norm = med / floor if floor > 0 else float("nan")
    a13 = _a13_kalman(
        Y, xy, times, train_ok, eval_mask, cfg,
        observed_median=med, floor_median=floor, dt=dt,
    )
    a9 = model.measure_step_latency_ms(Y[eval_mask], n_steps=min(500, int(eval_mask.sum())))
    return {
        "method": method,
        "status": "ok",
        "selected_d": None if method == "kalman_raw" else int(pack["pca_d"]),
        "ridge_median_cm": med,
        "normalized_error": float(norm),
        "knn_median_cm": None,
        "ridge_alpha": None,
        "knn_k": None,
        "a13_status": a13.get("status"),
        "a13": a13,
        "a9_latency": a9,
        "causal": True,
        "ema_tau_s": None,
        "fit_s": float(fit_s),
        "transform_s": float(transform_s),
        "n_train": int(train_ok.sum()),
        "n_eval": int(eval_mask.sum()),
        "readout": "kalman_readout",
        "git_sha": _git_sha(),
        "ridge": {"median": med, "mean": float(err["mean"]), "p90": float(err["p90"])},
    }


def _patch_session_report(session: str, rows: list[dict[str, Any]]) -> None:
    path = ROOM_A / session / "session_report.json"
    report = json.loads(path.read_text())
    methods = list(report.get("methods") or [])
    by = {m["method"]: i for i, m in enumerate(methods)}
    for row in rows:
        slim = {
            "method": row["method"],
            "status": row["status"],
            "selected_d": row.get("selected_d"),
            "ridge_median_cm": row["ridge_median_cm"],
            "normalized_error": row["normalized_error"],
            "knn_median_cm": None,
            "ridge_alpha": None,
            "knn_k": None,
            "a13_status": row.get("a13_status"),
            "causal": True,
            "ema_tau_s": None,
            "a9_latency": row.get("a9_latency"),
            "readout": "kalman_readout",
        }
        if row["method"] in by:
            methods[by[row["method"]]] = slim
        else:
            methods.append(slim)
    report["methods"] = methods
    report["git_sha_kalman_readout"] = _git_sha()
    path.write_text(json.dumps(report, indent=2) + "\n")


def run_session(session: str, cfg: dict[str, Any]) -> dict[str, Any]:
    pack = _load_session(session)
    raw_row = run_one_arm(pack, method="kalman_raw", Y=pack["Z_raw"], cfg=cfg)
    Z_pca = pack["Z_pca"][:, : int(pack["pca_d"])]
    pca_row = run_one_arm(pack, method="kalman_pca", Y=Z_pca, cfg=cfg)
    out_dir = OUT_ROOT / session
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in (raw_row, pca_row):
        (out_dir / f"{row['method']}.json").write_text(json.dumps(row, indent=2) + "\n")
        # also drop beside other method JSONs for tidy extract
        (pack["dir"] / f"{row['method']}.json").write_text(json.dumps(row, indent=2) + "\n")
    _patch_session_report(session, [raw_row, pca_row])
    return {
        "session": session,
        "kalman_raw": raw_row["normalized_error"],
        "kalman_pca": pca_row["normalized_error"],
        "a9_raw": raw_row["a9_latency"],
        "a13_raw": raw_row["a13_status"],
        "a13_pca": pca_row["a13_status"],
    }


def _baseline_norms(session: str) -> dict[str, float]:
    report = json.loads((ROOM_A / session / "session_report.json").read_text())
    out = {}
    for m in report.get("methods") or []:
        name = m.get("method")
        ne = m.get("normalized_error")
        if name and ne is not None and np.isfinite(float(ne)):
            out[str(name)] = float(ne)
    return out


def aggregate(cohort: dict[str, Any]) -> dict[str, Any]:
    animal_of = _session_animal_map(cohort)
    sessions = [s["session"] for s in cohort["selected_sessions"]]
    s_lab = _s_labels(sessions)
    # per-session norms
    sess_rows = []
    for session in sessions:
        norms = _baseline_norms(session)
        sess_rows.append({
            "session": session,
            "S": s_lab[session],
            "animal": animal_of[session],
            **{k: norms.get(k) for k in (
                "kalman_raw", "kalman_pca", "raw_smooth", "raw_lag", "lds", "pca_smooth",
            )},
        })
    # animal means
    animals = sorted(set(animal_of.values()))
    animal_means: dict[str, dict[str, float]] = {a: {} for a in animals}
    for method in ("kalman_raw", "kalman_pca", "raw_smooth", "raw_lag", "lds", "pca_smooth"):
        for a in animals:
            vals = [
                r[method] for r in sess_rows
                if r["animal"] == a and r.get(method) is not None
            ]
            if vals:
                animal_means[a][method] = float(np.mean(vals))

    def contrast(a: str, b: str) -> dict[str, Any]:
        diffs = []
        per = {}
        for animal, means in sorted(animal_means.items()):
            if a not in means or b not in means:
                continue
            d = means[a] - means[b]
            diffs.append(d)
            per[animal] = float(d)
        arr = np.asarray(diffs, float)
        return {
            "contrast": f"{a} - {b}",
            "metric": "normalized_error",
            "n_animals": int(arr.size),
            "mean": float(np.mean(arr)) if arr.size else None,
            "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else None,
            "n_a_better": int(np.sum(arr < 0)),
            "n_b_better": int(np.sum(arr > 0)),
            "n_tie": int(np.sum(arr == 0)),
            "per_animal": per,
        }

    contrasts = [
        contrast("kalman_raw", "raw_smooth"),
        contrast("lds", "kalman_raw"),
        contrast("kalman_raw", "raw_lag"),
    ]
    return {
        "git_sha": _git_sha(),
        "n_sessions": len(sessions),
        "session_codes": s_lab,
        "sessions": [
            {**{k: v for k, v in r.items() if k != "session"}, "session": s_lab[r["session"]]}
            for r in sess_rows
        ],
        "animal_means_normalized_error": {
            a: dict(m) for a, m in animal_means.items()
        },
        "contrasts": contrasts,
        "expectation_note": (
            "LDS wins (lds - kalman_raw < 0) → gain in latent state; "
            "tie (|mean| < 0.01 / mixed signs) → temporal integration."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None, help="Single session id")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    cohort = json.loads((M3V2 / "cohort_manifest.json").read_text())
    cfg = load_quadrant_n5_yaml()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        sessions = (
            [args.session] if args.session
            else [s["session"] for s in cohort["selected_sessions"]]
        )
        results = []
        for sess in sessions:
            print(f"START {sess}", flush=True)
            t0 = time.time()
            try:
                rec = run_session(sess, cfg)
                rec["ok"] = True
                rec["wall_s"] = time.time() - t0
                print(
                    f"OK {sess} kalman_raw={rec['kalman_raw']:.4f} "
                    f"kalman_pca={rec['kalman_pca']:.4f} "
                    f"a13={rec['a13_raw']} wall={rec['wall_s']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                rec = {"session": sess, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                print(f"FAIL {sess}: {rec['error']}", flush=True)
            results.append(rec)
        (OUT_ROOT / "run_results.json").write_text(
            json.dumps({"git_sha": _git_sha(), "results": results}, indent=2) + "\n"
        )
    agg = aggregate(cohort)
    (OUT_ROOT / "contrasts.json").write_text(json.dumps(agg, indent=2) + "\n")
    # Markdown table (S-labels only)
    lines = [
        "# kalman_readout contrasts (V2_PLAN §13)",
        "",
        f"git_sha: `{agg['git_sha']}`",
        "",
        "| Contrast | mean ΔNE | n_a_better/N | n_b_better |",
        "| --- | ---: | ---: | ---: |",
    ]
    for c in agg["contrasts"]:
        lines.append(
            f"| `{c['contrast']}` | "
            f"{c['mean']:+.4f} | "
            f"{c['n_a_better']}/{c['n_animals']} | "
            f"{c['n_b_better']} |"
        )
    lines += ["", "## Per-session NE (S-labels)", "",
              "| S | animal | kalman_raw | raw_smooth | lds | raw_lag |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in agg["sessions"]:
        def fmt(k):
            v = r.get(k)
            return f"{v:.3f}" if v is not None else "—"
        lines.append(
            f"| {r['session']} | {r['animal']} | {fmt('kalman_raw')} | "
            f"{fmt('raw_smooth')} | {fmt('lds')} | {fmt('raw_lag')} |"
        )
    md = "\n".join(lines) + "\n"
    (OUT_ROOT / "contrasts.md").write_text(md)
    print(md, flush=True)


if __name__ == "__main__":
    main()
