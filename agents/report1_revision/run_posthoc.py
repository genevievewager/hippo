"""Post-hoc raw_smooth / lds_smooth / gpfa_causal on completed matched-sim units.

Mirrors Report 2 ``_apply_session_posthoc`` at 9730510
(``analysis/real_quadrant/run_m3.py:341``) but reads unit-local artifacts
written by ``run_matched_sim`` (figure_contract + models/gpfa + X_counts).

Usage::

    python -m agents.report1_revision.run_posthoc --unit-dir <path>
    python -m agents.report1_revision.run_posthoc --all-completed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from agents.report1_revision.ro_modules import ensure_ro_modules
from realtime.quadrant_n5 import load_quadrant_n5_yaml
from realtime.quadrant_n5_run import _euclid, _sqrt_zscore_train

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "outputs" / "report1_revision" / "matched_sim"

SMOOTH_BASES = ("raw", "lds")  # Report 1 matched-sim column needs these + gpfa_causal


def _load_posthoc_apis():
    ensure_ro_modules(include_ro_analyze_source=False)
    ps = sys.modules["analysis.real_quadrant.posthoc_smooth"]
    return ps.apply_smoothed_method, ps.EMA_TAUS_S, ps.GPFA_CAUSAL_VERIFIED, ps.effective_lag_s


def _ridge_predict_all(Z, y, fit_mask, alpha):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    Z = np.asarray(Z, dtype=float)
    y = np.asarray(y, dtype=float)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    sc = StandardScaler()
    Ztr = sc.fit_transform(Z[fit_mask])
    model = Ridge(alpha=float(alpha))
    model.fit(Ztr, y[fit_mask])
    return model.predict(sc.transform(Z))


def _score_gpfa_causal_unit(
    out_dir: Path,
    arrays: Any,
    times: np.ndarray,
    y: np.ndarray,
    train_ok: np.ndarray,
    eval_mask: np.ndarray,
    floor_med: float,
) -> dict[str, Any] | None:
    """Unit-local gpfa_causal (sim). Needs models/gpfa + X_counts in arrays."""
    try:
        from realtime.dynamic_latents.gpfa import GPFAModel
    except Exception:
        return None
    gpfa_json = out_dir / "gpfa.json"
    if not gpfa_json.is_file():
        return None
    model_dir = out_dir / "models" / "gpfa"
    if not (model_dir / "gpfa_params.npz").is_file():
        # fall back to redirected seed path recorded in posthoc_inputs.json
        meta_path = out_dir / "posthoc_inputs.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            alt = meta.get("gpfa_model_dir")
            if alt and (Path(alt) / "gpfa_params.npz").is_file():
                model_dir = Path(alt)
    if not (model_dir / "gpfa_params.npz").is_file():
        return None
    try:
        model = GPFAModel.load(model_dir)
    except Exception:
        return None
    if "X_counts" not in getattr(arrays, "files", []):
        return None
    X_counts = np.asarray(arrays["X_counts"], dtype=float)
    summary = json.loads((out_dir / "source_summary.json").read_text())
    n_units = int(summary["n_units"])
    from analysis.real_quadrant.hf_guard import (
        assert_model_obs_eq_n_units,
        assert_n_features_eq_n_units,
    )
    assert_n_features_eq_n_units(X_counts, n_units, context="r1.gpfa_causal.X_counts")
    assert_model_obs_eq_n_units(model, n_units, context="r1.gpfa_causal.model")
    X, _ = _sqrt_zscore_train(X_counts, train_ok)
    Z = model.transform(X, causal=True, reset=True)
    gpfa_rec = json.loads(gpfa_json.read_text())
    primary_d = gpfa_rec.get("primary_d")
    if primary_d is not None and Z.shape[1] > int(primary_d):
        Z = Z[:, : int(primary_d)]
    alpha = float(gpfa_rec["ridge_alpha"])
    pred = _ridge_predict_all(Z, y, train_ok, alpha)
    yte = y[eval_mask]
    pred_te = pred[eval_mask]
    finite = np.isfinite(yte).all(axis=1)
    ridge = _euclid(pred_te[finite], yte[finite])
    ridge_med = float(ridge["median"])
    # Persist Z for secondary decode reuse
    ensure_ro_modules(include_ro_analyze_source=False)
    lc = sys.modules["analysis.real_quadrant.latent_cache"]
    lc.save_final_latent(
        lc.cache_root(out_dir), "gpfa_causal",
        Z=Z, primary_d=primary_d, ridge_alpha=alpha,
        extra={"source": "gpfa_causal_filter"},
    )
    lat_path = out_dir / "figure_contract" / "latents.npz"
    payload = dict(np.load(lat_path)) if lat_path.is_file() else {}
    payload["Z_gpfa_causal"] = np.asarray(Z, dtype=float)
    np.savez_compressed(lat_path, **payload)
    return {
        "row": {
            "method": "gpfa_causal",
            "display_name": "GPFA causal filter",
            "selected_d": primary_d,
            "ridge_median_cm": ridge_med,
            "normalized_error": ridge_med / floor_med if floor_med > 0 else None,
            "knn_median_cm": None,
            "a13_status": None,
            "causal": True,
            "ema_tau_s": None,
        },
        "pred_eval": pred_te,
        "Z": Z,
    }


def run_unit_posthoc(out_dir: Path) -> dict[str, Any]:
    apply_smoothed_method, EMA_TAUS_S, gpfa_ok, effective_lag_s = _load_posthoc_apis()
    out_dir = Path(out_dir)
    summary = json.loads((out_dir / "source_summary.json").read_text())
    floor_med = float(summary["floor"]["median"])
    cfg = load_quadrant_n5_yaml()
    n_blocks = int(cfg["split"]["inner_cv_blocks"])
    gap_s = float(cfg["split"]["gap_s"])

    contract = out_dir / "figure_contract"
    arrays = np.load(contract / "arrays.npz")
    latents_path = contract / "latents.npz"
    if not latents_path.is_file():
        raise FileNotFoundError(f"missing {latents_path}")
    latents = {k: np.load(latents_path)[k] for k in np.load(latents_path).files}
    preds_path = contract / "predictions.npz"
    preds = dict(np.load(preds_path)) if preds_path.is_file() else {}
    times = np.asarray(arrays["decode_times"], dtype=float)
    y = np.asarray(arrays["y"], dtype=float)
    train_ok = np.asarray(arrays["train_ok"], dtype=bool)
    eval_mask = np.asarray(arrays["eval_mask"], dtype=bool)
    y_true = y[eval_mask]

    method_rows: dict[str, dict[str, Any]] = {}
    for m in summary.get("methods", []):
        name = m["method"]
        ridge_med = float(m["ridge"]["median"])
        method_rows[name] = {
            "method": name,
            "status": "ok",
            "selected_d": m.get("primary_d"),
            "ridge_median_cm": ridge_med,
            "normalized_error": ridge_med / floor_med if floor_med > 0 else None,
            "knn_median_cm": float(m["knn"]["median"]),
            "a13_status": (m.get("a13") or {}).get("status"),
            "causal": name != "gpfa",
            "ema_tau_s": None,
        }

    for base in SMOOTH_BASES:
        name = f"{base}_smooth"
        zkey = f"Z_{base}"
        if zkey not in latents or not (out_dir / f"{base}.json").is_file():
            method_rows[name] = {
                "method": name, "status": "skipped",
                "reason": f"missing {zkey} or {base}.json",
            }
            continue
        rec = json.loads((out_dir / f"{base}.json").read_text())
        Z = np.asarray(latents[zkey], dtype=float)
        primary_d = rec.get("primary_d")
        if primary_d is not None and Z.shape[1] > int(primary_d):
            Z = Z[:, : int(primary_d)]
        out = apply_smoothed_method(
            Z, y, times, train_ok, eval_mask, float(rec["ridge_alpha"]),
            n_blocks=n_blocks, gap_s=gap_s,
        )
        ridge_med = float(out["ridge"]["median"])
        row = {
            "method": name,
            "base_method": base,
            "status": "ok",
            "selected_d": primary_d,
            "ridge_median_cm": ridge_med,
            "normalized_error": ridge_med / floor_med if floor_med > 0 else None,
            "knn_median_cm": None,
            "a13_status": None,
            "causal": True,
            "ema_tau_s": out["tau_s"],
            "inner_cv_median_cm": out["inner_cv_median_cm"],
        }
        method_rows[name] = row
        preds[f"pred_{name}_ridge"] = np.asarray(out["pred_eval"], dtype=float)
        (out_dir / f"{name}_posthoc.json").write_text(
            json.dumps({**row, "taus_s": list(EMA_TAUS_S)}, indent=2) + "\n"
        )

    if gpfa_ok and (out_dir / "gpfa.json").is_file():
        scored = _score_gpfa_causal_unit(
            out_dir, arrays, times, y, train_ok, eval_mask, floor_med,
        )
        if scored is not None:
            method_rows["gpfa_causal"] = {**scored["row"], "status": "ok"}
            preds["pred_gpfa_causal_ridge"] = scored["pred_eval"]
            (out_dir / "gpfa_causal_posthoc.json").write_text(
                json.dumps(scored["row"], indent=2, default=str) + "\n"
            )
        else:
            method_rows["gpfa_causal"] = {
                "method": "gpfa_causal", "status": "skipped",
                "reason": "missing models/gpfa or X_counts",
            }

    for name, row in list(method_rows.items()):
        if row.get("status") != "ok":
            continue
        key = f"pred_{name}_ridge"
        if key not in preds:
            continue
        lag = effective_lag_s(np.asarray(preds[key]), y_true)
        # Report 2 lag_behind uses opposite sign convention in run_m3; store both.
        row["effective_lag_s"] = lag["lag_s"]
        row["effective_lag_corr"] = lag["corr"]

    if preds:
        np.savez_compressed(
            contract / "predictions.npz",
            **{k: np.asarray(v) for k, v in preds.items()},
        )

    report = {
        "n_units": int(summary["n_units"]),
        "n_train": int(summary["n_train"]),
        "n_eval": int(summary["n_eval"]),
        "floor_median_cm": floor_med,
        "methods": list(method_rows.values()),
        "posthoc_smooth_taus_s": list(EMA_TAUS_S),
        "gpfa_causal_verified": bool(gpfa_ok),
        "config_sha256": summary.get("config_sha256"),
        "figure_contract_dir": str(contract),
        "source": "agents.report1_revision.run_posthoc",
        "report2_ref": "analysis/real_quadrant/run_m3.py:_apply_session_posthoc@9730510",
    }
    (out_dir / "session_report_posthoc.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )
    return report


def _unit_posthoc_done(ud: Path) -> bool:
    rep = ud / "session_report_posthoc.json"
    if not rep.is_file():
        return False
    try:
        d = json.loads(rep.read_text())
    except Exception:
        return False
    names = {
        m.get("method")
        for m in d.get("methods") or []
        if m.get("status") == "ok"
    }
    return {"raw_smooth", "lds_smooth", "gpfa_causal"} <= names


def _worker(ud: str) -> dict[str, Any]:
    path = Path(ud)
    try:
        report = run_unit_posthoc(path)
        names = [
            m["method"] for m in report["methods"]
            if m.get("status") == "ok"
            and (
                m["method"].endswith("_smooth")
                or m["method"] == "gpfa_causal"
            )
        ]
        return {
            "session": path.parent.name,
            "unit": path.name,
            "ok": names,
            "status": "ok",
        }
    except Exception as e:
        return {
            "session": path.parent.name,
            "unit": path.name,
            "ok": [],
            "status": "fail",
            "error": f"{type(e).__name__}: {e}",
        }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--unit-dir", type=Path, default=None)
    p.add_argument("--all-completed", action="store_true")
    p.add_argument("--max-workers", type=int, default=6)
    args = p.parse_args(argv)
    if args.unit_dir:
        report = run_unit_posthoc(args.unit_dir)
        ok = [m["method"] for m in report["methods"] if m.get("status") == "ok"
              and m["method"] in ("raw_smooth", "lds_smooth", "gpfa_causal")]
        print(json.dumps({"unit": str(args.unit_dir), "posthoc_ok": ok,
                          "floor": report["floor_median_cm"]}, indent=2))
        return
    if args.all_completed:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        units = sorted(OUT_ROOT.glob("*/subsample_*/unit_complete.json"))
        todo: list[Path] = []
        n_skip = 0
        for marker in units:
            ud = marker.parent
            if _unit_posthoc_done(ud):
                n_skip += 1
                print(f"skip {ud.parent.name}/{ud.name} (done)", flush=True)
                continue
            if not (ud / "source_summary.json").is_file():
                continue
            todo.append(ud)
        print(
            f"POSTHOC_START n_todo={len(todo)} n_skip={n_skip} "
            f"workers={args.max_workers}",
            flush=True,
        )
        n_ok = n_fail = 0
        with ProcessPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
            futs = {ex.submit(_worker, str(ud)): ud for ud in todo}
            for fut in as_completed(futs):
                row = fut.result()
                if row["status"] == "ok":
                    n_ok += 1
                else:
                    n_fail += 1
                print(
                    row["session"], row["unit"], row["status"],
                    row.get("ok") or row.get("error"),
                    flush=True,
                )
        print(
            f"POSTHOC_EXIT n_ok={n_ok} n_fail={n_fail} n_skip={n_skip}",
            flush=True,
        )
        return
    p.error("pass --unit-dir or --all-completed")


if __name__ == "__main__":
    main()
