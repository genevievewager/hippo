"""Aggregate matched-sim cohort into Report-1-schema tidy tables.

Pre-registered (commit this file before first run):
  1. Per session: median over subsample k of each metric.
  2. Sign counts over the 10 sessions AND over the 6 animals (animal =
     mean of its session medians).
  3. Normalized error = median_error / train-mean-floor median.
  4. Per-target §10 metrics from ``secondary_summary.json``.
  5. Same five position contrasts as Report 1 N=5:
     dm−pca, lds−pca, raw_lag−raw, lds−raw_lag, pca−raw
     (Ridge and kNN).
  6. Derived-from-decoded-(x,y) and speed-from-trajectory baselines
     (written after primary tables).

Tidy schema: ``unit`` column = session id (anonymisable); ``animal`` added.
Outputs under ``outputs/report1_revision/aggregates/`` (gitignored).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agents.report1_revision.cohort_io import parse_cohort_local

REPO = Path(__file__).resolve().parents[2]
MATCHED = REPO / "outputs" / "report1_revision" / "matched_sim"
OUT = REPO / "outputs" / "report1_revision" / "aggregates"
METHODS = ("raw", "raw_lag", "pca", "dm", "lds", "gpfa")
CONTRASTS = (
    ("dm", "pca"),
    ("lds", "pca"),
    ("raw_lag", "raw"),
    ("lds", "raw_lag"),
    ("pca", "raw"),
)
SECONDARY_TARGETS = (
    "distance_to_wall",
    "wall_distance_bin",
    "speed",
    "acceleration",
    "head_direction",
    "movement_state",
)


def _animal_map() -> dict[str, str]:
    """session → animal id (prefix before first underscore pair)."""
    # Prefer Phase 0 if present; else parse session prefix.
    phase0 = (
        REPO.parent / "hippo-r2v2" / "outputs" / "real_quadrant" / "phase0"
        / "phase0_result.json"
    )
    out: dict[str, str] = {}
    if phase0.is_file():
        raw = json.loads(phase0.read_text())
        for s in raw["hf_cohort"]["selected_sessions"]:
            out[s["session"]] = str(s["animal"])
    cohort = parse_cohort_local()
    for sess in cohort["v2_sessions"]:
        out.setdefault(sess, sess.split("_")[0])
    return out


def _load_position_rows() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    animals = _animal_map()
    for uc in sorted(MATCHED.glob("*/subsample_*/unit_complete.json")):
        ud = uc.parent
        meta = json.loads(uc.read_text())
        if meta.get("status") != "ok":
            continue
        sess = meta["session"]
        k = int(meta["k"])
        floor = None
        ss_path = ud / "source_summary.json"
        if ss_path.is_file():
            floor = float(json.loads(ss_path.read_text())["floor"]["median"])
        for m in METHODS:
            mp = ud / f"{m}.json"
            if not mp.is_file():
                continue
            mj = json.loads(mp.read_text())
            a13 = mj.get("a13") or {}
            ridge = float(mj["ridge"]["median"])
            knn = float(mj["knn"]["median"])
            rows.append({
                "unit": sess,
                "animal": animals.get(sess, sess.split("_")[0]),
                "k": k,
                "source": "sorted",
                "rep": m,
                "d": mj.get("primary_d"),
                "ridge": ridge,
                "knn": knn,
                "ridge_alpha": mj.get("ridge_alpha"),
                "knn_k": mj.get("knn_k"),
                "a13_ridge": a13.get("ridge_median_minus_floor"),
                "a13_knn": a13.get("knn_median_minus_floor"),
                "a13_ridge_pass": a13.get("ridge_pass"),
                "a13_knn_pass": a13.get("knn_pass"),
                "a13_status": a13.get("status"),
                "n_units": mj.get("n_units") or meta.get("n_units"),
                "n_train": mj.get("n_train"),
                "n_eval": mj.get("n_eval"),
                "floor_median": floor,
                "ridge_norm": (ridge / floor) if floor and floor > 0 else np.nan,
                "knn_norm": (knn / floor) if floor and floor > 0 else np.nan,
                "config_sha256": meta.get("config_sha256"),
            })
    return pd.DataFrame(rows)


def _load_secondary_rows() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    animals = _animal_map()
    for uc in sorted(MATCHED.glob("*/subsample_*/unit_complete.json")):
        ud = uc.parent
        meta = json.loads(uc.read_text())
        sec_path = ud / "secondary_summary.json"
        if not sec_path.is_file():
            continue
        sec = json.loads(sec_path.read_text())
        sess = meta["session"]
        k = int(meta["k"])
        targets = sec.get("targets") or {}
        for m, tmap in targets.items():
            if not isinstance(tmap, dict):
                continue
            for tname, block in tmap.items():
                if not isinstance(block, dict) or block.get("status") != "ok":
                    continue
                hp = block.get("hparams") or {}
                for dec in ("ridge", "knn"):
                    dblock = block.get(dec) or {}
                    rows.append({
                        "unit": sess,
                        "animal": animals.get(sess, sess.split("_")[0]),
                        "k": k,
                        "rep": m,
                        "target": tname,
                        "decoder": dec,
                        "median_error": dblock.get("median_error"),
                        "floor_median_error": dblock.get("floor_median_error"),
                        "normalized_error": dblock.get("normalized_error"),
                        "primary_d": hp.get("primary_d"),
                        "hd_label": sec.get("hd_label"),
                    })
    return pd.DataFrame(rows)


def _median_over_k(df: pd.DataFrame, value_cols: list[str], keys: list[str]) -> pd.DataFrame:
    return (
        df.groupby(keys, as_index=False)[value_cols]
        .median(numeric_only=True)
    )


def _contrasts(session_df: pd.DataFrame) -> pd.DataFrame:
    """session-level medians → paired contrasts; sign counts at end."""
    rows = []
    for dec, col in (("ridge", "ridge"), ("knn", "knn")):
        wide = session_df.pivot(index="unit", columns="rep", values=col)
        animals = session_df.drop_duplicates("unit").set_index("unit")["animal"]
        for a, b in CONTRASTS:
            if a not in wide.columns or b not in wide.columns:
                continue
            delta = wide[a] - wide[b]
            for unit, val in delta.items():
                rows.append({
                    "unit": unit,
                    "animal": animals.loc[unit],
                    "decoder": dec,
                    "contrast": f"{a}_minus_{b}",
                    "delta": float(val),
                    "sign_neg": bool(val < 0),
                })
    return pd.DataFrame(rows)


def _sign_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dec, contrast), g in contrasts.groupby(["decoder", "contrast"]):
        # over sessions
        n_sess = len(g)
        n_neg_sess = int(g["sign_neg"].sum())
        # over animals: mean delta per animal, then sign
        by_an = g.groupby("animal")["delta"].mean()
        n_an = len(by_an)
        n_neg_an = int((by_an < 0).sum())
        rows.append({
            "decoder": dec,
            "contrast": contrast,
            "mean_delta_session": float(g["delta"].mean()),
            "sd_delta_session": float(g["delta"].std(ddof=1)) if n_sess > 1 else 0.0,
            "n_sessions": n_sess,
            "n_neg_sessions": n_neg_sess,
            "mean_delta_animal": float(by_an.mean()),
            "sd_delta_animal": float(by_an.std(ddof=1)) if n_an > 1 else 0.0,
            "n_animals": n_an,
            "n_neg_animals": n_neg_an,
        })
    return pd.DataFrame(rows)


def _derived_baselines() -> pd.DataFrame:
    """Controls: wall/speed from decoded (x,y) / speed-from-trajectory.

    Uses RO ``secondary_targets`` helpers + unit predictions.npz.
    """
    from agents.report1_revision.ro_modules import ensure_ro_modules

    ensure_ro_modules(include_ro_analyze_source=False)
    import sys

    st = sys.modules["analysis.real_quadrant.secondary_targets"]
    rows: list[dict[str, Any]] = []
    animals = _animal_map()
    for uc in sorted(MATCHED.glob("*/subsample_*/unit_complete.json")):
        ud = uc.parent
        meta = json.loads(uc.read_text())
        arr_path = ud / "figure_contract" / "arrays.npz"
        pred_path = ud / "figure_contract" / "predictions.npz"
        if not arr_path.is_file() or not pred_path.is_file():
            continue
        arrays = np.load(arr_path)
        preds = np.load(pred_path)
        eval_mask = np.asarray(arrays["eval_mask"], dtype=bool)
        y = np.asarray(arrays["y"], dtype=float)[eval_mask]
        # true speed if present in behaviour columns — skip if absent
        for m in ("pca", "lds", "raw"):
            key = f"pred_{m}_ridge"
            if key not in preds.files:
                continue
            yhat = np.asarray(preds[key], dtype=float)
            if yhat.shape[0] != y.shape[0]:
                # predictions may be full-length
                if yhat.shape[0] == len(eval_mask):
                    yhat = yhat[eval_mask]
                else:
                    continue
            try:
                dist, wbin = st.derived_wall_from_xy(yhat[:, 0], yhat[:, 1])
            except Exception:
                continue
            # compare to true wall from y if polygon unknown — store stats only
            rows.append({
                "unit": meta["session"],
                "animal": animals.get(meta["session"], meta["session"].split("_")[0]),
                "k": int(meta["k"]),
                "rep": m,
                "control": "wall_from_decoded_xy",
                "n_eval": int(np.isfinite(dist).sum()),
                "wall_dist_median": float(np.nanmedian(dist)),
            })
            # speed from decoded trajectory
            if hasattr(st, "speed_from_xy") or hasattr(st, "derived_speed_from_xy"):
                fn = getattr(st, "derived_speed_from_xy", None) or getattr(
                    st, "speed_from_xy", None
                )
            else:
                fn = None
            if fn is not None:
                try:
                    times = np.asarray(arrays["decode_times"], dtype=float)[eval_mask]
                    sp = fn(yhat[:, 0], yhat[:, 1], times)
                    rows.append({
                        "unit": meta["session"],
                        "animal": animals.get(meta["session"], meta["session"].split("_")[0]),
                        "k": int(meta["k"]),
                        "rep": m,
                        "control": "speed_from_decoded_trajectory",
                        "n_eval": int(np.isfinite(sp).sum()),
                        "speed_median": float(np.nanmedian(sp)),
                    })
                except Exception:
                    pass
    return pd.DataFrame(rows)


def run_aggregate(*, out: Path | None = None) -> dict[str, Path]:
    out = out or OUT
    out.mkdir(parents=True, exist_ok=True)
    pos = _load_position_rows()
    if pos.empty:
        raise RuntimeError("no position rows")
    pos.to_csv(out / "data_errors_per_k.csv", index=False)

    value_cols = [
        "ridge", "knn", "ridge_norm", "knn_norm", "d",
        "a13_ridge", "a13_knn", "floor_median", "n_units",
    ]
    keys = ["unit", "animal", "source", "rep"]
    sess = _median_over_k(pos, value_cols, keys)
    sess.to_csv(out / "data_errors.csv", index=False)

    # animal-level (mean of session medians)
    animal = (
        sess.groupby(["animal", "source", "rep"], as_index=False)[
            ["ridge", "knn", "ridge_norm", "knn_norm"]
        ].mean()
    )
    animal.to_csv(out / "data_errors_animal.csv", index=False)

    contrasts = _contrasts(sess)
    contrasts.to_csv(out / "data_contrasts_session.csv", index=False)
    signs = _sign_summary(contrasts)
    signs.to_csv(out / "data_contrast_signs.csv", index=False)

    sec = _load_secondary_rows()
    if not sec.empty:
        sec.to_csv(out / "data_secondary_per_k.csv", index=False)
        sec_sess = _median_over_k(
            sec,
            ["median_error", "floor_median_error", "normalized_error", "primary_d"],
            ["unit", "animal", "rep", "target", "decoder"],
        )
        sec_sess.to_csv(out / "data_secondary.csv", index=False)

    derived = _derived_baselines()
    if not derived.empty:
        derived.to_csv(out / "data_derived_controls_per_k.csv", index=False)
        dkeys = [c for c in ("unit", "animal", "rep", "control") if c in derived.columns]
        num = [c for c in derived.columns if c not in dkeys + ["k"]]
        der_sess = _median_over_k(derived, num, dkeys)
        der_sess.to_csv(out / "data_derived_controls.csv", index=False)

    meta = {
        "n_position_rows": int(len(pos)),
        "n_sessions": int(pos["unit"].nunique()),
        "n_animals": int(pos["animal"].nunique()),
        "n_k": int(pos["k"].nunique()),
        "contrasts": [f"{a}_minus_{b}" for a, b in CONTRASTS],
        "secondary_targets": list(SECONDARY_TARGETS),
        "pre_registration": (
            "median over k per session; sign counts over sessions and "
            "over animals (animal = mean of session medians); "
            "normalized_error vs train-mean floor"
        ),
    }
    (out / "aggregate_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {p.name: p for p in out.glob("*")}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    paths = run_aggregate(out=args.out)
    for name in sorted(paths):
        print(paths[name])


if __name__ == "__main__":
    main()
