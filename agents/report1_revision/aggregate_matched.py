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
                a13 = block.get("a13") or {}
                for dec in ("ridge", "knn"):
                    dblock = block.get(dec) or {}
                    rows.append({
                        "unit": sess,
                        "animal": animals.get(sess, sess.split("_")[0]),
                        "k": k,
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
                        "hd_label": sec.get("hd_label"),
                        "a13_status": a13.get("status"),
                        "a13_ridge_pass": a13.get("ridge_pass"),
                        "a13_knn_pass": a13.get("knn_pass"),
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


def _square_polygon(arena_cm: float = 100.0) -> np.ndarray:
    a = float(arena_cm)
    return np.array([[0.0, 0.0], [a, 0.0], [a, a], [0.0, a]], dtype=float)


def _derived_baselines() -> pd.DataFrame:
    """Direct-vs-derived secondary metrics; ``rep`` = ``{method}_derived``.

    Pre-registered controls: distance_to_wall, wall_distance_bin,
    movement_state from decoded (x,y)/decoded speed; speed from decoded
    trajectory. Same normalized_error / chance metrics as direct decode.
    """
    from agents.report1_revision.ro_modules import ensure_ro_modules
    from agents.report1_revision.run_matched_sim import square_polygon
    from agents.report1_revision.cohort_io import sim_dir

    ensure_ro_modules(include_ro_analyze_source=False)
    import sys

    st = sys.modules["analysis.real_quadrant.secondary_targets"]
    sm = sys.modules["analysis.real_quadrant.secondary_metrics"]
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
        train_ok = np.asarray(arrays["train_ok"], dtype=bool)
        times = np.asarray(arrays["decode_times"], dtype=float)
        y = np.asarray(arrays["y"], dtype=float)
        valid = (
            np.asarray(arrays["valid"], dtype=bool)
            if "valid" in arrays.files
            else np.isfinite(y).all(1)
        )
        sess = meta["session"]
        try:
            arena = float(
                json.loads((sim_dir(sess) / "summary.json").read_text()).get(
                    "arena_size_cm", 100.0,
                )
            )
        except Exception:
            arena = 100.0
        poly = square_polygon(arena)
        table = st.build_secondary_target_table(
            x=y[:, 0], y=y[:, 1], times=times,
            polygon_xy_local=poly, hd_deg=None, tracker_v=None, valid=valid,
        )
        y_wall = np.asarray(table["distance_to_wall"], float)
        y_wbin = np.asarray(table["wall_distance_bin"], float)
        y_speed = np.asarray(table["speed"], float)
        y_move = np.asarray(table["movement_state"], float)
        idx_te = np.where(eval_mask)[0]
        idx_tr = np.where(train_ok)[0]

        for m in METHODS:
            for dec in ("ridge", "knn"):
                key = f"pred_{m}_{dec}"
                if key not in preds.files:
                    continue
                yhat = np.asarray(preds[key], dtype=float)
                if yhat.shape[0] == len(eval_mask):
                    yhat_e = yhat[eval_mask]
                    times_e = times[eval_mask]
                else:
                    yhat_e = yhat
                    times_e = times[idx_te[: len(yhat)]]
                if len(yhat_e) != len(idx_te):
                    continue
                # wall from decoded xy
                d_hat, b_hat = st.derived_wall_from_xy(
                    yhat_e[:, 0], yhat_e[:, 1], poly,
                )
                sc_wall = sm.normalized_continuous_error(
                    d_hat, y_wall[idx_te], y_wall[idx_tr],
                    use_median_floor=True,
                )
                rows.append({
                    "unit": sess,
                    "animal": animals.get(sess, sess.split("_")[0]),
                    "k": int(meta["k"]),
                    "rep": f"{m}_derived",
                    "target": "distance_to_wall",
                    "decoder": dec,
                    "median_error": sc_wall["median_error"],
                    "floor_median_error": sc_wall["floor_median_error"],
                    "normalized_error": sc_wall["normalized_error"],
                    "source": "derived_from_decoded_xy",
                })
                okb = np.isfinite(b_hat) & np.isfinite(y_wbin[idx_te])
                if okb.sum() >= 5:
                    sc_bin = sm.categorical_chance_normalized(
                        b_hat[okb].astype(int), y_wbin[idx_te][okb].astype(int),
                    )
                    rows.append({
                        "unit": sess,
                        "animal": animals.get(sess, sess.split("_")[0]),
                        "k": int(meta["k"]),
                        "rep": f"{m}_derived",
                        "target": "wall_distance_bin",
                        "decoder": dec,
                        "median_error": np.nan,
                        "floor_median_error": np.nan,
                        "normalized_error": sc_bin["normalized_error"],
                        "balanced_accuracy": sc_bin.get("balanced_accuracy"),
                        "source": "derived_from_decoded_xy",
                    })
                # speed from decoded trajectory
                sp_hat = st.position_derived_speed(
                    yhat_e[:, 0], yhat_e[:, 1], times_e,
                )
                sc_sp = sm.normalized_continuous_error(
                    sp_hat, y_speed[idx_te], y_speed[idx_tr],
                    use_median_floor=True,
                )
                rows.append({
                    "unit": sess,
                    "animal": animals.get(sess, sess.split("_")[0]),
                    "k": int(meta["k"]),
                    "rep": f"{m}_derived",
                    "target": "speed",
                    "decoder": dec,
                    "median_error": sc_sp["median_error"],
                    "floor_median_error": sc_sp["floor_median_error"],
                    "normalized_error": sc_sp["normalized_error"],
                    "source": "speed_from_decoded_trajectory",
                })
                # movement_state from decoded speed
                move_hat = st.derived_movement_from_speed(sp_hat)
                okm = np.isfinite(move_hat) & np.isfinite(y_move[idx_te])
                if okm.sum() >= 5:
                    sc_mv = sm.categorical_chance_normalized(
                        move_hat[okm].astype(int),
                        y_move[idx_te][okm].astype(int),
                    )
                    rows.append({
                        "unit": sess,
                        "animal": animals.get(sess, sess.split("_")[0]),
                        "k": int(meta["k"]),
                        "rep": f"{m}_derived",
                        "target": "movement_state",
                        "decoder": dec,
                        "median_error": np.nan,
                        "floor_median_error": np.nan,
                        "normalized_error": sc_mv["normalized_error"],
                        "balanced_accuracy": sc_mv.get("balanced_accuracy"),
                        "source": "derived_from_decoded_speed",
                    })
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
    derived = _derived_baselines()
    if not derived.empty:
        # Keep legacy control table + fold into secondary tidy as ``*_derived``
        derived.to_csv(out / "data_derived_controls_per_k.csv", index=False)
        der_sess = _median_over_k(
            derived,
            [c for c in ("median_error", "floor_median_error", "normalized_error", "balanced_accuracy")
             if c in derived.columns],
            ["unit", "animal", "rep", "target", "decoder"],
        )
        der_sess.to_csv(out / "data_derived_controls.csv", index=False)
        if not sec.empty:
            sec = pd.concat([sec, derived], ignore_index=True, sort=False)
        else:
            sec = derived
    if not sec.empty:
        sec.to_csv(out / "data_secondary_per_k.csv", index=False)
        num_cols = [
            c for c in (
                "median_error", "floor_median_error", "normalized_error",
                "primary_d", "balanced_accuracy",
            ) if c in sec.columns
        ]
        sec_sess = _median_over_k(
            sec, num_cols,
            ["unit", "animal", "rep", "target", "decoder"],
        )
        # a13: majority over k (mode); keep if present
        if "a13_status" in sec.columns:
            a13 = (
                sec.groupby(["unit", "animal", "rep", "target", "decoder"], as_index=False)[
                    "a13_status"
                ].agg(lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else np.nan)
            )
            sec_sess = sec_sess.merge(
                a13, on=["unit", "animal", "rep", "target", "decoder"], how="left",
            )
        sec_sess.to_csv(out / "data_secondary.csv", index=False)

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
