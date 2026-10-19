"""Centre-pull, jump rates, and batch-amortized transform latency from caches.

Writes tidy tables under aggregates/ (gitignored). Latency is
``1000 * transform_s / n_eval`` (mean ms per eval step from offline batch
transform) — causal replay p99 was not stored in matched-sim unit JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents.report1_revision.aggregate_matched import MATCHED, OUT, _animal_map, _median_over_k

METHODS = ("raw", "raw_lag", "pca", "dm", "lds", "gpfa")
DECS = ("ridge", "knn")
JUMP_CM = 20.0


def _arena_center(y: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanmin(y, axis=0), np.nanmax(y, axis=0)
    return float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1]))


def run() -> dict[str, Path]:
    animals = _animal_map()
    pull_rows: list[dict] = []
    jump_rows: list[dict] = []
    lat_rows: list[dict] = []
    OUT.mkdir(parents=True, exist_ok=True)

    for uc in sorted(MATCHED.glob("*/subsample_*/unit_complete.json")):
        meta = json.loads(uc.read_text())
        if meta.get("status") != "ok":
            continue
        sess, k = meta["session"], int(meta["k"])
        animal = animals.get(sess, sess.split("_")[0])
        ud = uc.parent
        pred_path = ud / "figure_contract" / "predictions.npz"
        if not pred_path.is_file():
            continue
        blob = np.load(pred_path)
        y = np.asarray(blob["y_true"], dtype=float)
        cx, cy = _arena_center(y)
        true_step = np.linalg.norm(np.diff(y, axis=0), axis=1)
        true_jump = float((true_step > JUMP_CM).mean()) if len(true_step) else 0.0
        jump_rows.append({
            "unit": sess, "animal": animal, "k": k,
            "rep": "true", "decoder": "true",
            "jump_rate": true_jump, "jump_thresh_cm": JUMP_CM,
        })
        for m in METHODS:
            for dec in DECS:
                key = f"pred_{m}_{dec}"
                if key not in blob.files:
                    continue
                pred = np.asarray(blob[key], dtype=float)
                if pred.shape[0] != y.shape[0]:
                    continue
                d_true = np.linalg.norm(y - np.array([cx, cy]), axis=1)
                d_pred = np.linalg.norm(pred - np.array([cx, cy]), axis=1)
                ok = np.isfinite(d_true) & np.isfinite(d_pred)
                if ok.sum() < 10:
                    continue
                X = np.column_stack([np.ones(ok.sum()), d_true[ok]])
                coef, _, _, _ = np.linalg.lstsq(X, d_pred[ok], rcond=None)
                pull_rows.append({
                    "unit": sess, "animal": animal, "k": k,
                    "rep": m, "decoder": dec,
                    "slope": float(coef[1]), "intercept": float(coef[0]),
                })
                step = np.linalg.norm(np.diff(pred, axis=0), axis=1)
                jump_rows.append({
                    "unit": sess, "animal": animal, "k": k,
                    "rep": m, "decoder": dec,
                    "jump_rate": float((step > JUMP_CM).mean()) if len(step) else 0.0,
                    "jump_thresh_cm": JUMP_CM,
                    "true_jump_rate": true_jump,
                })

        ss = json.loads((ud / "source_summary.json").read_text())
        for mj in ss.get("methods") or []:
            n_eval = int(mj.get("n_eval") or 0)
            ts = mj.get("transform_s")
            if not n_eval or ts is None:
                continue
            lat_rows.append({
                "unit": sess, "animal": animal, "k": k,
                "rep": mj["method"],
                "mean_ms": 1000.0 * float(ts) / float(n_eval),
                "transform_s": float(ts),
                "n_eval": n_eval,
                "note": "batch_amortized_mean_not_replay_p99",
            })

    paths: dict[str, Path] = {}
    if pull_rows:
        pull = pd.DataFrame(pull_rows)
        pull.to_csv(OUT / "data_center_pull_per_k.csv", index=False)
        ps = _median_over_k(pull, ["slope", "intercept"], ["unit", "animal", "rep", "decoder"])
        ps.to_csv(OUT / "data_center_pull.csv", index=False)
        paths["pull"] = OUT / "data_center_pull.csv"
    if jump_rows:
        jump = pd.DataFrame(jump_rows)
        jump.to_csv(OUT / "data_jump_rate_per_k.csv", index=False)
        js = _median_over_k(
            jump, ["jump_rate", "true_jump_rate"],
            ["unit", "animal", "rep", "decoder"],
        )
        js.to_csv(OUT / "data_jump_rate.csv", index=False)
        paths["jump"] = OUT / "data_jump_rate.csv"
    if lat_rows:
        lat = pd.DataFrame(lat_rows)
        lat.to_csv(OUT / "data_latency_per_k.csv", index=False)
        ls = _median_over_k(lat, ["mean_ms", "transform_s", "n_eval"], ["unit", "animal", "rep"])
        ls.to_csv(OUT / "data_latency.csv", index=False)
        paths["latency"] = OUT / "data_latency.csv"
    return paths


if __name__ == "__main__":
    out = run()
    print({k: str(v) for k, v in out.items()})
    # headline
    import pandas as pd
    lat = pd.read_csv(OUT / "data_latency.csv")
    print("latency mean_ms median over sessions:")
    print(lat.groupby("rep")["mean_ms"].median().round(3))
    pull = pd.read_csv(OUT / "data_center_pull.csv")
    print("centre-pull slope (ridge) median:")
    print(pull[pull.decoder == "ridge"].groupby("rep")["slope"].median().round(3))
    jump = pd.read_csv(OUT / "data_jump_rate.csv")
    print("jump rate % (knn) median:")
    print((100 * jump[jump.decoder == "knn"].groupby("rep")["jump_rate"].median()).round(2))
