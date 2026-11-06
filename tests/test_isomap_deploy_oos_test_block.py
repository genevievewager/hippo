"""Per-session test-block: deployed Isomap OOS == sklearn (float tolerance).

Requires HIPPO_DATA_ROOT and m3_v2 cohort artifacts. Skips cleanly otherwise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
M3 = REPO / "outputs" / "real_quadrant" / "m3_v2"
MODELS = REPO / "outputs" / "quadrant_n5" / "models"
A9_JSON = M3 / "a9_isomap_lds_fullpath.json"

ATOL = 1e-5
RTOL = 1e-5


def _have_data() -> bool:
    root = os.environ.get("HIPPO_DATA_ROOT", "").strip()
    return bool(root) and Path(root).is_dir() and (M3 / "cohort_manifest.json").is_file()


@pytest.mark.skipif(not _have_data(), reason="HIPPO_DATA_ROOT / m3_v2 cohort unavailable")
def test_isomap_deploy_oos_matches_sklearn_per_session_test_block():
    """On each session's eval_mask, max |Z_deploy − Z_sklearn| ≤ float tol."""
    from analysis.real_quadrant.adapter import (
        HF_REGION_ALLOWLIST,
        build_segment_bundle,
    )
    from realtime.manifolds.isomap import IsomapManifoldEncoder
    from realtime.quadrant_n5_run import _sqrt_zscore_train

    cohort = json.loads((M3 / "cohort_manifest.json").read_text())
    codes = {
        s["session"]: f"S{i + 1:02d}"
        for i, s in enumerate(cohort["selected_sessions"])
    }
    rows = []
    for sel in cohort["selected_sessions"]:
        session = sel["session"]
        sid = codes[session]
        out_dir = M3 / "room_A" / session
        arr_p = out_dir / "figure_contract" / "arrays.npz"
        if not arr_p.is_file():
            pytest.skip(f"{sid}: missing figure_contract arrays")
        sr = json.loads((out_dir / "session_report.json").read_text())
        seed_index = int(sr["seed_index"])
        model_dir = MODELS / f"seed_{seed_index}" / "real" / "isomap"
        if not (model_dir / "isomap.joblib").is_file():
            # Bridge / failed-baseline sessions: rely on A9 JSON if present.
            rows.append((sid, None, "no_joblib"))
            continue

        arrays = np.load(arr_p)
        train_ok = np.asarray(arrays["train_ok"], dtype=bool)
        eval_mask = np.asarray(arrays["eval_mask"], dtype=bool)
        bundle = build_segment_bundle(
            session,
            room="A",
            data_root=Path(os.environ["HIPPO_DATA_ROOT"]),
            regions=HF_REGION_ALLOWLIST,
        )
        X, _ = _sqrt_zscore_train(
            np.asarray(bundle["X_counts"], dtype=float), train_ok,
        )
        enc = IsomapManifoldEncoder.load(model_dir)
        te = np.where(eval_mask)[0]
        # Full test block (chunked to limit peak memory on long sessions).
        max_abs = 0.0
        chunk = 256
        for start in range(0, len(te), chunk):
            idx = te[start:start + chunk]
            Xq = X[idx]
            z_dep = enc.transform(Xq)
            z_sk = enc.transform_sklearn(Xq)
            max_abs = max(max_abs, float(np.max(np.abs(z_dep - z_sk))))
        assert max_abs <= ATOL, (
            f"{sid}: max |Z_deploy − Z_sklearn| = {max_abs:.3e} > atol={ATOL}"
        )
        rows.append((sid, max_abs, "ok"))
        print(f"{sid} max_abs={max_abs:.3e}", flush=True)

    checked = [r for r in rows if r[2] == "ok"]
    assert checked, "no sessions with saved Isomap models to check"
    # All checked sessions must be within tol (already asserted); summarize.
    worst = max(checked, key=lambda t: t[1])
    print(
        f"checked={len(checked)} worst={worst[0]} max_abs={worst[1]:.3e}",
        flush=True,
    )


@pytest.mark.skipif(not A9_JSON.is_file(), reason="A9 full-path JSON missing")
def test_a9_fullpath_json_records_oos_match_all_sessions():
    """Cohort A9 profiler recorded per-session OOS float match on test block."""
    payload = json.loads(A9_JSON.read_text())
    rows = payload.get("rows") or []
    assert len(rows) >= 12, f"expected ≥12 sessions, got {len(rows)}"
    fails = []
    for r in rows:
        if r.get("error"):
            fails.append(f"{r.get('sid')}: {r['error']}")
            continue
        if not r.get("oos_match_ok"):
            fails.append(
                f"{r.get('sid')}: oos_match_ok=False "
                f"max_abs={r.get('oos_max_abs_diff')}"
            )
        elif float(r.get("oos_max_abs_diff") or 1.0) > ATOL:
            fails.append(
                f"{r.get('sid')}: max_abs={r['oos_max_abs_diff']:.3e} > {ATOL}"
            )
    assert not fails, "OOS mismatch:\n" + "\n".join(fails)
