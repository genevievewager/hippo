"""Render Phase B figures (Fig8, FigS5). No new cohort decoding.

Reads frozen tidy tables under reports/report2/phaseB/data and per-session
artifacts under outputs/real_quadrant/m3_v2/phaseB. Primary cohort = form v2
(10 sessions).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.real_quadrant.report.style import (
    COL,
    SHORT,
    W_FULL,
    apply_rc,
    head,
    save_fig,
)

REPO = Path(__file__).resolve().parents[3]
PHASE_B = REPO / "outputs" / "real_quadrant" / "m3_v2" / "phaseB"
PHASE_A = REPO / "outputs" / "real_quadrant" / "m3_v2"
PB_DATA = REPO / "reports" / "report2" / "phaseB" / "data"
KALMAN = REPO / "outputs" / "real_quadrant" / "m3_v2" / "kalman_readout"
EXAMPLE = "1170_05032025_2rooms_s1"

# Behaviour targets for Fig 8 overview (exclude sensitivity-only noise rows
# from the main grid; speed_1s / pc_v still appear in S5).
TARGET_ORDER = [
    "distance_to_wall",
    "speed",
    "acceleration",
    "head_direction",
    "wall_distance_bin",
    "movement_state",
]
TARGET_LABEL = {
    "position": "Position",
    "distance_to_wall": "Wall dist.",
    "speed": "Speed (250 ms)",
    "speed_1s": "Speed (1 s)",
    "acceleration": "Acceleration",
    "head_direction": "Head direction",
    "pc_v": "Tracker V",
    "wall_distance_bin": "Wall bin",
    "movement_state": "Movement state",
}
METHOD_ORDER = [
    "raw", "raw_lag", "pca", "dm", "lds", "isomap", "isomap_lds",
    "gpfa", "kalman_raw", "kalman_pca",
]
COL_EXTRA = {
    "kalman_raw": "#d4a017",
    "kalman_pca": "#a66d00",
    "isomap_lds": "#7a3f9a",
    "gpfa_causal": "#0e7a54",
}


def _col(rep: str) -> str:
    return COL.get(rep) or COL_EXTRA.get(rep) or "#52514e"


def _short(rep: str) -> str:
    return {
        "raw": "Raw",
        "raw_lag": "+hist",
        "raw_smooth": "+EMA",
        "pca": "PCA",
        "dm": "DM",
        "lds": "LDS",
        "isomap": "Iso",
        "isomap_lds": "IsoLDS",
        "gpfa": "GPFA",
        "gpfa_causal": "GPFA-c",
        "kalman_raw": "Kal",
        "kalman_pca": "PKal",
        "kalman_dm": "DMKal",
        "kalman_isomap": "IsoKal",
    }.get(rep, SHORT.get(rep, rep))


def _load_errors() -> pd.DataFrame:
    return pd.read_csv(PB_DATA / "data_errors_session.csv")


def _animal_map(err: pd.DataFrame) -> dict:
    """Map animal id → letter A.. from seed (v2 form)."""
    sub = err[err.form == "v2"][["animal", "seed"]].drop_duplicates()
    letters = "ABCDEFGHIJKLMNOP"
    out = {}
    for _, r in sub.sort_values("seed").iterrows():
        a = r.animal
        if a not in out:
            out[a] = letters[len(out) % len(letters)]
    return out


def _v2_sessions(err: pd.DataFrame) -> list[str]:
    return sorted(err[err.form == "v2"].session.unique())


def _cohort_behaviour_arrays(sessions: list[str]):
    speeds, dists, hd_all = [], [], []
    top = json.loads((PHASE_B / "phaseB_results.json").read_text()) if (
        PHASE_B / "phaseB_results.json"
    ).is_file() else {}
    # Prefer per-session secondary_targets.npz for non-bridge sessions
    for sess in sessions:
        npz = PHASE_B / sess / "secondary_targets.npz"
        if not npz.is_file():
            continue
        z = np.load(npz)
        valid = np.asarray(z["valid"], bool)
        if "speed" in z.files:
            speeds.append(np.asarray(z["speed"], float)[valid])
        if "distance_to_wall" in z.files:
            dists.append(np.asarray(z["distance_to_wall"], float)[valid])
        if "head_direction_sincos" in z.files:
            hd = np.asarray(z["head_direction_sincos"], float)
            ang = np.arctan2(hd[:, 1], hd[:, 0])
            hd_all.append(ang[valid])
    return (
        np.concatenate(speeds) if speeds else np.array([]),
        np.concatenate(dists) if dists else np.array([]),
        np.concatenate(hd_all) if hd_all else np.array([]),
        top,
    )


def _kalman_position_norms(sessions: list[str]) -> pd.DataFrame:
    """Per-session kalman_raw / kalman_pca ridge_norm from kalman_readout."""
    rows = []
    for sess in sessions:
        for method, key in (("kalman_raw", "kalman_raw"), ("kalman_pca", "kalman_pca")):
            p = KALMAN / sess / f"{key}.json"
            if not p.is_file():
                continue
            obj = json.loads(p.read_text())
            ne = (
                obj.get("normalized_error")
                or obj.get("ridge_norm")
                or obj.get("norm")
                or obj.get("median_norm")
            )
            if ne is None:
                continue
            d = obj.get("selected_d") or (obj.get("pca_d") if method == "kalman_pca" else None)
            rows.append({"session": sess, "rep": method, "norm": float(ne), "selected_d": d})
    return pd.DataFrame(rows)


def _animal_mean_norms(err: pd.DataFrame, *, readout: str = "ridge_ema") -> pd.DataFrame:
    v2 = err[(err.form == "v2") & (err.readout == readout)].copy()
    # Prefer continuous/circular norm; categorical uses 1 - BA as chance-scale proxy
    rows = []
    for (sess, animal, target, rep), g in v2.groupby(
        ["session", "animal", "target", "rep"]
    ):
        r = g.iloc[0]
        if pd.notna(r.norm):
            val = float(r.norm)
        elif pd.notna(r.balanced_accuracy):
            n_cls = 3.0
            chance = 1.0 / n_cls
            # map BA to a 1=chance error-like score: chance/BA clipped
            ba = float(r.balanced_accuracy)
            val = chance / max(ba, 1e-6)
        else:
            continue
        rows.append(
            {
                "session": sess,
                "animal": animal,
                "target": target,
                "rep": rep,
                "norm": val,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.groupby(["animal", "target", "rep"], as_index=False)["norm"].mean()


def _parse_confusion(cm) -> np.ndarray | None:
    if cm is None:
        return None
    if isinstance(cm, dict) and "row_normalized" in cm:
        return np.asarray(cm["row_normalized"], float)
    if isinstance(cm, dict) and "counts" in cm:
        mat = np.asarray(cm["counts"], float)
        rs = mat.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        return mat / rs
    if isinstance(cm, dict):
        # {label: {label: count}} — skip meta keys
        labels = sorted(k for k in cm.keys() if k not in {"classes", "counts", "row_normalized"})
        if not labels:
            return None
        mat = np.zeros((len(labels), len(labels)), float)
        for i, a in enumerate(labels):
            row = cm[a]
            if isinstance(row, dict):
                for j, b in enumerate(labels):
                    mat[i, j] = float(row.get(b, 0))
            else:
                arr = np.asarray(row, float)
                mat[i, : min(len(arr), mat.shape[1])] = arr[: mat.shape[1]]
        rs = mat.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        return mat / rs
    if isinstance(cm, list):
        mat = np.asarray(cm, float)
        rs = mat.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        return mat / rs
    return None


def _mean_confusion(sessions: list[str], target: str, method: str = "raw") -> np.ndarray | None:
    mats = []
    for sess in sessions:
        p = PHASE_B / sess / "phaseB_results.json"
        if not p.is_file():
            continue
        obj = json.loads(p.read_text())
        block = ((obj.get("by_method") or {}).get(method) or {}).get(target) or {}
        cm = block.get("ridge_ema", {}).get("confusion") or block.get("confusion_ridge")
        mat = _parse_confusion(cm)
        if mat is None:
            continue
        mats.append(mat)
    if not mats:
        return None
    # Pad to a common square size (merges can drop a class).
    n = max(m.shape[0] for m in mats)
    padded = []
    for m in mats:
        if m.shape[0] == n and m.shape[1] == n:
            padded.append(m)
            continue
        out = np.zeros((n, n), float)
        out[: m.shape[0], : m.shape[1]] = m
        # re-row-normalize non-zero rows
        rs = out.sum(axis=1, keepdims=True)
        nz = rs.ravel() > 0
        out[nz] = out[nz] / rs[nz]
        padded.append(out)
    return np.mean(np.stack(padded, axis=0), axis=0)


def _plot_example_traces_dense(ax_host, panel_nums: dict) -> None:
    """True vs raw vs EMA; one row per continuous behaviour."""
    sess = EXAMPLE
    z = np.load(PHASE_B / sess / "secondary_targets.npz")
    arrays_p = PHASE_A / "room_A" / sess / "figure_contract" / "arrays.npz"
    if not arrays_p.is_file():
        # fallback search
        cand = list((PHASE_A / "room_A").glob(f"**/arrays.npz")) if (PHASE_A / "room_A").is_dir() else []
        arrays_p = cand[0] if cand else None
    valid = np.asarray(z["valid"], bool)
    times = None
    if arrays_p and Path(arrays_p).is_file():
        arr = np.load(arrays_p)
        if "decode_times" in arr.files:
            times = np.asarray(arr["decode_times"], float)
    if times is None:
        times = np.arange(valid.sum()) * 0.05
    else:
        times = times[valid] if len(times) == len(valid) else times[: int(valid.sum())]

    # Predictions from phaseB results (raw ridge / ridge_ema) when present
    res = json.loads((PHASE_B / sess / "phaseB_results.json").read_text())
    raw_block = (res.get("by_method") or {}).get("raw") or {}

    series = []
    speed = np.asarray(z["speed"], float)[valid]
    dist = np.asarray(z["distance_to_wall"], float)[valid]
    accel = np.asarray(z["acceleration"], float)[valid]
    hd = np.asarray(z["head_direction_sincos"], float)
    hd_ang = np.arctan2(hd[:, 1], hd[:, 0])[valid]

    def _pred(tgt, key_tau):
        blk = raw_block.get(tgt) or {}
        ema = blk.get("ridge_ema") or {}
        pred = np.asarray(ema.get("y_hat") or blk.get("y_hat_ridge") or [], float)
        sm = np.asarray(ema.get("y_hat_ema") or ema.get("y_hat") or [], float)
        tau = ema.get("tau_s")
        if tau is not None:
            panel_nums[key_tau] = float(tau)
        return pred, sm

    # Keep a short window for readability
    n = min(len(times), len(speed), 800)
    t0 = max(0, (len(times) - n) // 3)
    sl = slice(t0, t0 + n)
    t = times[sl] - times[sl][0]

    rows_data = [
        ("speed", speed[sl], "trace_tau_speed"),
        ("wall", dist[sl], "trace_tau_wall"),
        ("accel", accel[sl], "trace_tau_accel"),
        ("HD", hd_ang[sl], "trace_tau_hd"),
    ]
    bb = ax_host.get_position()
    n_r = len(rows_data)
    for i, (lab, true, tau_key) in enumerate(rows_data):
        a = ax_host.figure.add_axes([
            bb.x0,
            bb.y0 + bb.height * (1 - (i + 1) / n_r),
            bb.width,
            bb.height / n_r * 0.88,
        ])
        a.plot(t, true, color="#0b0b0b", lw=0.7, label="true")
        # Predictions optional — grey if missing
        tgt = {
            "speed": "speed",
            "wall": "distance_to_wall",
            "accel": "acceleration",
            "HD": "head_direction",
        }[lab]
        pred, sm = _pred(tgt, tau_key)
        if len(pred) >= t0 + n:
            a.plot(t, pred[sl], color="#2a78d6", lw=0.6, alpha=0.85, label="raw")
        if len(sm) >= t0 + n:
            a.plot(t, sm[sl], color="#eb6834", lw=0.7, label="EMA")
        a.set_ylabel(lab, fontsize=5.5, labelpad=6)
        a.tick_params(labelsize=5)
        if i == 0:
            # Legend above the host band (figure coords), not over the trace.
            handles, labels = a.get_legend_handles_labels()
            ax_host.figure.legend(
                handles, labels,
                loc="lower right", bbox_to_anchor=(bb.x0 + bb.width, bb.y0 + bb.height + 0.012),
                fontsize=4.6, ncol=3, frameon=False, handlelength=1.2,
                columnspacing=0.8, borderaxespad=0.0,
            )
        if i < n_r - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel("time (s)", fontsize=5.5, labelpad=1)
    ax_host.axis("off")


def _panel_head(fig, x, y, letter: str, title: str) -> None:
    """Figure-level panel letter+title (never inside axes; never clipped)."""
    fig.text(x, y, letter, fontsize=9, fontweight="bold", va="bottom", ha="left")
    fig.text(x + 0.018, y + 0.001, title, fontsize=6.5, fontweight="bold",
             va="bottom", ha="left")


def fig8(out: Path, *, anon: bool = False) -> dict:
    """Dense one-page Fig8 from Phase B tidy (v2 primary cohort).

    Layout rule: panel heads sit in reserved bands above each row; legends
    sit outside axes; vertical gutters keep x-labels from colliding with the
    row below.
    """
    apply_rc()
    err = _load_errors()
    sessions = _v2_sessions(err)
    am = _animal_mean_norms(err)
    nums: dict = {}

    # Taller page + reserved head bands so labels never sit on data.
    fig = plt.figure(figsize=(W_FULL, W_FULL * 1.45))

    # Reserved head / legend bands sit above each row so text never enters axes.
    # Row a: head 0.955; axes 0.84–0.94
    ax_as = fig.add_axes([0.07, 0.84, 0.20, 0.10])
    ax_ah = fig.add_axes([0.32, 0.84, 0.20, 0.10])
    ax_ad = fig.add_axes([0.57, 0.84, 0.20, 0.10])
    # Row b/c: head 0.80; two-row method legend ~0.74–0.785; axes 0.52–0.73
    ax_b = fig.add_axes([0.12, 0.52, 0.46, 0.20])
    ax_c = fig.add_axes([0.70, 0.52, 0.26, 0.20])
    # Row d/e/f: head 0.48; axes 0.30–0.44
    ax_d = fig.add_axes([0.08, 0.30, 0.18, 0.13], projection="polar")
    ax_e1 = fig.add_axes([0.32, 0.31, 0.15, 0.12])
    ax_e2 = fig.add_axes([0.52, 0.31, 0.15, 0.12])
    ax_f = fig.add_axes([0.76, 0.31, 0.20, 0.12])
    # Row g: head 0.25; axes 0.04–0.22
    ax_g = fig.add_axes([0.10, 0.04, 0.86, 0.18])

    _panel_head(fig, 0.02, 0.955, "a", "Behaviour distributions (cohort)")
    _panel_head(fig, 0.02, 0.795, "b", "Every method × target (per-animal · diamond = mean)")
    _panel_head(fig, 0.68, 0.795, "c", "Direct vs learned derived")
    _panel_head(fig, 0.02, 0.475, "d", "HD polar error")
    _panel_head(fig, 0.30, 0.475, "e", "Confusions (row-norm; animal-mean raw+EMA)")
    _panel_head(fig, 0.74, 0.475, "f", "Selected EMA τ")
    _panel_head(fig, 0.02, 0.245, "g", "Example traces (one row / behaviour)")

    # --- a: behaviour distributions ---
    speeds, dists, hd_all, _ = _cohort_behaviour_arrays(sessions)
    if len(speeds):
        ax_as.hist(speeds, bins=40, color="#52514e", density=True)
    ax_as.set_title("Speed", fontsize=6, pad=2)
    ax_as.set_xlabel("cm/s", fontsize=5.5, labelpad=1)
    ax_as.tick_params(labelsize=5)
    if len(hd_all):
        bins = np.linspace(-np.pi, np.pi, 37)
        counts, _ = np.histogram(hd_all, bins=bins)
        centers = 0.5 * (bins[:-1] + bins[1:])
        ax_ah.bar(centers, counts / max(counts.sum(), 1), width=np.diff(bins)[0] * 0.9,
                  color="#2a78d6")
    ax_ah.set_title("HD", fontsize=6, pad=2)
    ax_ah.set_xlabel("rad", fontsize=5.5, labelpad=1)
    ax_ah.tick_params(labelsize=5)
    if len(dists):
        ax_ad.hist(dists, bins=40, color="#1baf7a", density=True)
    ax_ad.set_title("Wall dist.", fontsize=6, pad=2)
    ax_ad.set_xlabel("cm", fontsize=5.5, labelpad=1)
    ax_ad.tick_params(labelsize=5)

    # --- b: every method × every target (1 = chance), + Kalman on position ---
    pos_kal = _kalman_position_norms(sessions)
    sess_ani = (
        err[err.form == "v2"][["session", "animal"]].drop_duplicates().set_index("session")["animal"]
    )
    targets_b = ["position"] + TARGET_ORDER
    methods_b = [m for m in METHOD_ORDER if m in set(am.rep) or m.startswith("kalman")]
    for m in ("kalman_raw", "kalman_pca"):
        if m not in methods_b:
            methods_b.append(m)

    yticks, ylabels = [], []
    for ti, target in enumerate(targets_b):
        y = len(targets_b) - 1 - ti
        yticks.append(y)
        ylabels.append(TARGET_LABEL.get(target, target))
        for method in methods_b:
            xs = []
            if target == "position":
                if method in ("kalman_raw", "kalman_pca") and not pos_kal.empty:
                    sub = pos_kal[pos_kal.rep == method].copy()
                    if sub.empty:
                        continue
                    sub["animal"] = sub.session.map(sess_ani)
                    by = sub.groupby("animal")["norm"].mean()
                else:
                    pos_p = REPO / "reports" / "report2" / "data_named" / "data_errors_session.csv"
                    if not pos_p.is_file():
                        continue
                    pe = pd.read_csv(pos_p)
                    col = "ridge_norm" if "ridge_norm" in pe.columns else "norm"
                    if "decoder" in pe.columns:
                        pe = pe[pe.decoder == "ridge"]
                    pe = pe[pe.session.isin(sessions)]
                    if method not in set(pe.rep):
                        continue
                    sub = pe[pe.rep == method]
                    if "animal" not in sub.columns or col not in sub.columns:
                        continue
                    by = sub.groupby("animal")[col].mean()
            else:
                if method.startswith("kalman"):
                    continue
                sub = am[(am.target == target) & (am.rep == method)]
                if sub.empty:
                    continue
                by = sub.set_index("animal")["norm"]
            for a, v in by.items():
                jitter = (hash(str(a) + method) % 7 - 3) * 0.02
                ax_b.scatter(
                    float(v), y + jitter,
                    s=10, color=_col(method), alpha=0.55, zorder=2, linewidths=0,
                )
                xs.append(float(v))
            if xs:
                ax_b.scatter(
                    float(np.mean(xs)), y,
                    s=28, marker="D", color=_col(method),
                    edgecolor="#0b0b0b", linewidths=0.4, zorder=3,
                    label=_short(method) if ti == 0 else None,
                )
    ax_b.axvline(1.0, color="#c83a39", ls="--", lw=0.7)
    ax_b.set_yticks(yticks)
    ax_b.set_yticklabels(ylabels, fontsize=5.5)
    ax_b.set_xlabel("Normalized error (1 = chance)", fontsize=5.5, labelpad=2)
    ax_b.set_xlim(0, max(2.2, ax_b.get_xlim()[1]))
    ax_b.invert_yaxis()
    ax_b.tick_params(labelsize=5)
    handles, labels = ax_b.get_legend_handles_labels()
    if handles:
        seen, H, L = set(), [], []
        for h, lab in zip(handles, labels):
            if lab in seen:
                continue
            seen.add(lab)
            H.append(h)
            L.append(lab)
        # Single-row legend across the figure width ABOVE panel b (never on data).
        fig.legend(
            H, L, loc="lower left", bbox_to_anchor=(0.10, 0.745),
            fontsize=4.0, ncol=max(len(H), 1), frameon=False, handletextpad=0.2,
            columnspacing=0.95, borderaxespad=0.0, handlelength=0.9, markerscale=0.85,
        )

    # --- c: direct vs learned derived (analytic greyed) ---
    der = pd.read_csv(PB_DATA / "data_derived.csv")
    der_v2 = der[(der.form == "v2") & (der.method == "raw") & (der.readout == "ridge_ema")]
    tgt_style = {
        "distance_to_wall": ("o", "#2a78d6"),
        "wall_distance_bin": ("s", "#1baf7a"),
        "movement_state": ("^", "#eb6834"),
    }
    for kind, alpha in (("analytic", 0.25), ("learned", 0.9)):
        sub = der_v2[der_v2.derived_kind == kind]
        for tgt, (mk, col) in tgt_style.items():
            g = sub[sub.target == tgt]
            if g.empty:
                continue
            by = g.groupby("animal")[["direct_norm", "derived_norm"]].mean()
            for a, r in by.iterrows():
                ax_c.scatter(
                    float(r.direct_norm), float(r.derived_norm),
                    marker=mk, color=col, alpha=alpha, s=22,
                    edgecolor="#c4c2bb" if kind == "analytic" else "#0b0b0b",
                    linewidths=0.4,
                    label=f"{TARGET_LABEL.get(tgt, tgt)}" if kind == "learned" and a == by.index[0] else None,
                )
            if kind == "learned" and len(by):
                delta = float((by.direct_norm - by.derived_norm).mean())
                n_better = int((by.direct_norm < by.derived_norm).sum())
                nums[f"derived_{tgt}_mean_delta"] = delta
                nums[f"derived_{tgt}_n_direct_better"] = n_better
                nums[f"derived_{tgt}_n"] = int(len(by))
    lim = max(ax_c.get_xlim()[1], ax_c.get_ylim()[1], 1.2)
    ax_c.plot([0, lim], [0, lim], color="#c4c2bb", lw=0.6)
    ax_c.set_xlabel("Direct NE", fontsize=5.5, labelpad=2)
    ax_c.set_ylabel("Derived NE", fontsize=5.5, labelpad=3)
    ax_c.set_xlim(0, lim)
    ax_c.set_ylim(0, lim)
    ax_c.tick_params(labelsize=5)
    # Legend in reserved band above panel c (under the panel head).
    handles_c, labels_c = ax_c.get_legend_handles_labels()
    if handles_c:
        seen_c, Hc, Lc = set(), [], []
        for h, lab in zip(handles_c, labels_c):
            if lab in seen_c:
                continue
            seen_c.add(lab)
            Hc.append(h)
            Lc.append(lab)
        fig.legend(
            Hc, Lc, loc="lower left", bbox_to_anchor=(0.70, 0.745),
            fontsize=4.4, ncol=3, frameon=False, handletextpad=0.25,
            columnspacing=0.7, borderaxespad=0.0, handlelength=1.0,
        )
    # Clear any axes-level legend that would sit on data.
    leg = ax_c.get_legend()
    if leg is not None:
        leg.remove()

    # --- d: HD polar error ---
    hd = err[
        (err.form == "v2")
        & (err.target == "head_direction")
        & (err.readout == "ridge_ema")
        & (err.rep == "raw")
    ]
    med = float(hd.groupby("animal").median_error_deg.mean().mean()) if len(hd) else float("nan")
    nums["hd_median_deg"] = med
    ax_d.set_theta_zero_location("N")
    ax_d.set_theta_direction(-1)
    theta = np.deg2rad(med) if np.isfinite(med) else 0.0
    ax_d.plot([0, theta], [0, 1], color="#c83a39", lw=1.4)
    ax_d.set_yticklabels([])
    # Drop the 180° tick so it cannot collide with the median callout.
    ax_d.set_thetagrids([0, 90, 270], ["0°", "90°", "270°"])
    ax_d.tick_params(labelsize=5)
    fig.text(0.17, 0.268, f"median {med:.0f}°", fontsize=5.5, ha="center", va="top", color="#52514e")

    # --- e: confusions ---
    for ax, tgt in ((ax_e1, "wall_distance_bin"), (ax_e2, "movement_state")):
        cm = _mean_confusion(sessions, tgt, method="raw")
        if cm is None:
            ax.axis("off")
            ax.set_title(f"{TARGET_LABEL.get(tgt, tgt)}\n(no confusion)", fontsize=5.5, pad=2)
            continue
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        n = cm.shape[0]
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        labs = ["near", "mid", "ctr"] if tgt == "wall_distance_bin" else ["still", "slow", "fast"]
        if len(labs) == n:
            ax.set_xticklabels(labs, fontsize=5)
            ax.set_yticklabels(labs, fontsize=5)
        else:
            ax.tick_params(labelsize=5)
        ba = float(np.trace(cm) / n)
        chance = 1.0 / n
        nums[f"ba_{tgt}"] = ba
        ax.set_title(
            f"{TARGET_LABEL.get(tgt, tgt)}  BA≈{ba:.2f} (chance {chance:.2f})",
            fontsize=5.2, pad=3,
        )

    # --- f: selected tau per target ---
    tau = pd.read_csv(PB_DATA / "data_tau_median.csv")
    tau_v = tau[(tau.form == "v2") & (tau.readout == "ridge_ema")]
    ys, labs = [], []
    for i, tgt in enumerate(TARGET_ORDER):
        row = tau_v[tau_v.target == tgt]
        if row.empty:
            continue
        val = float(row.tau_s.iloc[0])
        nums[f"tau_{tgt}"] = val
        y = len(TARGET_ORDER) - 1 - i
        ax_f.plot([val], [y], "o", color="#0b0b0b", ms=4)
        ys.append(y)
        labs.append({
            "distance_to_wall": "Wall dist.",
            "speed": "Speed 250",
            "acceleration": "Accel.",
            "head_direction": "HD",
            "wall_distance_bin": "Wall bin",
            "movement_state": "Move",
        }.get(tgt, TARGET_LABEL.get(tgt, tgt)))
    ax_f.set_yticks(ys)
    ax_f.set_yticklabels(labs, fontsize=5)
    ax_f.set_xscale("log")
    ax_f.set_xlabel("EMA τ (s)", fontsize=5.5, labelpad=2)
    ax_f.tick_params(labelsize=5)

    # --- g: example traces ---
    _plot_example_traces_dense(ax_g, nums)

    save_fig(fig, out, "Fig8_behaviours")
    return nums


def fig_s5_behaviours(out: Path, *, anon: bool = False) -> dict:
    """Combine former S6–S9 into one dense FigS5_behaviours page + Kalman rows."""
    apply_rc()
    err = _load_errors()
    sessions = _v2_sessions(err)
    amap = _animal_map(err)
    nums: dict = {}
    integ = json.loads((PB_DATA / "integrity.json").read_text()) if (
        PB_DATA / "integrity.json"
    ).is_file() else {}
    smt = pd.read_csv(PB_DATA / "data_session_method_target.csv")
    merges = pd.read_csv(PB_DATA / "data_merges.csv") if (
        PB_DATA / "data_merges.csv"
    ).is_file() else pd.DataFrame()
    ctr = pd.read_csv(PB_DATA / "data_contrasts.csv")
    ctr_v = ctr[(ctr.form == "v2") & (ctr.readout == "ridge_ema")]

    fig = plt.figure(figsize=(W_FULL, W_FULL * 1.25))
    # a contrasts; b d-sweeps; c nulls; d class balance; e speed; f kalman×latent
    ax_a = fig.add_axes([0.08, 0.72, 0.40, 0.22])
    ax_b = fig.add_axes([0.56, 0.72, 0.40, 0.22])
    ax_c = fig.add_axes([0.08, 0.46, 0.40, 0.20])
    ax_d = fig.add_axes([0.56, 0.46, 0.40, 0.20])
    ax_e = fig.add_axes([0.08, 0.22, 0.40, 0.18])
    ax_f = fig.add_axes([0.56, 0.22, 0.40, 0.18])
    ax_note = fig.add_axes([0.08, 0.04, 0.88, 0.12])
    ax_note.axis("off")

    # --- a: per-target contrasts with sign counts ---
    # Same contrast set as position: rep - raw
    targets = [t for t in TARGET_ORDER if t in set(ctr_v.target)]
    contrasts = ["pca - raw", "dm - raw", "lds - raw", "isomap - raw", "gpfa - raw", "raw_lag - raw"]
    y = 0
    yticks, ylabels = [], []
    for tgt in targets:
        for contrast in contrasts:
            row = ctr_v[(ctr_v.target == tgt) & (ctr_v.contrast == contrast)]
            if row.empty:
                continue
            r = row.iloc[0]
            ax_a.plot([0, float(r.mean_delta)], [y, y], color="#52514e", lw=0.7)
            ax_a.scatter([float(r.mean_delta)], [y], s=12, color="#0b0b0b", zorder=3)
            ax_a.text(
                0.02, y,
                f"{int(r.n_rep_better)}/{int(r.n_animals)}",
                transform=ax_a.get_yaxis_transform(),
                fontsize=4.5, va="center", ha="left", color="#52514e",
            )
            yticks.append(y)
            ylabels.append(f"{TARGET_LABEL.get(tgt, tgt)[:8]} · {contrast.split()[0]}")
            y += 1
    ax_a.axvline(0, color="#c83a39", lw=0.6)
    ax_a.set_yticks(yticks)
    ax_a.set_yticklabels(ylabels, fontsize=4.5)
    ax_a.set_xlabel("mean Δ (rep − raw)")
    head(ax_a, "a", "Per-target contrasts (sign counts)")

    # --- b: per-target selected d ---
    methods = ["pca", "dm", "lds", "isomap", "gpfa"]
    for i, tgt in enumerate(TARGET_ORDER):
        for j, m in enumerate(methods):
            sub = smt[(smt.target == tgt) & (smt.method == m) & (~smt.bridge.astype(bool))]
            if sub.empty:
                continue
            # primary sessions only
            sub = sub[sub.session.isin(sessions)]
            if sub.empty:
                continue
            dmed = float(sub.selected_d.median())
            nums[f"d_{tgt}_{m}"] = dmed
            ax_b.scatter(dmed, i, s=18, color=_col(m), zorder=3)
            if i == 0:
                ax_b.scatter([], [], s=18, color=_col(m), label=_short(m))
    ax_b.set_yticks(range(len(TARGET_ORDER)))
    ax_b.set_yticklabels([TARGET_LABEL.get(t, t) for t in TARGET_ORDER], fontsize=5.5)
    ax_b.set_xscale("log")
    ax_b.set_xlabel("selected d")
    head(ax_b, "b", "Per-target d (session median)")
    ax_b.legend(loc="upper right", fontsize=4.6, frameon=False)

    # --- c: categorical null distributions ---
    null_rows = []
    for sess in sessions:
        p = PHASE_B / sess / "phaseB_results.json"
        if not p.is_file():
            continue
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        for method, mout in (obj.get("by_method") or {}).items():
            if method != "raw":
                continue
            for tgt in ("wall_distance_bin", "movement_state"):
                a13 = (mout.get(tgt) or {}).get("a13") or {}
                # null distribution of ridge_null_norm if present
                null = a13.get("ridge_null_norm") or a13.get("null_norms")
                obs = a13.get("ridge_median_minus_floor")
                if null is None:
                    continue
                vals = list(null) if isinstance(null, (list, tuple)) else [null]
                for v in vals:
                    null_rows.append({"target": tgt, "value": float(v), "obs": obs})
    if null_rows:
        nd = pd.DataFrame(null_rows)
        for tgt, color in (("wall_distance_bin", "#2a78d6"), ("movement_state", "#eb6834")):
            vals = nd[nd.target == tgt].value.to_numpy()
            if len(vals) == 0:
                continue
            ax_c.hist(vals, bins=20, color=color, alpha=0.55, label=TARGET_LABEL.get(tgt, tgt))
            obs = nd[nd.target == tgt].obs.dropna()
            if len(obs):
                ax_c.axvline(float(obs.iloc[0]), color=color, ls="--", lw=0.8)
        ax_c.legend(fontsize=5, frameon=False)
    else:
        ax_c.text(0.5, 0.5, "null distributions unavailable", ha="center", va="center",
                  transform=ax_c.transAxes, fontsize=7)
    ax_c.set_xlabel("null statistic")
    head(ax_c, "c", "Categorical nulls")

    # --- d: class balance / merges ---
    # Mean class fractions from secondary targets
    wall_fracs, move_fracs = [], []
    for sess in sessions:
        npz = PHASE_B / sess / "secondary_targets.npz"
        if not npz.is_file():
            continue
        z = np.load(npz)
        valid = np.asarray(z["valid"], bool)
        if "wall_distance_bin" in z.files or "class" in z.files:
            # try common keys
            for key in ("wall_distance_bin", "wall_bin", "class"):
                if key in z.files and "wall" in key or key == "wall_distance_bin":
                    arr = np.asarray(z[key]).ravel()
                    if len(arr) == len(valid):
                        arr = arr[valid]
                    cnt = Counter(arr.tolist())
                    tot = sum(cnt.values()) or 1
                    wall_fracs.append([cnt.get(k, 0) / tot for k in sorted(cnt)[:3]])
                    break
        # movement from results priors if present
    n_merge = int(len(merges)) if len(merges) else 0
    nums["n_merges"] = n_merge
    if wall_fracs:
        mean = np.mean(np.asarray(wall_fracs, float), axis=0)
        ax_d.bar(np.arange(len(mean)), mean, color="#2a78d6")
        ax_d.set_xticks(np.arange(len(mean)))
        ax_d.set_xticklabels(["near", "mid", "ctr"][: len(mean)], fontsize=5.5)
        ax_d.axhline(1 / max(len(mean), 1), color="#c83a39", ls="--", lw=0.6)
    ax_d.set_ylabel("Fraction")
    head(ax_d, "d", f"Wall-bin balance ({n_merge} merges)")

    # --- e: speed rows 250 ms / 1 s / V ---
    am = _animal_mean_norms(err)
    for tgt, marker, col in (
        ("speed", "o", "#0b0b0b"),
        ("speed_1s", "s", "#2a78d6"),
        ("pc_v", "^", "#1baf7a"),
    ):
        sub = am[(am.target == tgt) & (am.rep == "raw")]
        if sub.empty:
            continue
        vals = sub.norm.to_numpy()
        ax_e.scatter(
            np.full(len(vals), {"speed": 0, "speed_1s": 1, "pc_v": 2}[tgt])
            + (np.random.default_rng(0).normal(0, 0.04, len(vals))),
            vals,
            marker=marker, color=col, s=18, label=TARGET_LABEL.get(tgt, tgt),
        )
        nums[f"s8_{tgt}_med"] = float(np.median(vals))
    ax_e.set_xticks([0, 1, 2])
    ax_e.set_xticklabels(["250 ms", "1 s", "V"], fontsize=6)
    ax_e.axhline(1.0, color="#c83a39", ls="--", lw=0.6)
    ax_e.set_ylabel("NE (raw+EMA)")
    head(ax_e, "e", "Speed rows (250 ms / 1 s / V)")
    ax_e.legend(fontsize=5, frameon=False)

    # --- f: Kalman × latent rows at Kalman inner-CV d ---
    # From kalman_report / per-session selected_d
    kr = json.loads((KALMAN / "kalman_report.json").read_text()) if (
        KALMAN / "kalman_report.json"
    ).is_file() else {}
    sel_list = kr.get("pca_kalman_selected_d") or []
    sel_by_sess = {
        (r.get("session") if isinstance(r, dict) else None): (
            r.get("selected_d") if isinstance(r, dict) else None
        )
        for r in (sel_list if isinstance(sel_list, list) else [])
    }
    sess_ani = (
        err[err.form == "v2"][["session", "animal"]]
        .drop_duplicates()
        .set_index("session")["animal"]
    )
    # plot kalman_raw vs kalman_pca vs kalman_dm vs kalman_isomap animal means
    rows = []
    for sess in sessions:
        for method in ("kalman_raw", "kalman_pca", "kalman_dm", "kalman_isomap"):
            p = KALMAN / sess / f"{method}.json"
            if not p.is_file():
                continue
            obj = json.loads(p.read_text())
            ne = obj.get("normalized_error") or obj.get("ridge_norm") or obj.get("norm")
            if ne is None:
                continue
            d = obj.get("selected_d")
            if method == "kalman_pca" and d is None:
                d = sel_by_sess.get(sess)
            rows.append({
                "session": sess,
                "animal": sess_ani.get(sess),
                "method": method,
                "norm": float(ne),
                "d": d,
            })
    if rows:
        rdf = pd.DataFrame(rows)
        methods_f = ["kalman_raw", "kalman_pca", "kalman_dm", "kalman_isomap"]
        for i, m in enumerate(methods_f):
            sub = rdf[rdf.method == m]
            if sub.empty:
                continue
            by = sub.groupby("animal")["norm"].mean() if "animal" in sub.columns else sub.groupby("session")["norm"].mean()
            ax_f.scatter(
                np.full(len(by), i) + np.linspace(-0.1, 0.1, len(by)),
                by.values,
                s=16, color=_col(m) if m in COL or m in COL_EXTRA else "#52514e",
                label=_short(m),
            )
            # annotate median selected d for pca
            if m == "kalman_pca" and sub["d"].notna().any():
                ax_f.text(i, float(by.mean()) + 0.03, f"d̃={sub['d'].median():.0f}",
                          ha="center", fontsize=5, color="#52514e")
        ax_f.set_xticks(range(len(methods_f)))
        ax_f.set_xticklabels([_short(m) for m in methods_f], fontsize=5.5, rotation=15)
        ax_f.axhline(1.0, color="#c83a39", ls="--", lw=0.6)
        ax_f.legend(fontsize=4.6, frameon=False, loc="upper right")
    head(ax_f, "f", "Kalman × latent (Kalman inner-CV d)")
    ax_f.set_ylabel("Position NE")

    ax_note.text(
        0.0, 0.9,
        "S5 uses the Phase B v2 primary cohort (10 sessions / 6 animals). "
        "Contrasts match the position set (rep − raw) with animal-level sign counts. "
        "Kalman rows are position-only; selected d is the Kalman readout's own inner-CV d.",
        fontsize=6.2, va="top", transform=ax_note.transAxes, color="#52514e",
    )
    save_fig(fig, out, "FigS5_behaviours")
    return nums


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pos-data", type=Path, default=None)
    ap.add_argument("--anon", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    panel = {
        "Fig8": fig8(a.out, anon=a.anon),
        "FigS5": fig_s5_behaviours(a.out, anon=a.anon),
    }
    (a.out / "phaseB_panel_numbers.json").write_text(
        json.dumps(panel, indent=2, default=str) + "\n"
    )
    wrote = sorted(p.name for p in a.out.glob("Fig*"))
    print("wrote", " ".join(wrote))


if __name__ == "__main__":
    main()
