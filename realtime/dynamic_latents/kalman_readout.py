"""Dynamic READOUT: kinematic Kalman filter driven by neural observations.

Pre-registered in ``docs/real_data_quadrant/V2_PLAN.md`` §13 (2026-11-06).

State ``s = [x, y, vx, vy]``. Transition ``A``, ``Q`` from training positions;
observation ``y = C s + r`` (``C``≡H) from training neural features (same
sqrt/z-scored causal counts as every method). Forward filter only; no smoother.
Decoded position = filtered ``[x, y]``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from realtime.dynamic_latents.kalman import (
    _ensure_psd,
    kalman_filter,
    kalman_filter_step,
)


def build_kinematic_state(
    xy: np.ndarray,
    times: np.ndarray,
    *,
    dt_nominal: float = 0.05,
) -> np.ndarray:
    """``s_t = [x, y, vx, vy]`` with finite-difference velocity on the grid."""
    xy = np.asarray(xy, float)
    times = np.asarray(times, float)
    n = len(xy)
    s = np.zeros((n, 4), dtype=float)
    s[:, 0:2] = xy
    if n == 0:
        return s
    s[0, 2:4] = 0.0
    for i in range(1, n):
        dt = float(times[i] - times[i - 1])
        if not np.isfinite(dt) or dt <= 0:
            dt = float(dt_nominal)
        s[i, 2:4] = (xy[i] - xy[i - 1]) / dt
    return s


def _finite_rows(*arrs: np.ndarray) -> np.ndarray:
    ok = np.ones(len(arrs[0]), dtype=bool)
    for a in arrs:
        a = np.asarray(a)
        if a.ndim == 1:
            ok &= np.isfinite(a)
        else:
            ok &= np.isfinite(a).all(axis=1)
    return ok


@dataclass
class KalmanReadoutModel:
    """Fitted kinematic Kalman readout (filter-only)."""

    A: np.ndarray
    C: np.ndarray  # H in the plan
    d: np.ndarray  # zeros (plan has no bias)
    Q: np.ndarray
    R: np.ndarray
    mu0: np.ndarray
    P0: np.ndarray
    dt: float = 0.05
    gap_reset_s: float = 0.5

    def filter_xy(
        self,
        Y: np.ndarray,
        times: np.ndarray,
        *,
        block_reset: np.ndarray | None = None,
    ) -> np.ndarray:
        """Forward filter; reset at large gaps or ``block_reset`` True rows.

        Contiguous blocks are filtered with the vectorised ``kalman_filter``
        (not a Python per-step loop). ``block_reset[t]`` starts a new block.
        """
        Y = np.asarray(Y, float)
        times = np.asarray(times, float)
        n = len(Y)
        if n == 0:
            return np.zeros((0, 2), float)
        starts = np.zeros(n, dtype=bool)
        starts[0] = True
        if block_reset is not None:
            starts |= np.asarray(block_reset, bool)
        for t in range(1, n):
            dt = float(times[t] - times[t - 1])
            if (not np.isfinite(dt)) or dt <= 0 or dt > float(self.gap_reset_s):
                starts[t] = True
        start_idx = np.flatnonzero(starts)
        ends = np.append(start_idx[1:], n)
        out = np.zeros((n, 2), float)
        for a, b in zip(start_idx.tolist(), ends.tolist()):
            if b <= a:
                continue
            out[a:b] = self.filter_batch_xy(Y[a:b])
        return out

    def filter_batch_xy(self, Y: np.ndarray) -> np.ndarray:
        """Batch Kalman filter without gap resets (contiguous block)."""
        filt = kalman_filter(
            Y, self.A, self.C, self.d, self.Q, self.R, self.mu0, self.P0,
            compute_loglik=False, predict_first=False,
        )
        return np.asarray(filt.mu[:, :2], float)

    def measure_step_latency_ms(
        self,
        Y: np.ndarray,
        *,
        n_steps: int = 500,
    ) -> dict[str, Any]:
        """A9: p50 / p99 per-step ms for one filter update."""
        Y = np.asarray(Y, float)
        if len(Y) == 0:
            return {"p50_ms": float("nan"), "p99_ms": float("nan"), "n_steps": 0}
        n_steps = int(min(max(1, n_steps), len(Y)))
        mu = self.mu0.copy()
        P = self.P0.copy()
        times_ms: list[float] = []
        for t in range(n_steps):
            t0 = time.perf_counter()
            mu, P = kalman_filter_step(
                Y[t], mu, P, self.A, self.C, self.d, self.Q, self.R,
                is_first=(t == 0),
            )
            times_ms.append((time.perf_counter() - t0) * 1e3)
        arr = np.asarray(times_ms, float)
        return {
            "p50_ms": float(np.percentile(arr, 50)),
            "p99_ms": float(np.percentile(arr, 99)),
            "mean_ms": float(np.mean(arr)),
            "n_steps": int(n_steps),
            "path": "kalman_readout_step",
        }


def fit_kalman_readout(
    Y: np.ndarray,
    xy: np.ndarray,
    times: np.ndarray,
    train_mask: np.ndarray,
    *,
    dt: float = 0.05,
    gap_reset_s: float = 0.5,
    q_floor: float = 1e-4,
    r_floor: float = 1e-3,
) -> KalmanReadoutModel:
    """Least-squares A,Q on train kinematics; C,R on train (Y, s)."""
    Y = np.asarray(Y, float)
    xy = np.asarray(xy, float)
    times = np.asarray(times, float)
    train_mask = np.asarray(train_mask, bool)
    s = build_kinematic_state(xy, times, dt_nominal=dt)
    ok = train_mask & _finite_rows(Y, s)
    if int(ok.sum()) < 8:
        raise RuntimeError(f"kalman_readout: too few train samples ({ok.sum()})")

    # Transition pairs: consecutive indices both in train, finite dt
    idx = np.where(ok)[0]
    pairs_t: list[int] = []
    pairs_tp: list[int] = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b != a + 1:
            continue
        dti = float(times[b] - times[a])
        if not np.isfinite(dti) or dti <= 0 or dti > gap_reset_s:
            continue
        pairs_t.append(int(a))
        pairs_tp.append(int(b))
    if len(pairs_t) < 4:
        raise RuntimeError("kalman_readout: too few consecutive train pairs")
    S_t = s[pairs_t]
    S_tp = s[pairs_tp]
    # A = argmin ||S_{t+1} - S_t A.T|| → A.T = S_t⁺ S_{t+1}
    At, _, _, _ = np.linalg.lstsq(S_t, S_tp, rcond=None)
    A = At.T
    resid_q = S_tp - S_t @ At
    Q = np.cov(resid_q.T)
    if not np.isfinite(Q).all():
        Q = np.eye(4) * q_floor
    Q = _ensure_psd(Q, eps=q_floor)

    # Observation: Y ≈ C s + d. Fit C on centered data; d absorbs the mean
    # (equivalent to E[r] ≠ 0 in y = H s + r). Z-scored neural features make
    # a zero-bias model ill-conditioned against absolute position.
    S_tr = s[ok]
    Y_tr = Y[ok]
    S_mu = np.mean(S_tr, axis=0)
    Y_mu = np.mean(Y_tr, axis=0)
    B, _, _, _ = np.linalg.lstsq(S_tr - S_mu, Y_tr - Y_mu, rcond=None)
    C = B.T
    d = Y_mu - C @ S_mu
    resid_r = Y_tr - (S_tr @ B + d)
    # Diagonal-dominant R for high-d stability when T < n
    n_obs = Y.shape[1]
    if resid_r.shape[0] > n_obs + 2:
        R = np.cov(resid_r.T)
    else:
        R = np.diag(np.maximum(np.var(resid_r, axis=0), r_floor))
    if R.ndim != 2:
        R = np.atleast_2d(float(R))
    R = _ensure_psd(np.asarray(R, float), eps=r_floor)
    # Ridge the diagonal so Woodbury stays well-conditioned
    R = R + float(r_floor) * np.eye(n_obs)

    mu0 = np.asarray(S_mu, float)
    P0 = _ensure_psd(np.cov(S_tr.T), eps=q_floor)
    return KalmanReadoutModel(
        A=np.asarray(A, float),
        C=np.asarray(C, float),
        d=np.asarray(d, float),
        Q=np.asarray(Q, float),
        R=np.asarray(R, float),
        mu0=mu0,
        P0=np.asarray(P0, float),
        dt=float(dt),
        gap_reset_s=float(gap_reset_s),
    )


def block_reset_mask(
    times: np.ndarray,
    *,
    gap_reset_s: float = 0.5,
    boundary_indices: np.ndarray | None = None,
) -> np.ndarray:
    """True where a new filter block should start."""
    times = np.asarray(times, float)
    n = len(times)
    reset = np.zeros(n, dtype=bool)
    if n:
        reset[0] = True
    for t in range(1, n):
        dt = float(times[t] - times[t - 1])
        if (not np.isfinite(dt)) or dt <= 0 or dt > float(gap_reset_s):
            reset[t] = True
    if boundary_indices is not None:
        for i in np.asarray(boundary_indices, int).ravel():
            if 0 <= i < n:
                reset[i] = True
    return reset
