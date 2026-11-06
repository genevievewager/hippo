"""Synthetic tests for kalman_readout (V2_PLAN §13)."""

from __future__ import annotations

import numpy as np

from realtime.dynamic_latents.kalman_readout import (
    build_kinematic_state,
    fit_kalman_readout,
)


def _sim_kinematic_obs(
    n: int = 600,
    *,
    seed: int = 0,
    n_obs: int = 12,
    noise: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear kinematic state observed through a fixed H plus noise."""
    rng = np.random.default_rng(seed)
    dt = 0.05
    times = np.arange(n) * dt
    # Nearly constant-velocity with mild process noise
    A_true = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], float)
    s = np.zeros((n, 4))
    s[0] = np.array([10.0, 10.0, 2.0, -1.5])
    for t in range(1, n):
        s[t] = A_true @ s[t - 1] + rng.normal(0, [0.02, 0.02, 0.05, 0.05])
    H = rng.normal(size=(n_obs, 4))
    Y = s @ H.T + noise * rng.normal(size=(n, n_obs))
    return Y, s[:, :2], times


def test_build_kinematic_state_velocity():
    times = np.arange(5) * 0.05
    xy = np.column_stack([times * 2.0, np.zeros(5)])
    s = build_kinematic_state(xy, times, dt_nominal=0.05)
    assert s.shape == (5, 4)
    np.testing.assert_allclose(s[1:, 2], 2.0, atol=1e-9)


def test_kalman_readout_recovers_position_better_than_chance():
    Y, xy, times = _sim_kinematic_obs(n=700, seed=3)
    train = np.zeros(len(Y), dtype=bool)
    train[:450] = True
    eval_mask = ~train
    model = fit_kalman_readout(Y, xy, times, train, dt=0.05)
    pred = model.filter_xy(Y, times)
    err = np.median(np.linalg.norm(pred[eval_mask] - xy[eval_mask], axis=1))
    floor = np.median(
        np.linalg.norm(xy[eval_mask] - xy[train].mean(axis=0), axis=1)
    )
    assert err < 0.55 * floor


def test_kalman_readout_future_shift_does_not_help():
    """A5-style: shifting observations forward should not improve eval error."""
    Y, xy, times = _sim_kinematic_obs(n=700, seed=11)
    train = np.zeros(len(Y), dtype=bool)
    train[:450] = True
    eval_mask = ~train
    model = fit_kalman_readout(Y, xy, times, train, dt=0.05)
    pred0 = model.filter_xy(Y, times)
    err0 = np.median(np.linalg.norm(pred0[eval_mask] - xy[eval_mask], axis=1))
    Y_fut = np.roll(Y, -5, axis=0)  # observe the future
    pred_f = model.filter_xy(Y_fut, times)
    err_f = np.median(np.linalg.norm(pred_f[eval_mask] - xy[eval_mask], axis=1))
    # Causal model should not improve when fed future obs (allow tiny noise)
    assert err_f >= err0 * 0.95


def test_a9_latency_measurable():
    Y, xy, times = _sim_kinematic_obs(n=200, seed=1, n_obs=8)
    train = np.ones(len(Y), dtype=bool)
    train[-40:] = False
    model = fit_kalman_readout(Y, xy, times, train, dt=0.05)
    lat = model.measure_step_latency_ms(Y, n_steps=50)
    assert np.isfinite(lat["p50_ms"]) and np.isfinite(lat["p99_ms"])
    assert lat["n_steps"] == 50


def test_kalman_pca_fullrank_matches_raw():
    """Full-rank PCA of the same features must match kalman_raw to float tol.

    A linear invertible transform of Y is absorbed by C, d, R; filter [x,y]
    must agree. Uses two synthetic seeds (stand-in for ≥2 sessions).
    """
    from sklearn.decomposition import PCA

    for seed in (0, 7):
        Y, xy, times = _sim_kinematic_obs(n=400, seed=seed, n_obs=16, noise=0.2)
        train = np.zeros(len(Y), dtype=bool)
        train[:280] = True
        m_raw = fit_kalman_readout(Y, xy, times, train, dt=0.05)
        pred_raw = m_raw.filter_xy(Y, times)

        d = Y.shape[1]
        pca = PCA(n_components=d, svd_solver="full")
        pca.fit(Y[train])
        Z = pca.transform(Y)
        m_pca = fit_kalman_readout(Z, xy, times, train, dt=0.05)
        pred_pca = m_pca.filter_xy(Z, times)

        both = np.isfinite(pred_raw).all(1) & np.isfinite(pred_pca).all(1)
        max_abs = float(np.max(np.abs(pred_raw[both] - pred_pca[both])))
        assert max_abs < 1e-6, f"seed={seed} max_abs={max_abs:.3e}"


def test_select_kalman_pca_d_prefers_informative_d():
    """Inner-CV d selection should avoid degenerate low-d when higher d helps."""
    from analysis.real_quadrant.run_kalman_readout import select_kalman_pca_d
    from realtime.quadrant_n5 import load_quadrant_n5_yaml

    rng = np.random.default_rng(0)
    n, n_obs = 800, 24
    times = np.arange(n) * 0.05
    # kinematic path
    xy = np.column_stack([10 + 0.05 * np.arange(n), 10 + 0.02 * np.sin(np.arange(n) / 20)])
    # observations: full-rank signal of position + noise
    H = rng.normal(size=(n_obs, 2))
    Y = xy @ H.T + 0.3 * rng.normal(size=(n, n_obs))
    train = np.zeros(n, dtype=bool)
    train[:500] = True
    cfg = load_quadrant_n5_yaml()
    info = select_kalman_pca_d(Y, xy, times, train, cfg, d_grid=(2, 5, 10, 20))
    assert info["selected_d"] >= 5, info
    assert info["selection_rule"] == "kalman_readout_inner_cv_median_euclid"
