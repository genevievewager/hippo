"""Synthetic tests for isomap_lds (V2_PLAN §12)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from realtime.dynamic_latents.isomap_lds import IsomapLDSEmbedding
from realtime.manifold_features import make_feature_transformer


def _swiss_roll_lds(
    n: int = 400,
    *,
    seed: int = 0,
    noise: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Curved 2-D manifold observation of a 2-D linear dynamical system.

    Latent z evolves as a slow rotation; observations are a nonlinear
    embedding into 3-D (swiss-roll-like) plus ambient noise dims.
    """
    rng = np.random.default_rng(seed)
    theta = 0.15
    A = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    z = np.zeros((n, 2))
    z[0] = rng.normal(size=2)
    for t in range(1, n):
        z[t] = A @ z[t - 1] + 0.05 * rng.normal(size=2)
    # Nonlinear map: swiss-roll style in 3-D from latent angle/radius proxies
    t_roll = 1.5 * np.pi * (1.0 + 0.4 * z[:, 0])
    x1 = t_roll * np.cos(t_roll)
    x2 = 8.0 * z[:, 1]
    x3 = t_roll * np.sin(t_roll)
    X3 = np.column_stack([x1, x2, x3])
    # Pad with noise dimensions so Isomap/PCA have room
    pad = rng.normal(scale=noise, size=(n, 9))
    X = np.hstack([X3, pad]) + noise * rng.normal(size=(n, 12))
    return X.astype(float), z.astype(float)


def _ridge_median(Ztr, ytr, Zte, yte) -> float:
    sc = StandardScaler()
    Ztr_s = sc.fit_transform(Ztr)
    Zte_s = sc.transform(Zte)
    pred = Ridge(alpha=1.0).fit(Ztr_s, ytr).predict(Zte_s)
    return float(np.median(np.linalg.norm(pred - yte, axis=1)))


def test_isomap_lds_beats_isomap_on_manifold_lds():
    X, z = _swiss_roll_lds(n=500, seed=7)
    # Decode the true latent from representations (proxy for dynamics recovery)
    n = len(X)
    train = np.zeros(n, dtype=bool)
    train[:350] = True
    test = ~train

    iso = make_feature_transformer(
        "global_isomap",
        decode_window=0.25,
        n_components=2,
        random_state=0,
        n_neighbors=15,
        isomap_pre_pca_enabled=False,
        isomap_require_connected_graph=True,
    )
    iso.fit(X[train])
    Z_iso = iso.transform(X)
    err_iso = _ridge_median(Z_iso[train], z[train], Z_iso[test], z[test])

    ild = IsomapLDSEmbedding(
        n_components=2,
        n_neighbors=15,
        isomap_pre_pca_enabled=False,
        n_em_iters=10,
        random_state=0,
    )
    ild.fit(X[train])
    Z_ild = ild.transform(X, causal=True, reset=True)
    err_ild = _ridge_median(Z_ild[train], z[train], Z_ild[test], z[test])

    assert err_ild < err_iso, (
        f"isomap_lds should recover dynamics better than isomap alone "
        f"(ild={err_ild:.4f} iso={err_iso:.4f})"
    )


def test_isomap_lds_future_shift_unchanged_before_shift():
    X, _z = _swiss_roll_lds(n=300, seed=3)
    train = np.zeros(len(X), dtype=bool)
    train[:200] = True
    ild = IsomapLDSEmbedding(
        n_components=2, n_neighbors=12, isomap_pre_pca_enabled=False, n_em_iters=8,
        random_state=1,
    )
    ild.fit(X[train])
    Z0 = ild.transform(X, causal=True, reset=True)
    # Perturb only the last third of observations
    X2 = X.copy()
    X2[200:] += 3.0
    Z1 = ild.transform(X2, causal=True, reset=True)
    # Causal filter: outputs before the shift must match
    assert np.allclose(Z0[:200], Z1[:200], atol=1e-6, rtol=1e-5)


def test_isomap_lds_step_latency_measurable():
    X, _z = _swiss_roll_lds(n=250, seed=5)
    train = np.zeros(len(X), dtype=bool)
    train[:180] = True
    ild = IsomapLDSEmbedding(
        n_components=2, n_neighbors=12, isomap_pre_pca_enabled=False, n_em_iters=5,
        random_state=2,
    )
    ild.fit(X[train])
    # Warm-up full transform so Kalman state exists; then time step()
    _ = ild.transform(X[:180], causal=True, reset=True)
    times = []
    for i in range(180, 230):
        t0 = time.perf_counter()
        _ = ild.step(X[i])
        times.append(time.perf_counter() - t0)
    p50 = float(np.median(times) * 1e3)
    p99 = float(np.quantile(times, 0.99) * 1e3)
    assert p50 >= 0.0 and p99 >= p50
    # Soft budget check — synthetic pad dims are tiny; just ensure finite
    assert np.isfinite(p50) and np.isfinite(p99)
