"""Deployed Isomap OOS path matches sklearn to float tolerance."""

from __future__ import annotations

import numpy as np

from realtime.manifolds.isomap import IsomapManifoldEncoder


def test_isomap_deploy_oos_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 16))
    X = np.maximum(X, 0.0)  # count-like
    enc = IsomapManifoldEncoder(
        n_components=3,
        n_neighbors=8,
        pre_pca_enabled=False,
        require_connected_graph=True,
        random_state=0,
    )
    enc.fit(X[:80])
    Xq = X[80:100]
    z_dep = enc.transform(Xq)
    z_sk = enc.transform_sklearn(Xq)
    assert z_dep.shape == z_sk.shape
    assert np.allclose(z_dep, z_sk, atol=1e-5, rtol=1e-5)


def test_isomap_deploy_single_row_matches_sklearn():
    rng = np.random.default_rng(1)
    X = np.maximum(rng.normal(size=(90, 12)), 0.0)
    enc = IsomapManifoldEncoder(
        n_components=2, n_neighbors=6, pre_pca_enabled=False, random_state=1,
    )
    enc.fit(X[:60])
    for i in range(60, 70):
        a = enc.transform(X[i:i + 1])
        b = enc.transform_sklearn(X[i:i + 1])
        assert np.allclose(a, b, atol=1e-5, rtol=1e-5)
