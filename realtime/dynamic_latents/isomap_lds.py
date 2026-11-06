"""Isomap coordinates + causal Kalman filter (nonlinear–dynamic quadrant cell).

Pre-registered in ``docs/real_data_quadrant/V2_PLAN.md`` §12 (2026-11-04).
Label: nonlinear manifold + linear dynamics (Isomap + Kalman).
Nonlinear dynamics proper remains \"not tested\".
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from realtime.dynamic_latents.adapters import DynamicLatentEmbedding
from realtime.dynamic_latents.lds import assert_readout_latents_are_filtered
from realtime.manifold_features import make_feature_transformer
from realtime.manifolds.isomap_diagnostics import DisconnectedGraphError


class IsomapLDSEmbedding(BaseEstimator, TransformerMixin):
    """Fit Isomap on train → LDS/EM on Isomap coords → Kalman filter at transform.

    Prefer :meth:`fit_from_isomap_coords` when cached full-session OOS Isomap
    coordinates exist (train in-sample / test+folds out-of-sample already
    applied). Otherwise :meth:`fit` fits Isomap with the connectivity fallback.
    """

    def __init__(
        self,
        n_components: int = 5,
        *,
        update_dt: float = 0.05,
        decode_window: float = 0.25,
        random_state: int = 42,
        n_neighbors: int = 10,
        isomap_pre_pca_enabled: bool = True,
        isomap_pre_pca_n_components: int = 50,
        require_connected_graph: bool = True,
        n_em_iters: int = 15,
        process_noise_scale: float = 0.1,
        observation_noise_scale: float = 1.0,
        max_neighbor_doublings: int = 3,
    ):
        self.n_components = int(n_components)
        self.update_dt = float(update_dt)
        self.decode_window = float(decode_window)
        self.random_state = int(random_state)
        self.n_neighbors = int(n_neighbors)
        self.isomap_pre_pca_enabled = bool(isomap_pre_pca_enabled)
        self.isomap_pre_pca_n_components = int(isomap_pre_pca_n_components)
        self.require_connected_graph = bool(require_connected_graph)
        self.n_em_iters = int(n_em_iters)
        self.process_noise_scale = float(process_noise_scale)
        self.observation_noise_scale = float(observation_noise_scale)
        self.max_neighbor_doublings = int(max_neighbor_doublings)

        self.isomap_model_: Any | None = None
        self.lds_model_: DynamicLatentEmbedding | None = None
        self.n_neighbors_used_: int | None = None
        self.used_cached_isomap_: bool = False
        self.Z_iso_full_: np.ndarray | None = None

    @property
    def supports_realtime(self) -> bool:
        return True

    @property
    def realtime_compatible(self) -> bool:
        return True

    def _fit_isomap_with_fallback(self, X_train: np.ndarray) -> Any:
        n_neighbors = int(self.n_neighbors)
        last_exc: Exception | None = None
        for attempt in range(int(self.max_neighbor_doublings) + 1):
            model = make_feature_transformer(
                "global_isomap",
                decode_window=self.decode_window,
                n_components=int(self.n_components),
                random_state=self.random_state,
                n_neighbors=int(n_neighbors),
                isomap_pre_pca_enabled=self.isomap_pre_pca_enabled,
                isomap_pre_pca_n_components=self.isomap_pre_pca_n_components,
                isomap_require_connected_graph=self.require_connected_graph,
            )
            try:
                model.fit(X_train)
                self.n_neighbors_used_ = int(n_neighbors)
                return model
            except DisconnectedGraphError as exc:
                last_exc = exc
                if attempt >= int(self.max_neighbor_doublings):
                    break
                n_neighbors = int(n_neighbors) * 2
        raise DisconnectedGraphError(
            f"isomap_lds: disconnected after {self.max_neighbor_doublings} "
            f"neighbor doublings (last n_neighbors={n_neighbors}): {last_exc}"
        )

    def _fit_lds(self, Z_obs_train: np.ndarray) -> None:
        d = int(self.n_components)
        self.lds_model_ = DynamicLatentEmbedding(
            model_name="global_lds",
            n_components=d,
            update_dt=self.update_dt,
            decode_window=self.decode_window,
            random_state=self.random_state,
            causal_default=True,
            n_em_iters=self.n_em_iters,
            process_noise_scale=self.process_noise_scale,
            observation_noise_scale=self.observation_noise_scale,
        )
        self.lds_model_.fit(np.asarray(Z_obs_train, dtype=float)[:, :d])

    def fit_from_isomap_coords(
        self,
        Z_iso_full: np.ndarray,
        fit_mask: np.ndarray,
        *,
        n_neighbors_used: int | None = None,
    ):
        """Fit LDS on cached full-session Isomap coords (OOS already applied)."""
        Z = np.asarray(Z_iso_full, dtype=float)
        mask = np.asarray(fit_mask, dtype=bool)
        d = int(self.n_components)
        if Z.ndim != 2 or Z.shape[1] < d:
            raise ValueError(f"Z_iso_full must be (n, >=d={d}), got {Z.shape}")
        if mask.shape != (Z.shape[0],):
            raise ValueError("fit_mask must match Z_iso_full length")
        self.Z_iso_full_ = Z[:, :d].copy()
        self.isomap_model_ = None
        self.used_cached_isomap_ = True
        self.n_neighbors_used_ = (
            int(n_neighbors_used) if n_neighbors_used is not None
            else int(self.n_neighbors)
        )
        self._fit_lds(self.Z_iso_full_[mask])
        return self

    def fit(self, X: np.ndarray, y: Any = None):
        """Fit Isomap on train rows; LDS on those Isomap coords.

        Call :meth:`bind_full_session` after fitting so ``transform`` can
        filter the full OOS Isomap sequence.
        """
        X = np.asarray(X, dtype=float)
        self.isomap_model_ = self._fit_isomap_with_fallback(X)
        Z_train = np.asarray(self.isomap_model_.transform(X), dtype=float)
        self.used_cached_isomap_ = False
        self.Z_iso_full_ = None
        self._fit_lds(Z_train)
        return self

    def bind_full_session(self, X_full: np.ndarray) -> np.ndarray:
        """Transform full session through fitted Isomap; store for Kalman."""
        if self.isomap_model_ is None:
            raise RuntimeError("bind_full_session requires a fitted Isomap model")
        Z = np.asarray(self.isomap_model_.transform(X_full), dtype=float)
        d = int(self.n_components)
        self.Z_iso_full_ = Z[:, :d].copy()
        return self.Z_iso_full_

    def transform(
        self,
        X: np.ndarray,
        *,
        causal: bool | None = True,
        reset: bool = True,
    ) -> np.ndarray:
        if self.lds_model_ is None:
            raise RuntimeError("IsomapLDSEmbedding must be fit before transform")
        d = int(self.n_components)
        X = np.asarray(X, dtype=float)
        if self.Z_iso_full_ is not None and len(self.Z_iso_full_) == len(X):
            Z_obs = self.Z_iso_full_[:, :d]
        elif self.isomap_model_ is not None:
            Z_obs = np.asarray(self.isomap_model_.transform(X), dtype=float)[:, :d]
            self.Z_iso_full_ = Z_obs
        else:
            raise RuntimeError(
                "isomap_lds transform: no full-session Isomap coords available"
            )
        use_causal = True if causal is None else bool(causal)
        Z = self.lds_model_.transform(Z_obs, causal=use_causal, reset=reset)
        assert_readout_latents_are_filtered(self.lds_model_.model_, Z, Z_obs)
        return Z

    def step_obs(self, z_obs: np.ndarray) -> np.ndarray:
        """Kalman filter one step given Isomap coordinates (cache / OOS path)."""
        if self.lds_model_ is None:
            raise RuntimeError("IsomapLDSEmbedding must be fit before step_obs")
        z = np.asarray(z_obs, dtype=float).ravel()[: int(self.n_components)]
        return self.lds_model_.step(z)

    def step(self, x_t: np.ndarray) -> np.ndarray:
        """Online step: Isomap OOS transform + Kalman filter.

        Requires a fitted Isomap model. Uses the deployed OOS path
        (train geodesic + kNN + kernel projection) when available.
        For cached-coord-only models use :meth:`step_obs`.
        """
        if self.lds_model_ is None:
            raise RuntimeError("IsomapLDSEmbedding must be fit before step")
        if self.isomap_model_ is None:
            raise RuntimeError(
                "step() needs fitted Isomap; use step_obs for cache-only coords"
            )
        x_t = np.asarray(x_t, dtype=float).reshape(1, -1)
        z_obs = np.asarray(self.isomap_model_.transform(x_t), dtype=float)[
            0, : self.n_components
        ]
        return self.lds_model_.step(z_obs)

    def step_sklearn(self, x_t: np.ndarray) -> np.ndarray:
        """Reference step using sklearn Isomap.transform (A9 before)."""
        if self.lds_model_ is None:
            raise RuntimeError("IsomapLDSEmbedding must be fit before step_sklearn")
        if self.isomap_model_ is None:
            raise RuntimeError("step_sklearn needs fitted Isomap")
        x_t = np.asarray(x_t, dtype=float).reshape(1, -1)
        tf = getattr(self.isomap_model_, "transform_sklearn", None)
        if tf is None:
            # Fallback: temporarily call sklearn Isomap underneath if exposed.
            iso = getattr(self.isomap_model_, "isomap_", None)
            if iso is None:
                raise RuntimeError("no sklearn Isomap transform available")
            pre = self.isomap_model_._transform_preprocess(x_t)
            z_obs = np.asarray(iso.transform(pre), dtype=float)[0, : self.n_components]
        else:
            z_obs = np.asarray(tf(x_t), dtype=float)[0, : self.n_components]
        return self.lds_model_.step(z_obs)

    def measure_step_latency_ms(
        self,
        X: np.ndarray | None = None,
        *,
        n_steps: int = 500,
        warmup: int = 50,
        path: str = "deploy",
        indices: np.ndarray | None = None,
    ) -> dict[str, float]:
        """p50 / p99 per-step ms (A9).

        A9 for ``isomap_lds`` is the **full** per-step cost: Isomap OOS
        transform + Kalman update. ``path='deploy'`` uses the geodesic+kNN
        +kernel-projection path (default). ``path='sklearn'`` times the
        reference sklearn Isomap.transform (before). ``path='kalman_only'``
        is diagnostic only and must not be reported as A9.
        """
        import time as _time

        if self.lds_model_ is None:
            raise RuntimeError("measure_step_latency_ms requires a fitted model")
        path = str(path)
        times: list[float] = []
        if path == "kalman_only":
            if self.Z_iso_full_ is None:
                raise RuntimeError("kalman_only needs Z_iso_full_")
            Z = np.asarray(self.Z_iso_full_, dtype=float)
            if indices is not None:
                idx = np.asarray(indices, dtype=int)
            else:
                idx = np.arange(min(len(Z), int(warmup) + int(n_steps)))
            if hasattr(self.lds_model_, "reset_state"):
                self.lds_model_.reset_state()
            for i, j in enumerate(idx):
                t0 = _time.perf_counter()
                self.step_obs(Z[j])
                dt = (_time.perf_counter() - t0) * 1e3
                if i >= int(warmup):
                    times.append(dt)
            latency_path = "kalman_on_oos_isomap"
        else:
            if self.isomap_model_ is None or X is None:
                raise RuntimeError(
                    "full-path A9 requires isomap_model_ and X "
                    f"(got model={self.isomap_model_ is not None}, X={X is not None})"
                )
            X = np.asarray(X, dtype=float)
            if indices is not None:
                idx = np.asarray(indices, dtype=int)
            else:
                idx = np.arange(min(len(X), int(warmup) + int(n_steps)))
            step_fn = self.step_sklearn if path == "sklearn" else self.step
            if hasattr(self.lds_model_, "reset_state"):
                self.lds_model_.reset_state()
            for i, j in enumerate(idx):
                t0 = _time.perf_counter()
                step_fn(X[j])
                dt = (_time.perf_counter() - t0) * 1e3
                if i >= int(warmup):
                    times.append(dt)
            latency_path = (
                "isomap_oos+kalman_sklearn" if path == "sklearn"
                else "isomap_oos+kalman"
            )
        arr = np.asarray(times, dtype=float)
        return {
            "step_ms_p50": float(np.median(arr)) if len(arr) else float("nan"),
            "step_ms_p99": float(np.quantile(arr, 0.99)) if len(arr) else float("nan"),
            "step_ms_max": float(np.max(arr)) if len(arr) else float("nan"),
            "n_steps_timed": int(len(arr)),
            "latency_path": latency_path,
        }
