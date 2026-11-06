"""Report-2 planned contrasts (logical method names).

grid_mode:
  final  — both arms from final-grid rows (pca/lds extended)
  grid20 — both arms locked to d≤20 era (dm / isomap / offline gpfa)
  either — unchanged methods (raw family, gpfa_causal)
"""

from __future__ import annotations

# (a, b, short_label, grid_mode)
CONTRASTS_R2 = (
    ("lds", "raw_smooth", "Dynamics vs EMA", "final"),
    ("gpfa_causal", "raw_smooth", "Causal GPFA vs EMA", "either"),
    ("lds_smooth", "raw_smooth", "LDS+EMA vs EMA", "final"),
    ("pca_smooth", "raw_smooth", "PCA+EMA vs EMA", "final"),
    ("dm_smooth", "pca_smooth", "DM+EMA vs PCA+EMA", "grid20"),
    ("raw_smooth", "raw", "EMA alone", "either"),
    # V2_PLAN §12 — nonlinear manifold + linear dynamics
    ("isomap_lds", "isomap", "Isomap+LDS vs Isomap", "grid20"),
    ("isomap_lds", "lds", "Isomap+LDS vs LDS", "grid20"),
    ("isomap_lds_smooth", "raw_smooth", "Isomap+LDS+EMA vs EMA", "grid20"),
    ("isomap_lds_smooth", "lds_smooth", "Isomap+LDS+EMA vs LDS+EMA", "grid20"),
    # V2_PLAN §13 — dynamic readout on raw counts
    ("kalman_raw", "raw_smooth", "Kalman readout vs EMA", "either"),
    ("lds", "kalman_raw", "LDS Ridge vs Kalman readout", "either"),
    ("kalman_raw", "raw_lag", "Kalman readout vs history", "either"),
    # PCA+Kalman uses Kalman inner-CV d (not Ridge PCA's primary_d)
    ("kalman_pca", "kalman_raw", "PCA+Kalman vs Kalman", "either"),
    # Descriptive (not pre-registered)
    ("kalman_raw", "lds_smooth", "Kalman vs LDS+EMA (descriptive)", "either"),
)

# Secondary / mechanism (Fig4c)
CONTRASTS_MECH = (
    ("lds", "raw_lag", "Dynamics beyond history", "final"),
)

# Descriptive interaction (not a primary contrast arm)
CONTRASTS_DESCRIPTIVE = (
    ("isomap_lds_minus_isomap", "lds_minus_pca", "Manifold×dynamics interaction", "grid20"),
)
