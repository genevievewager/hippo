"""Exact spike→frame assignment: excluded-frame spikes must not enter rate maps.

Mirrors Report 4a's keep-mask test: spikes during speed-filter / gap / split
frames must not be assigned to the last kept frame via searchsorted on a
subsetted timeline.
"""
from __future__ import annotations

import numpy as np

from analysis.real_quadrant.adapter import spike_frame_indices, spike_positions


def test_excluded_frame_spikes_contribute_zero():
    dt = 0.05
    t = np.arange(0.0, 2.0, dt)  # contiguous parent
    # Alternating keep: even frames kept, odd excluded (speed filter / split)
    keep = (np.arange(len(t)) % 2) == 0
    p = np.column_stack([np.linspace(0, 10, len(t)), np.zeros(len(t))])

    # Spikes only during excluded (odd) frames — mid-interval of each odd frame
    excluded_idx = np.flatnonzero(~keep)
    st = t[excluded_idx] + 0.5 * dt

    idx = spike_frame_indices(st, t, keep=keep)
    assert idx.size == 0

    pos = spike_positions(st, t, p, keep=keep)
    assert pos.shape == (0, 2)

    # BUG pattern: searchsorted on subsetted timeline assigns to last kept frame
    t_kept = t[keep]
    p_kept = p[keep]
    buggy_idx = np.clip(np.searchsorted(t_kept, st, side="right") - 1, 0, len(t_kept) - 1)
    assert buggy_idx.size == len(st)
    assert float(np.histogram2d(p_kept[buggy_idx, 0], p_kept[buggy_idx, 1], bins=5)[0].sum()) > 0

    # Correct path: zero spike mass
    edges_x = np.linspace(-1, 11, 6)
    edges_y = np.linspace(-1, 1, 4)
    spk, _, _ = np.histogram2d(
        pos[:, 0] if len(pos) else np.array([]),
        pos[:, 1] if len(pos) else np.array([]),
        bins=[edges_x, edges_y],
    ) if len(pos) else (np.zeros((5, 3)), None, None)
    assert float(spk.sum()) == 0.0
    assert int(keep.sum()) > 0


def test_kept_frame_spikes_are_assigned():
    dt = 0.05
    t = np.arange(0.0, 1.0, dt)
    keep = np.ones(len(t), dtype=bool)
    keep[5:8] = False  # a gap of excluded frames
    p = np.column_stack([np.arange(len(t), dtype=float), np.zeros(len(t))])
    # spike in a kept frame and one in the excluded gap
    st = np.array([t[2] + 0.01, t[6] + 0.01])
    idx = spike_frame_indices(st, t, keep=keep)
    assert idx.tolist() == [2]
    pos = spike_positions(st, t, p, keep=keep)
    assert pos.shape == (1, 2)
    assert abs(pos[0, 0] - 2.0) < 1e-9
