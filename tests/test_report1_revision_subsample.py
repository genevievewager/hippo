"""Unit subsample + RO import smoke for Report 1 revision."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.report1_revision.ro_modules import ensure_ro_modules, secondary_targets
from agents.report1_revision.subsample_units import child_rng, subsample_unit_ids


def test_subsample_deterministic_and_counts():
    regions = (
        ["entorhinal_transition"] * 40
        + ["hippocampal_formation_transition"] * 20
        + ["entorhinal_cortex_layer6a"] * 10
    )
    units = pd.DataFrame({
        "unit_id": np.arange(len(regions)),
        "region": regions,
    })
    a, ma = subsample_unit_ids(
        units, mec_lab=25, sub_lab=8, rng=child_rng(0, 0),
    )
    b, mb = subsample_unit_ids(
        units, mec_lab=25, sub_lab=8, rng=child_rng(0, 0),
    )
    assert a == b
    assert len(a) == 33
    assert ma["mec_picked"] == 25
    assert ma["sub_picked"] == 8
    c, _ = subsample_unit_ids(
        units, mec_lab=25, sub_lab=8, rng=child_rng(0, 1),
    )
    assert c != a


def test_ro_secondary_targets_importlib():
    ensure_ro_modules(include_ro_analyze_source=False)
    st = secondary_targets()
    t = np.arange(0, 1.0, 0.05)
    x = 50 + 10 * np.sin(t)
    y = 50 + 10 * np.cos(t)
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    table = st.build_secondary_target_table(
        x=x, y=y, times=t, polygon_xy_local=poly, hd_deg=None,
    )
    assert table["speed_window_s"] == pytest.approx(0.25)
    assert table["definitions"]["speed"] == "250ms_backward_position_delta"
