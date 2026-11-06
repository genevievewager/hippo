"""Builder must refuse any Report 2 output path outside this worktree."""
from __future__ import annotations

from pathlib import Path

import pytest

from analysis.real_quadrant.report.make_report2_v2 import (
    OUT,
    REPO,
    allowed_out_dir,
    assert_out_dir_allowed,
)


def test_allowed_out_dir_is_worktree_reports_report2():
    allowed = allowed_out_dir()
    assert allowed == (REPO / "reports" / "report2").resolve()
    assert allowed == OUT.resolve()
    # Must not be the live hippo checkout.
    assert "hippo-r2v2" in str(allowed)
    assert not str(allowed).endswith("/hippo/reports/report2")


def test_assert_out_dir_allows_canonical_path():
    assert assert_out_dir_allowed(OUT) == OUT.resolve()
    assert assert_out_dir_allowed(OUT.resolve()) == OUT.resolve()


def test_assert_out_dir_refuses_hippo_checkout(tmp_path: Path):
    forbidden = Path("/home/gmwager/projects/hippo/reports/report2")
    with pytest.raises(SystemExit) as ei:
        assert_out_dir_allowed(forbidden)
    msg = str(ei.value)
    assert "refuse out dir" in msg
    assert str(allowed_out_dir()) in msg


def test_assert_out_dir_refuses_arbitrary_path(tmp_path: Path):
    with pytest.raises(SystemExit) as ei:
        assert_out_dir_allowed(tmp_path / "reports" / "report2")
    assert "refuse out dir" in str(ei.value)
