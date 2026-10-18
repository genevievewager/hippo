"""Per-region unit subsample to lab MEC/SUB counts (matched-sim)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from agents.report1_revision.cohort_io import MEC_REGIONS, SUB_REGIONS

MASTER_SEED = 20261008
N_SUBSAMPLES = 10


def child_rng(session_index: int, k: int) -> np.random.Generator:
    """SeedSequence child for (session_index, k); master = MASTER_SEED."""
    ss = np.random.SeedSequence(
        MASTER_SEED, spawn_key=(int(session_index), int(k)),
    )
    return np.random.default_rng(ss)


def child_seed(session_index: int, k: int) -> int:
    """Uint32 seed drawn from the child SeedSequence (for manifests)."""
    ss = np.random.SeedSequence(
        MASTER_SEED, spawn_key=(int(session_index), int(k)),
    )
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def region_bucket(region: str) -> str | None:
    r = str(region)
    if r in MEC_REGIONS:
        return "MEC"
    if r in SUB_REGIONS:
        return "SUB"
    return None


def subsample_unit_ids(
    units_df: pd.DataFrame,
    *,
    mec_lab: int,
    sub_lab: int,
    rng: np.random.Generator,
) -> tuple[list[int], dict[str, Any]]:
    """Sample without replacement to lab counts; labels from ALL units."""
    if "unit_id" not in units_df.columns or "region" not in units_df.columns:
        raise ValueError("units_df must have unit_id and region")
    buckets: dict[str, list[int]] = {"MEC": [], "SUB": []}
    for _, row in units_df.iterrows():
        b = region_bucket(row["region"])
        if b is None:
            continue
        buckets[b].append(int(row["unit_id"]))

    chosen: list[int] = []
    meta: dict[str, Any] = {"mec_lab": int(mec_lab), "sub_lab": int(sub_lab)}
    for name, need in (("MEC", mec_lab), ("SUB", sub_lab)):
        pool = sorted(buckets[name])
        meta[f"{name.lower()}_pool"] = len(pool)
        if need > len(pool):
            raise ValueError(
                f"{name} shortfall: need {need}, have {len(pool)} in matched sim"
            )
        if need == 0:
            picked: list[int] = []
        else:
            picked = sorted(int(x) for x in rng.choice(pool, size=need, replace=False))
        meta[f"{name.lower()}_picked"] = len(picked)
        chosen.extend(picked)
    chosen = sorted(set(chosen))
    meta["n_units"] = len(chosen)
    return chosen, meta
