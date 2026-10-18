"""Read gitignored COHORT.local.md + matched MANIFEST (counts/hashes only)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
COHORT_LOCAL = REPO / "outputs" / "report1_revision" / "COHORT.local.md"
DEFAULT_MANIFEST = Path(
    "/home/gmwager/projects/hippo-dq/outputs/data_quality/matched/MANIFEST.json"
)
MATCHED_ROOT = Path("/home/gmwager/projects/hippo-dq/outputs/data_quality/matched")

MEC_REGIONS = frozenset(
    {
        "entorhinal_transition",
        "entorhinal_cortex_layer6a",
        "entorhinal_cortex_layer5",
        "medial_entorhinal_layer1",
        "medial_entorhinal_layer2",
        "medial_entorhinal_layer3",
    }
)
SUB_REGIONS = frozenset({"hippocampal_formation_transition"})


def parse_cohort_local(path: Path | None = None) -> dict[str, Any]:
    text = (path or COHORT_LOCAL).read_text()
    out: dict[str, Any] = {"hashes": {}, "v2_sessions": [], "rows": []}

    for line in text.splitlines():
        m = re.match(r"^- (.+?) sha256: `([0-9a-f]+)`", line)
        if m:
            out["hashes"][m.group(1).strip()] = m.group(2)
            continue
        m = re.match(r"^- matched MANIFEST\.json \((.+?)\): `([0-9a-f]+)`", line)
        if m:
            out["hashes"][f"manifest_{m.group(1)}"] = m.group(2)

    # fenced session lists
    blocks = re.findall(r"## (v2_sessions|v1_sessions).*?```\n(.*?)```", text, re.S)
    for name, body in blocks:
        out[name] = [ln.strip() for ln in body.splitlines() if ln.strip()]

    # markdown table rows under "v2 lab vs sim"
    in_table = False
    for line in text.splitlines():
        if line.startswith("## v2 lab vs sim"):
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 6 or cells[0] in ("session", "---") or cells[0].startswith("---"):
            continue
        if cells[0].replace("-", "") == "":
            continue
        try:
            out["rows"].append(
                {
                    "session": cells[0],
                    "mec_lab": int(cells[1]),
                    "mec_sim": int(cells[2]),
                    "sub_lab": int(cells[3]),
                    "sub_sim": int(cells[4]),
                    "shortfall": cells[5],
                }
            )
        except ValueError:
            continue
    return out


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or DEFAULT_MANIFEST).read_text())


def manifest_rows_for_sessions(
    sessions: list[str], manifest: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    man = manifest or load_manifest()
    by_name = {s["session"]: s for s in man["sessions"]}
    rows = []
    for sid in sessions:
        ent = by_name.get(sid)
        if ent is None:
            raise KeyError(f"session missing from MANIFEST: {sid!r}")
        rows.append(ent)
    return rows


def sim_dir(session: str) -> Path:
    return MATCHED_ROOT / f"{session}_A" / "sim"
