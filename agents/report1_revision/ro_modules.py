"""Load Report 2 §10 modules from the read-only 9730510 worktree via importlib.

Never put the RO worktree on PYTHONPATH. hippo-r1 stays on report2-v1.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

RO_ROOT = Path("/home/gmwager/projects/hippo-r2v2-ro")
R1_ROOT = Path(__file__).resolve().parents[2]

TARGET_SHA = "9730510f801c7ee943d9a69cbac5ce22467b6ee2"
BASE_SHA = "3eeec6484d83c803028da68dd851495350a51bce"

# Order matters: deps before dependents.
_BORROWED = (
    ("analysis.real_quadrant.hf_guard", "analysis/real_quadrant/hf_guard.py"),
    ("analysis.real_quadrant.posthoc_smooth", "analysis/real_quadrant/posthoc_smooth.py"),
    ("analysis.real_quadrant.latent_cache", "analysis/real_quadrant/latent_cache.py"),
    ("analysis.real_quadrant.secondary_targets", "analysis/real_quadrant/secondary_targets.py"),
    ("analysis.real_quadrant.secondary_metrics", "analysis/real_quadrant/secondary_metrics.py"),
    ("analysis.real_quadrant.secondary_decode", "analysis/real_quadrant/secondary_decode.py"),
)

_RO_QNR_NAME = "agents.report1_revision._ro_quadrant_n5_run"
_LOADED = False


def _ensure_pkg(name: str, path: Path) -> None:
    if name in sys.modules:
        return
    m = types.ModuleType(name)
    m.__path__ = [str(path)]  # type: ignore[attr-defined]
    sys.modules[name] = m


def _load_file(modname: str, path: Path):
    if modname in sys.modules and getattr(sys.modules[modname], "__file__", None) == str(path):
        return sys.modules[modname]
    spec = importlib.util.spec_from_file_location(modname, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {modname} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def _patch_logreg_sklearn19(mod) -> None:
    """sklearn≥1.8 dropped ``multi_class=``; RO secondary_metrics still passes it."""
    import inspect

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import numpy as np

    if "multi_class" in inspect.signature(LogisticRegression).parameters:
        return

    def fit_predict_logreg(Ztr, ytr, Zte):
        scaler = StandardScaler()
        Ztr_s = scaler.fit_transform(Ztr)
        Zte_s = scaler.transform(Zte)
        clf = LogisticRegression(max_iter=500, solver="lbfgs", random_state=0)
        clf.fit(Ztr_s, np.asarray(ytr).astype(int))
        return np.asarray(clf.predict(Zte_s), dtype=int)

    def fit_predict_logreg_proba(Ztr, ytr, Zte):
        scaler = StandardScaler()
        Ztr_s = scaler.fit_transform(Ztr)
        Zte_s = scaler.transform(Zte)
        clf = LogisticRegression(max_iter=500, solver="lbfgs", random_state=0)
        ytr_i = np.asarray(ytr).astype(int)
        clf.fit(Ztr_s, ytr_i)
        return np.asarray(clf.predict_proba(Zte_s), dtype=float), np.asarray(clf.classes_)

    mod.fit_predict_logreg = fit_predict_logreg
    mod.fit_predict_logreg_proba = fit_predict_logreg_proba
    # secondary_decode binds these names at import time
    dec = sys.modules.get("analysis.real_quadrant.secondary_decode")
    if dec is not None:
        dec.fit_predict_logreg = fit_predict_logreg
        dec.fit_predict_logreg_proba = fit_predict_logreg_proba


def ensure_ro_modules(*, include_ro_analyze_source: bool = True) -> dict[str, object]:
    """Inject RO analysis modules; optionally RO ``analyze_source`` (latent cache)."""
    global _LOADED
    if not RO_ROOT.is_dir():
        raise FileNotFoundError(
            f"RO worktree missing: {RO_ROOT} (expected detached @ {TARGET_SHA[:12]})"
        )
    _ensure_pkg("analysis", R1_ROOT / "analysis")
    _ensure_pkg("analysis.real_quadrant", R1_ROOT / "analysis" / "real_quadrant")

    out: dict[str, object] = {}
    for modname, rel in _BORROWED:
        path = RO_ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        out[modname] = _load_file(modname, path)
        if modname.endswith("secondary_metrics"):
            _patch_logreg_sklearn19(out[modname])

    if include_ro_analyze_source:
        # RO analyze_source adds save_latent_cache / fold cache; R1 copy lacks it.
        # Loaded under a private name so realtime.quadrant_n5_run stays the v1 module.
        out[_RO_QNR_NAME] = _load_file(
            _RO_QNR_NAME, RO_ROOT / "realtime" / "quadrant_n5_run.py",
        )
    _LOADED = True
    return out


def ro_analyze_source():
    ensure_ro_modules(include_ro_analyze_source=True)
    return sys.modules[_RO_QNR_NAME].analyze_source


def secondary_targets():
    ensure_ro_modules(include_ro_analyze_source=False)
    return sys.modules["analysis.real_quadrant.secondary_targets"]


def secondary_decode():
    ensure_ro_modules(include_ro_analyze_source=False)
    return sys.modules["analysis.real_quadrant.secondary_decode"]


def latent_cache():
    ensure_ro_modules(include_ro_analyze_source=False)
    return sys.modules["analysis.real_quadrant.latent_cache"]
