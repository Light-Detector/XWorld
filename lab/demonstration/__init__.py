"""Beginner microlensing lab: physical simulation, not planet confirmation."""

import os
from pathlib import Path

# Keep caches local. This also works on machines without a graphical desktop.
_parents = Path(__file__).resolve().parents
ROOT = _parents[2] if len(_parents) > 2 and _parents[1].name == "lab" else _parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
