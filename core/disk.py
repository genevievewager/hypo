from __future__ import annotations

import shutil
from pathlib import Path


def free_gb(path: str | Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def require_free_space(path: str | Path, min_gb: float) -> None:
    f = free_gb(path)
    if f < min_gb:
        raise OSError(f"only {f:.1f} GB free near {path}; need at least {min_gb} GB")
