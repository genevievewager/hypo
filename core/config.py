from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load core defaults, then an optional YAML on top, then env vars, then overrides (shallow per top-level key)."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    if path is not None:
        extra = yaml.safe_load(Path(path).read_text()) or {}
        for k, v in extra.items():
            cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    if os.environ.get("HYPO_DATA_ROOT"):
        cfg["data_root"] = os.environ["HYPO_DATA_ROOT"]
    if os.environ.get("HYPO_RUNS_DIR"):
        cfg["runs_root"] = os.environ["HYPO_RUNS_DIR"]
    for k, v in (overrides or {}).items():
        cfg[k] = v
    return cfg


def _resolve(p: str | os.PathLike) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else repo_root() / p


def runs_root(cfg: dict[str, Any] | None = None) -> Path:
    return _resolve((cfg or load_config())["runs_root"])


def data_root(cfg: dict[str, Any] | None = None) -> Path:
    return _resolve((cfg or load_config())["data_root"])
