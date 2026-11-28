from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config, repo_root, runs_root
from .disk import require_free_space
from .seed import seed_everything


def _git_hash() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root(), capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


class RunLogger:
    """Writes runs/<hypothesis>/<run-id>/{config.json, meta.json, log.txt, metrics.jsonl, summary.json}."""

    def __init__(self, hypothesis: str, run_id: str | None = None, root: str | Path | None = None,
                 config: dict | None = None, seed: int | None = None, min_free_gb: float = 5.0):
        base = Path(root) if root is not None else runs_root()
        run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.dir = base / hypothesis / run_id
        require_free_space(base, min_free_gb)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.hypothesis, self.run_id = hypothesis, run_id
        self._t0 = time.time()
        self._write_json("config.json", config or {})
        self._write_json("meta.json", {
            "hypothesis": hypothesis, "run_id": run_id, "seed": seed, "git_hash": _git_hash(),
            "python": sys.version.split()[0], "host": platform.node(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        })

    def _write_json(self, name: str, obj: Any) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=2, default=_jsonable))

    def log(self, msg: str) -> None:
        line = f"[{time.time() - self._t0:9.2f}s] {msg}"
        with open(self.dir / "log.txt", "a") as f:
            f.write(line + "\n")

    def metrics(self, step: int | None = None, **values: Any) -> None:
        rec = {"step": step, "t": round(time.time() - self._t0, 3), **values}
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec, default=_jsonable) + "\n")

    def read_metrics(self) -> list[dict]:
        p = self.dir / "metrics.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

    def summary(self, **values: Any) -> None:
        self._write_json("summary.json", values)

    def path(self, name: str) -> Path:
        return self.dir / name


@dataclass
class Run:
    logger: RunLogger
    rng: np.random.Generator
    seed: int
    config: dict


def start_run(hypothesis: str, seed: int | None = None, run_id: str | None = None,
              config: dict | None = None, root: str | Path | None = None) -> Run:
    """Seeded run: loads core config, seeds RNGs, creates the run directory and logger."""
    core_cfg = load_config()
    seed = core_cfg["seed"] if seed is None else seed
    rng = seed_everything(seed)
    cfg = {"core": core_cfg, "run": config or {}}
    logger = RunLogger(hypothesis, run_id=run_id, root=root, config=cfg, seed=seed, min_free_gb=core_cfg["min_free_gb"])
    logger.log(f"start {hypothesis} seed={seed}")
    return Run(logger=logger, rng=rng, seed=seed, config=cfg)
