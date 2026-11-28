"""Read-only adapter for the preprocessed Shai/Daniel sessions.

Session folder layout (one folder per session, e.g. 1120_02052024_2rooms):
  postions_dataset.csv   (sic) timestamp,X,Y,V,HD,valid,room at 20 Hz (0.05 s bins)
  dataset.csv            timestamp + Cell_<id> columns + X,Y,V,HD,valid,room.
                         Cell values are spike_count_rect: a CENTERED 5-bin (0.25 s) window sum, i.e. NON-CAUSAL.
  spike_rate_dataset.csv long table cell,timestamp,spike_count_bin (raw 0.05 s counts),spike_count_rect,spike_rate
  clusters_dataset.csv   one row per unit: cell (cluster id), timestamp (comma-joined spike times in s), spike (count),
                         amp, fr, ContamPct, depth, BClabel (GOOD/MUA/NON-SOMA), plus tuning metrics and Region
  Clusters.mat           sorted output (Kilosort + Bombcell labels) as MATLAB struct
  config.yaml            room boundaries/ranges, animal, date, n_total_cells

Nothing here writes to the data root. Paths are checked to stay inside it.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import data_root as _data_root

POSITIONS = "postions_dataset.csv"
DATASET = "dataset.csv"
SPIKE_RATE = "spike_rate_dataset.csv"
CLUSTERS_CSV = "clusters_dataset.csv"
CLUSTERS_MAT = "Clusters.mat"
CONFIG = "config.yaml"
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass
class SessionInfo:
    name: str
    animal: str | None
    date: str | None
    n_units: int
    duration_s: float
    t_start_s: float
    t_end_s: float
    bin_width_s: float
    sampling_rate_hz: float
    sorted_output_exists: bool
    has_positions: bool

    def to_dict(self) -> dict:
        return asdict(self)


def list_sessions(root: str | Path | None = None) -> list[str]:
    root = Path(root) if root is not None else _data_root()
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / DATASET).exists())


class Session:
    def __init__(self, name: str, root: str | Path | None = None):
        if not _NAME_RE.match(name) or name in (".", ".."):
            raise ValueError(f"bad session name: {name!r}")
        self.root = Path(root) if root is not None else _data_root()
        self.name = name
        self.dir = self.root / name
        if not self.dir.is_dir():
            raise FileNotFoundError(self.dir)
        if self.dir.resolve().parent != self.root.resolve():
            raise ValueError("session path escapes data root")

    def _p(self, fname: str) -> Path:
        return self.dir / fname

    def exists(self, fname: str) -> bool:
        return self._p(fname).exists()

    def config(self) -> dict:
        return yaml.safe_load(self._p(CONFIG).read_text())

    def positions(self) -> pd.DataFrame:
        """timestamp,X,Y,V,HD,valid,room (20 Hz). Invalid rows have NaN X/Y."""
        return pd.read_csv(self._p(POSITIONS))

    def unit_ids(self) -> list[int]:
        header = pd.read_csv(self._p(DATASET), nrows=0).columns
        return [int(c.split("_", 1)[1]) for c in header if c.startswith("Cell_")]

    def unit_table(self) -> pd.DataFrame:
        """Per-unit metadata without the spike-time lists (cell, amp, fr, spike, ContamPct, depth, BClabel, Region, ...)."""
        cols = pd.read_csv(self._p(CLUSTERS_CSV), nrows=0).columns
        keep = [c for c in cols if c != "timestamp"]
        return pd.read_csv(self._p(CLUSTERS_CSV), usecols=keep)

    def spike_times(self, cells: list[int] | None = None) -> dict[int, np.ndarray]:
        """Spike times in seconds (session clock) per unit, from clusters_dataset.csv."""
        df = pd.read_csv(self._p(CLUSTERS_CSV), usecols=["cell", "timestamp"])
        if cells is not None:
            df = df[df["cell"].isin(cells)]
        out = {}
        for cell, ts in zip(df["cell"], df["timestamp"]):
            out[int(cell)] = np.array(ts.split(","), dtype=float) if isinstance(ts, str) and ts else np.empty(0)
        return out

    def centered_counts(self) -> pd.DataFrame:
        """dataset.csv: time x Cell_<id> counts in a centered 0.25 s window. NON-CAUSAL; do not use as causal input."""
        return pd.read_csv(self._p(DATASET))

    def binned_counts(self, cells: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Raw 0.05 s spike counts from spike_rate_dataset.csv (about 0.5 GB per session file).
        Returns (timestamps [T], counts [T, N], cell ids)."""
        df = pd.read_csv(self._p(SPIKE_RATE), usecols=["cell", "timestamp", "spike_count_bin"])
        if cells is not None:
            df = df[df["cell"].isin(cells)]
        wide = df.pivot(index="timestamp", columns="cell", values="spike_count_bin").sort_index()
        return wide.index.to_numpy(), wide.to_numpy(), [int(c) for c in wide.columns]

    def info(self) -> SessionInfo:
        ts = pd.read_csv(self._p(POSITIONS), usecols=["timestamp"])["timestamp"].to_numpy()
        dt = float(np.median(np.diff(ts)))
        cfg = self.config()
        proj = cfg.get("project_info", {})
        return SessionInfo(
            name=self.name,
            animal=str(proj.get("animal")) if proj.get("animal") is not None else None,
            date=str(proj.get("date")) if proj.get("date") is not None else None,
            n_units=len(self.unit_ids()),
            duration_s=float(ts[-1] - ts[0] + dt),
            t_start_s=float(ts[0]),
            t_end_s=float(ts[-1]),
            bin_width_s=dt,
            sampling_rate_hz=1.0 / dt,
            sorted_output_exists=self.exists(CLUSTERS_MAT) and self.exists(CLUSTERS_CSV),
            has_positions=True,
        )
