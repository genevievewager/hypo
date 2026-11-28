"""Shared session split, room epochs, within-epoch folds and unit-selection rule.

Every hypothesis uses these so that dev/test sessions, time folds and unit sets are identical across agents.
Any change to the rule or its constants must bump SPLIT_VERSION or UNIT_RULE_VERSION; results.json records both.

Split: sessions are grouped by (animal, family) with family "ABa" (A, B, A' order) or "other"; within a group
they are ranked by sha256(salt:name) and the first round(n * TEST_FRACTION) go to "test", the rest to "dev".
The assignment does not depend on listing order or on the data contents, only on names and config.yaml.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .data import Session, list_sessions

SPLIT_VERSION = "split-v1"
UNIT_RULE_VERSION = "units-v1"
SPLIT_SALT = "hypo-split-v1"
TEST_FRACTION = 0.25
PRIMARY_ORDER = ("A", "B", "a")
HF_REGIONS = ("MEC", "SUB", "LEC", "PARA")


@dataclass(frozen=True)
class Epoch:
    room: str          # label in map_rooms, e.g. "A", "B", "a" (= A'), "mA" (morph), "b", "C"
    t_start: float     # session clock, s
    t_end: float

    @property
    def duration_s(self) -> float:
        return self.t_end - self.t_start


@dataclass(frozen=True)
class SessionMeta:
    name: str
    animal: str
    epochs: tuple[Epoch, ...]

    @property
    def room_order(self) -> tuple[str, ...]:
        return tuple(e.room for e in self.epochs)

    @property
    def family(self) -> str:
        return "ABa" if self.room_order == PRIMARY_ORDER else "other"


def room_epochs(config: Mapping) -> list[Epoch]:
    """Room epochs in recording order from config.yaml `preprocessing.map_rooms`."""
    mr = config["preprocessing"]["map_rooms"]
    labels = [mr["order"][k] for k in sorted(mr["order"], key=int)]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate room labels in map_rooms order: {labels}")
    return [Epoch(r, float(mr["rooms"][r]["range"][0]), float(mr["rooms"][r]["range"][1])) for r in labels]


def session_meta(name: str, root: str | Path | None = None) -> SessionMeta:
    cfg = Session(name, root).config()
    animal = cfg.get("project_info", {}).get("animal")
    animal = str(animal) if animal is not None else name.split("_", 1)[0]
    return SessionMeta(name=name, animal=animal, epochs=tuple(room_epochs(cfg)))


def _rank(name: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{name}".encode()).hexdigest()


def assign_split(metas: Iterable[SessionMeta], test_fraction: float = TEST_FRACTION,
                 salt: str = SPLIT_SALT) -> dict[str, str]:
    """name -> "dev" | "test", stratified by (animal, family)."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for m in metas:
        groups[(m.animal, m.family)].append(m.name)
    out = {}
    for names in groups.values():
        ranked = sorted(names, key=lambda n: _rank(n, salt))
        n_test = math.floor(len(ranked) * test_fraction + 0.5)
        for i, n in enumerate(ranked):
            out[n] = "test" if i < n_test else "dev"
    return dict(sorted(out.items()))


def all_session_meta(root: str | Path | None = None) -> list[SessionMeta]:
    return [session_meta(n, root) for n in list_sessions(root)]


def session_split(root: str | Path | None = None) -> dict[str, str]:
    return assign_split(all_session_meta(root))


def primary_sessions(split: str, root: str | Path | None = None, min_epoch_min: float = 10.0,
                     metas: Sequence[SessionMeta] | None = None) -> list[str]:
    """Sessions in `split` ("dev"/"test") with A, B, A' order and every epoch at least `min_epoch_min` long.
    The per-session unit-count requirement is applied by the caller with select_units."""
    metas = list(metas) if metas is not None else all_session_meta(root)
    sp = assign_split(metas)
    return [m.name for m in metas if sp[m.name] == split and m.family == "ABa"
            and min(e.duration_s for e in m.epochs) >= 60 * min_epoch_min]


def epoch_masks(timestamps: np.ndarray, epochs: Sequence[Epoch]) -> dict[str, np.ndarray]:
    """Boolean mask per epoch over bin timestamps (bins with t in [t_start, t_end])."""
    t = np.asarray(timestamps, float)
    return {e.room: (t >= e.t_start) & (t <= e.t_end) for e in epochs}


def within_epoch_folds(timestamps: np.ndarray, epochs: Sequence[Epoch], n_folds: int = 5,
                       gap_s: float = 1.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous time folds that cover every epoch equally: fold k tests on the k-th of n_folds equal blocks of
    each epoch and trains on the other in-epoch bins at least gap_s away from that block.
    Returns (train_mask, test_mask) pairs over `timestamps`; bins outside all epochs are in neither."""
    t = np.asarray(timestamps, float)
    folds = []
    for k in range(n_folds):
        train = np.zeros(t.shape, bool)
        test = np.zeros(t.shape, bool)
        for e in epochs:
            edges = np.linspace(e.t_start, e.t_end, n_folds + 1)
            lo, hi = edges[k], edges[k + 1]
            in_ep = (t >= e.t_start) & (t <= e.t_end)
            blk = in_ep & (t >= lo) & ((t < hi) if k < n_folds - 1 else (t <= hi))
            test |= blk
            train |= in_ep & ((t < lo - gap_s) | (t >= hi + gap_s))
        folds.append((train, test))
    return folds


@dataclass(frozen=True)
class UnitRule:
    """Default unit-selection rule. Hypotheses may restrict further (e.g. GOOD only) but must report it."""
    regions: tuple[str, ...] = HF_REGIONS
    exclude_labels: tuple[str, ...] = ("NON-SOMA",)   # unlabeled (NaN or no BClabel column) units are kept
    min_rate_hz: float = 0.1                           # whole-session `fr` from clusters_dataset.csv
    min_epoch_rate_hz: float = 0.05                    # in every epoch analysed, from spike times
    version: str = UNIT_RULE_VERSION


def select_units(unit_table: pd.DataFrame, rule: UnitRule = UnitRule(),
                 spike_times: Mapping[int, np.ndarray] | None = None,
                 epochs: Sequence[Epoch] | None = None) -> list[int]:
    """Unit ids passing `rule`. The per-epoch rate test runs only if spike_times and epochs are given."""
    if "Region" not in unit_table:
        raise KeyError("unit_table has no Region column")
    ok = unit_table["Region"].isin(rule.regions)
    if "BClabel" in unit_table:
        ok &= ~unit_table["BClabel"].isin(rule.exclude_labels)
    if "fr" in unit_table:
        ok &= unit_table["fr"] >= rule.min_rate_hz
    cells = [int(c) for c in unit_table.loc[ok, "cell"]]
    if spike_times is not None and epochs is not None:
        def epoch_ok(st):
            return all(((st >= e.t_start) & (st <= e.t_end)).sum() / e.duration_s >= rule.min_epoch_rate_hz
                       for e in epochs)
        cells = [c for c in cells if epoch_ok(np.asarray(spike_times.get(c, np.empty(0))))]
    return sorted(cells)
