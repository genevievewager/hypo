"""Duplicate-unit audit (docs/specs/README.md section 3).

Two units are a duplicate pair when they sit within `max_depth_um` of each other and their spike-time
cross-correlogram density within +-center_ms is more than `ratio` times its density over base_ms lags (both sides).
This catches templates that double-count the same spikes; units whose spikes were partitioned between two
templates show a refractory dip instead and are not caught. Of each pair the unit with fewer spikes is dropped.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

AUDIT_VERSION = "dups-v1"


def _pairs_within(t_ref: np.ndarray, t_other: np.ndarray, lo: float, hi: float) -> int:
    """Number of (i, j) with lo <= t_other[j] - t_ref[i] <= hi. Both arrays sorted."""
    return int((np.searchsorted(t_other, t_ref + hi, "right") - np.searchsorted(t_other, t_ref + lo, "left")).sum())


def ccg_peak_ratio(st_a: np.ndarray, st_b: np.ndarray, center_ms: float = 1.0,
                   base_ms: tuple[float, float] = (20.0, 50.0)) -> float:
    """Density of b-minus-a lags in [-center, center] over density in base_ms on both sides. nan if no data."""
    a, b = np.sort(np.asarray(st_a, float)), np.sort(np.asarray(st_b, float))
    if a.size == 0 or b.size == 0:
        return float("nan")
    c, (b0, b1) = center_ms / 1e3, (base_ms[0] / 1e3, base_ms[1] / 1e3)
    n_center = _pairs_within(a, b, -c, c)
    n_base = _pairs_within(a, b, b0, b1) + _pairs_within(a, b, -b1, -b0)
    d_center = n_center / (2 * c)
    d_base = n_base / (2 * (b1 - b0))
    if d_base == 0:
        return float("inf") if n_center > 0 else float("nan")
    return float(d_center / d_base)


def duplicate_pairs(unit_table: pd.DataFrame, spike_times: Mapping[int, np.ndarray], cells: Sequence[int],
                    max_depth_um: float = 40.0, ratio: float = 5.0, center_ms: float = 1.0,
                    base_ms: tuple[float, float] = (20.0, 50.0)) -> pd.DataFrame:
    """All checked pairs among `cells` within max_depth_um, with columns
    cell_a, cell_b, depth_diff_um, ratio, n_a, n_b, duplicate, drop (cell to drop if duplicate, else -1)."""
    depth = unit_table.set_index("cell")["depth"]
    cells = sorted(int(c) for c in cells)
    rows = []
    for i, ca in enumerate(cells):
        for cb in cells[i + 1:]:
            dd = abs(float(depth[ca]) - float(depth[cb]))
            if dd > max_depth_um:
                continue
            sa, sb = spike_times.get(ca, np.empty(0)), spike_times.get(cb, np.empty(0))
            r = ccg_peak_ratio(sa, sb, center_ms, base_ms)
            dup = bool(np.isfinite(r) and r > ratio) or r == float("inf")
            drop = (cb if len(sb) < len(sa) else ca) if dup else -1
            rows.append((ca, cb, dd, r, len(sa), len(sb), dup, drop))
    return pd.DataFrame(rows, columns=["cell_a", "cell_b", "depth_diff_um", "ratio", "n_a", "n_b", "duplicate", "drop"])


def drop_duplicates(cells: Sequence[int], pairs: pd.DataFrame) -> list[int]:
    """`cells` without the dropped member of every duplicate pair. Pairs are resolved in order of decreasing ratio,
    skipping pairs where one member is already dropped (so two duplicates of one unit do not remove each other)."""
    dropped: set[int] = set()
    dups = pairs[pairs["duplicate"]].sort_values("ratio", ascending=False)
    for ca, cb, drop in zip(dups["cell_a"], dups["cell_b"], dups["drop"]):
        if ca in dropped or cb in dropped:
            continue
        dropped.add(int(drop))
    return [int(c) for c in cells if int(c) not in dropped]
