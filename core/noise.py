"""Shared recipe for turning deterministic model activity h into spike counts (docs/specs/README.md section 6).

One model step is one 50 ms bin. Each active unit's h is scaled to a target mean rate (Hz), then
counts ~ Poisson(g_t * rate_i(t) * dt), with a shared gain g_t = exp(sigma_g * z_t - sigma_g**2 / 2) and z_t a
unit-variance AR(1) with time constant tau_steps (so E[g_t] = 1). Units with h == 0 on every step are dropped.
Callers seed `rng` with 1000 * network_seed + replicate.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NOISE_VERSION = "noise-v1"
DT_S = 0.05


@dataclass
class NoisyCounts:
    counts: np.ndarray        # [T, N_kept] int
    kept: np.ndarray          # indices of kept units in the input h
    rates_hz: np.ndarray      # [N_kept] target mean rates
    gain: np.ndarray          # [T] shared gain g_t
    version: str = NOISE_VERSION


def shared_gain(n_steps: int, rng: np.random.Generator, sigma_g: float = 0.2, tau_steps: float = 20.0) -> np.ndarray:
    if sigma_g == 0:
        return np.ones(n_steps)
    a = np.exp(-1.0 / tau_steps)
    eps = rng.standard_normal(n_steps)
    z = np.empty(n_steps)
    z[0] = eps[0]
    s = np.sqrt(1 - a * a)
    for t in range(1, n_steps):
        z[t] = a * z[t - 1] + s * eps[t]
    return np.exp(sigma_g * z - sigma_g ** 2 / 2)


def spikes_from_h(h: np.ndarray, rng: np.random.Generator, rate_pool_hz: np.ndarray | None = None,
                  rates_hz: np.ndarray | None = None, sigma_g: float = 0.2, tau_steps: float = 20.0,
                  dt: float = DT_S) -> NoisyCounts:
    """h: [T, N] non-negative activity. Target rates: `rates_hz` (one per active unit) if given, else drawn with
    replacement from `rate_pool_hz` (use `dev_rate_pool()`), else lognormal with median 2 Hz and log-SD 1.
    Pass the same rng seed (and the same rates) for paired conditions (e.g. pre- vs post-RL) so only h differs."""
    h = np.asarray(h, float)
    if (h < 0).any():
        raise ValueError("h must be non-negative")
    kept = np.flatnonzero(h.max(axis=0) > 0)
    hk = h[:, kept]
    if rates_hz is None:
        if rate_pool_hz is not None:
            rates_hz = rng.choice(np.asarray(rate_pool_hz, float), size=kept.size, replace=True)
        else:
            rates_hz = np.exp(np.log(2.0) + rng.standard_normal(kept.size))
    rates_hz = np.asarray(rates_hz, float)
    if rates_hz.shape != (kept.size,):
        raise ValueError(f"need {kept.size} rates, got {rates_hz.shape}")
    g = shared_gain(h.shape[0], rng, sigma_g, tau_steps)
    lam = g[:, None] * hk / hk.mean(axis=0) * rates_hz * dt
    return NoisyCounts(counts=rng.poisson(lam), kept=kept, rates_hz=rates_hz, gain=g)


def dev_rate_pool(root: str | Path | None = None) -> np.ndarray:
    """Session rates (`fr`, Hz) of default-rule units in all primary dev sessions: the target-rate pool."""
    from .data import Session
    from .splits import primary_sessions, select_units

    rates = []
    for name in primary_sessions("dev", root):
        ut = Session(name, root).unit_table()
        rates.append(ut.set_index("cell").loc[select_units(ut), "fr"].to_numpy(float))
    return np.concatenate(rates)
