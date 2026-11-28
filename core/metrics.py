"""Small metric helpers. Spike predictions are rates (expected counts per bin), counts are non-negative."""
from __future__ import annotations

import numpy as np

_EPS = 1e-9


def poisson_loglik(counts: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Per-element Poisson log-likelihood (without the log(k!) term, which cancels in comparisons)."""
    rate = np.clip(rate, _EPS, None)
    return counts * np.log(rate) - rate


def poisson_nll(counts, rate) -> float:
    return float(-np.mean(poisson_loglik(np.asarray(counts, float), np.asarray(rate, float))))


def bits_per_spike(counts, rate, baseline_rate) -> float:
    """Log-likelihood gain over a baseline rate, in bits per spike (summed over all units/bins)."""
    counts = np.asarray(counts, float)
    gain = poisson_loglik(counts, np.asarray(rate, float)).sum() - poisson_loglik(counts, np.asarray(baseline_rate, float)).sum()
    n = counts.sum()
    return float(gain / n / np.log(2)) if n > 0 else float("nan")


def pseudo_r2(counts, rate, baseline_rate) -> float:
    """McFadden-style deviance explained relative to baseline_rate."""
    counts = np.asarray(counts, float)

    def dev(r):
        r = np.clip(np.asarray(r, float), _EPS, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(counts > 0, counts * np.log(counts / r), 0.0)
        return 2 * np.sum(t - (counts - r))

    d0 = dev(baseline_rate)
    return float(1 - dev(rate) / d0) if d0 > 0 else float("nan")


def r2_score(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = np.sum((y - y.mean(axis=0)) ** 2)
    return float(1 - np.sum((y - yhat) ** 2) / ss) if ss > 0 else float("nan")


def position_error(xy, xy_hat) -> float:
    """Median Euclidean error, ignoring rows with NaN."""
    d = np.linalg.norm(np.asarray(xy, float) - np.asarray(xy_hat, float), axis=-1)
    return float(np.nanmedian(d))


def contiguous_folds(n: int, n_folds: int, gap: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous (train_idx, test_idx) folds; `gap` samples either side of each test block are dropped from train."""
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    folds = []
    for a, b in zip(edges[:-1], edges[1:]):
        test = np.arange(a, b)
        train = np.concatenate([np.arange(0, max(a - gap, 0)), np.arange(min(b + gap, n), n)])
        folds.append((train, test))
    return folds
