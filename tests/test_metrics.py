import numpy as np

from core.metrics import bits_per_spike, contiguous_folds, pseudo_r2


def test_perfect_rate_beats_baseline():
    rng = np.random.default_rng(0)
    rate = rng.uniform(0.5, 3, size=(500, 4))
    counts = rng.poisson(rate)
    base = np.full_like(rate, counts.mean())
    assert bits_per_spike(counts, rate, base) > 0
    assert pseudo_r2(counts, rate, base) > 0
    assert bits_per_spike(counts, base, base) == 0


def test_contiguous_folds_gap():
    for train, test in contiguous_folds(100, 4, gap=5):
        assert not np.intersect1d(train, np.arange(test[0] - 5, test[-1] + 6)).size
