import numpy as np
import pandas as pd

from core.units import ccg_peak_ratio, drop_duplicates, duplicate_pairs


def _spikes(rng, rate=10.0, T=600.0):
    return np.sort(rng.uniform(0, T, rng.poisson(rate * T)))


def test_ratio_detects_double_counted_spikes_only():
    rng = np.random.default_rng(0)
    a = _spikes(rng)
    b = np.sort(np.concatenate([a[::2] + rng.normal(0, 1e-4, a[::2].size), _spikes(rng, 2.0)]))
    assert ccg_peak_ratio(a, b) > 20
    assert 0.3 < ccg_peak_ratio(a, _spikes(rng)) < 3
    assert np.isnan(ccg_peak_ratio(a, np.empty(0)))


def test_pairs_respect_depth_and_drop_smaller_unit():
    rng = np.random.default_rng(1)
    a = _spikes(rng)
    st = {1: a, 2: np.sort(a[::3] + 2e-5), 3: _spikes(rng), 4: a.copy()}
    ut = pd.DataFrame({"cell": [1, 2, 3, 4], "depth": [100, 120, 140, 400]})
    pairs = duplicate_pairs(ut, st, [1, 2, 3, 4])
    assert set(map(tuple, pairs[["cell_a", "cell_b"]].values)) == {(1, 2), (1, 3), (2, 3)}
    dup = pairs[pairs["duplicate"]]
    assert list(map(tuple, dup[["cell_a", "cell_b", "drop"]].values)) == [(1, 2, 2)]
    assert drop_duplicates([1, 2, 3, 4], pairs) == [1, 3, 4]


def test_cluster_of_three_keeps_one():
    rng = np.random.default_rng(2)
    a = _spikes(rng)
    st = {1: a, 2: np.sort(a[::2] + 1e-5), 3: np.sort(a[::4] + 2e-5)}
    ut = pd.DataFrame({"cell": [1, 2, 3], "depth": [0, 20, 40]})
    assert drop_duplicates([1, 2, 3], duplicate_pairs(ut, st, [1, 2, 3])) == [1]
