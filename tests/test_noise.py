import numpy as np
import pytest

from core.noise import NOISE_VERSION, shared_gain, spikes_from_h


def _h(T=20000, N=6, seed=0):
    rng = np.random.default_rng(seed)
    h = np.maximum(0, rng.standard_normal((T, N)) + 0.5)
    h[:, 2] = 0.0
    return h


def test_drops_silent_units_and_hits_target_rates():
    out = spikes_from_h(_h(), np.random.default_rng(1), rates_hz=np.full(5, 4.0), sigma_g=0.2)
    assert list(out.kept) == [0, 1, 3, 4, 5] and out.counts.shape == (20000, 5)
    assert np.allclose(out.counts.mean(0) / 0.05, 4.0, rtol=0.1)
    assert out.version == NOISE_VERSION


def test_reproducible_and_paired():
    a = spikes_from_h(_h(), np.random.default_rng(7), rate_pool_hz=[1.0, 3.0])
    b = spikes_from_h(_h(), np.random.default_rng(7), rate_pool_hz=[1.0, 3.0])
    assert np.array_equal(a.counts, b.counts) and set(a.rates_hz) <= {1.0, 3.0}


def test_gain_properties():
    assert np.array_equal(shared_gain(100, np.random.default_rng(0), sigma_g=0), np.ones(100))
    g = shared_gain(200000, np.random.default_rng(0), sigma_g=0.3, tau_steps=20)
    z = np.log(g)
    assert abs(g.mean() - 1) < 0.02
    zc = z - z.mean()
    assert abs(np.dot(zc[1:], zc[:-1]) / np.dot(zc, zc) - np.exp(-1 / 20)) < 0.02


def test_rejects_negative_and_wrong_rate_count():
    with pytest.raises(ValueError):
        spikes_from_h(-_h(100), np.random.default_rng(0))
    with pytest.raises(ValueError):
        spikes_from_h(_h(100), np.random.default_rng(0), rates_hz=[1.0])
