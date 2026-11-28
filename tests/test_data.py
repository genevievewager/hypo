from pathlib import Path

import numpy as np
import pytest

from core.config import data_root
from core.data import Session, list_sessions


def test_info_on_fake_session(fake_root):
    assert list_sessions(fake_root) == ["sess_01"]
    info = Session("sess_01", fake_root).info()
    assert info.n_units == 2
    assert info.sampling_rate_hz == pytest.approx(20.0)
    assert info.duration_s == pytest.approx(10.0)
    assert info.sorted_output_exists and info.animal == "0001"


def test_spikes_and_counts(fake_root):
    s = Session("sess_01", fake_root)
    st = s.spike_times()
    assert np.allclose(st[2], [50.1, 50.2, 51.0]) and st[8].size == 0
    t, counts, cells = s.binned_counts()
    assert counts.shape == (200, 2) and cells == [2, 8] and counts[:, 0].sum() == 200
    assert list(s.unit_table()["BClabel"]) == ["GOOD", "MUA"]


def test_rejects_bad_names_and_does_not_write(fake_root):
    with pytest.raises(ValueError):
        Session("../etc", fake_root)
    with pytest.raises(FileNotFoundError):
        Session("missing", fake_root)
    before = sorted(p.name for p in (fake_root / "sess_01").iterdir())
    s = Session("sess_01", fake_root)
    s.info(); s.positions(); s.spike_times(); s.binned_counts(); s.centered_counts()
    assert sorted(p.name for p in (fake_root / "sess_01").iterdir()) == before


@pytest.mark.skipif(not data_root().exists(), reason="recordings not mounted")
def test_real_session_readable():
    name = "1120_02052024_2rooms"
    info = Session(name).info()
    assert info.n_units == 301 and info.sampling_rate_hz == pytest.approx(20.0, rel=1e-3)
