import random

import numpy as np
import pandas as pd
import pytest
import yaml

from core.config import data_root
from core.splits import (
    Epoch, SessionMeta, UnitRule, assign_split, epoch_masks, primary_sessions, room_epochs, select_units,
    session_meta, session_split, within_epoch_folds,
)

ABA = (Epoch("A", 0.0, 1200.0), Epoch("B", 1210.0, 2400.0), Epoch("a", 2410.0, 3600.0))

FROZEN_TEST = [
    "1120_06062024_2rooms", "1120_08052024_2rooms", "1120_10062024_2rooms", "1120_11062024_2rooms",
    "1120_21042024_2rooms", "1120_23052024_2rooms", "1120_23072024_2rooms", "1130_23092024_morph",
    "1140_09092024_2rooms", "1150_09102024_2rooms", "1150_14112024_3rooms", "1150_27102024_2rooms",
    "1170_02032025_2rooms_s1", "1170_03032025_2rooms_s1", "1170_12032025_2rooms_s1", "1170_16022025_2rooms_s1",
    "1170_20012025_2rooms_4hs", "1170_23032025_2rooms_s1", "7394_18072024_2roomsB",
]


def _cfg(rooms):
    return {"preprocessing": {"map_rooms": {
        "rooms": {r: {"order": i, "index": 0, "range": list(rng)} for i, (r, rng) in enumerate(rooms)},
        "order": {i: r for i, (r, _) in enumerate(rooms)},
    }}, "project_info": {"animal": "0001"}}


def _metas():
    out = []
    for animal, n_aba, n_other in [("1", 9, 2), ("2", 3, 0), ("3", 1, 1)]:
        out += [SessionMeta(f"{animal}_s{i}", animal, ABA) for i in range(n_aba)]
        out += [SessionMeta(f"{animal}_m{i}", animal, ABA[:1] + (Epoch("mA", 1210.0, 2400.0),)) for i in range(n_other)]
    return out


def test_room_epochs_in_order_and_unique():
    ep = room_epochs(_cfg([("A", (5, 100)), ("B", (110, 200)), ("a", (210, 300))]))
    assert [e.room for e in ep] == ["A", "B", "a"] and ep[1].duration_s == 90
    dup = {"preprocessing": {"map_rooms": {"rooms": {"A": {"range": [0, 1]}}, "order": {0: "A", 1: "A"}}}}
    with pytest.raises(ValueError):
        room_epochs(dup)


def test_session_meta_from_config(tmp_path):
    s = tmp_path / "x_01"
    s.mkdir()
    (s / "config.yaml").write_text(yaml.safe_dump(_cfg([("A", (0, 1200)), ("B", (1210, 2400)), ("a", (2410, 3600))])))
    m = session_meta("x_01", tmp_path)
    assert m.animal == "0001" and m.family == "ABa" and m.room_order == ("A", "B", "a")


def test_split_deterministic_order_independent_and_stratified():
    metas = _metas()
    sp = assign_split(metas)
    shuffled = metas[:]
    random.Random(3).shuffle(shuffled)
    assert assign_split(shuffled) == sp
    assert set(sp.values()) == {"dev", "test"}
    by_group = {}
    for m in metas:
        by_group.setdefault((m.animal, m.family), []).append(sp[m.name])
    for vals in by_group.values():
        assert vals.count("test") == int(np.floor(len(vals) * 0.25 + 0.5))
    assert assign_split(metas, salt="other") != sp


def test_primary_sessions_filters_family_and_short_epochs():
    metas = _metas() + [SessionMeta("1_short", "1", ABA[:2] + (Epoch("a", 2410.0, 2410.0 + 300),))]
    sp = assign_split(metas)
    dev, test = primary_sessions("dev", metas=metas), primary_sessions("test", metas=metas)
    assert not set(dev) & set(test)
    assert all(sp[n] == "dev" for n in dev) and all(sp[n] == "test" for n in test)
    assert all("_m" not in n for n in dev + test)
    assert "1_short" not in dev + test


def test_within_epoch_folds_partition_with_gap():
    t = np.arange(-20.0, 3620.0, 0.05)
    folds = within_epoch_folds(t, ABA, n_folds=5, gap_s=1.0)
    in_any = np.any(list(epoch_masks(t, ABA).values()), axis=0)
    tests = np.array([te for _, te in folds])
    assert np.array_equal(tests.sum(0), in_any.astype(int))
    for train, test in folds:
        assert not (train & test).any() and not ((train | test) & ~in_any).any()
        for e in ABA:
            assert (test & (t >= e.t_start) & (t <= e.t_end)).sum() > 0
        tt, tr = t[test], t[train]
        assert np.min(np.abs(tr[:, None] - tt[None, ::50])) >= 1.0 - 1e-9


def test_select_units_rule():
    ut = pd.DataFrame({
        "cell": [1, 2, 3, 4, 5, 6],
        "Region": ["MEC", "SUB", "VI", "LEC", "PARA", "NC"],
        "BClabel": ["GOOD", "NON-SOMA", "GOOD", np.nan, "MUA", "GOOD"],
        "fr": [1.0, 1.0, 1.0, 1.0, 0.05, 1.0],
    })
    assert select_units(ut) == [1, 4]
    assert select_units(ut.drop(columns="BClabel")) == [1, 2, 4]
    assert select_units(ut, UnitRule(regions=("MEC",))) == [1]
    st = {1: np.linspace(1, 3590, 500), 4: np.linspace(1, 1190, 500)}
    assert select_units(ut, spike_times=st, epochs=ABA) == [1]
    with pytest.raises(KeyError):
        select_units(ut.drop(columns="Region"))


@pytest.mark.skipif(not data_root().exists(), reason="recordings not mounted")
def test_real_split_is_frozen():
    sp = session_split()
    assert len(sp) == 73
    assert [n for n, v in sp.items() if v == "test"] == FROZEN_TEST
    assert len(primary_sessions("dev")) == 45 and len(primary_sessions("test")) == 17
