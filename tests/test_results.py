import copy
import json

import pandas as pd
import pytest

from core.results import PER_UNIT_COLUMNS, load_results, validate_results, write_results

VALID = {
    "schema_version": "results-v1", "hypothesis": "covariance", "arm": "primary", "kind": "data", "split": "test",
    "run_id": "primary-data-test-20261220-0900", "git_hash": "abc", "spec_commit": "def",
    "split_version": "split-v1", "unit_rule_version": "units-v1", "unit_filter": "default", "seeds": [0],
    "sessions": ["s1", "s2"], "n_sessions": 2, "n_animals": 1, "n_units_total": 300,
    "statistic": {"name": "R_1s_excess_reliability", "units": "correlation", "direction": "greater",
                  "estimate": 0.15, "ci95": [0.10, 0.20], "ci90": [0.11, 0.19], "p_one_sided": 0.01,
                  "sesoi": 0.10, "aggregation": "animal-weighted mean", "n_animals_predicted_sign": 1},
    "effect_size": {"name": "ratio", "estimate": 1.1, "ci95": [1.0, 1.2]},
    "control": {"name": "A' vs A", "estimate": 0.0, "ci95": [-0.01, 0.01], "passed": True},
    "decision": "supported", "per_unit_of_analysis": "per_session.csv", "deviations": [],
    "runtime_s": 12.5, "gpu": {"device": "cpu", "memory_fraction_cap": 0.4, "max_allocated_gb": 0.0},
}


def _mod(**kw):
    r = copy.deepcopy(VALID)
    r.update(kw)
    return r


def test_valid_example_passes():
    assert validate_results(VALID) == []


@pytest.mark.parametrize("bad", [
    _mod(spec_commit=None),
    _mod(split="dev", run_id="primary-data-dev-x"),
    _mod(arm="n8"),
    _mod(kind="sim"),
    _mod(run_id="primary-data-20261220"),
    _mod(n_sessions=3),
    _mod(decision="maybe"),
    _mod(gpu={"device": "cuda:0", "memory_fraction_cap": 0.5}),
    _mod(statistic={**VALID["statistic"], "ci95": [0.03, 0.01]}),
    _mod(statistic={k: v for k, v in VALID["statistic"].items() if k != "sesoi"}),
    _mod(control={"name": "x", "estimate": 0.0, "ci95": [0, 0]}),
    {k: v for k, v in VALID.items() if k != "hypothesis"},
])
def test_invalid_examples_fail(bad):
    assert validate_results(bad)


def test_dev_and_sim_variants():
    assert validate_results(_mod(split="dev", run_id="primary-data-dev-1", decision="exploratory", spec_commit=None)) == []
    assert validate_results(_mod(arm="n7", kind="sim", split="sim", run_id="n7-sim-sim-1", sessions=[], n_sessions=0)) == []


def test_rarity_replaces_sparse():
    assert validate_results(_mod(hypothesis="rarity", arm="adapt_bound")) == []
    assert validate_results(_mod(hypothesis="rarity", arm="primary")) == []
    assert validate_results(_mod(hypothesis="sparse"))


def test_write_and_load(tmp_path):
    per = pd.DataFrame([{c: 0 for c in PER_UNIT_COLUMNS}])
    p = write_results(tmp_path, VALID, per)
    assert load_results(p) == VALID and (tmp_path / "per_session.csv").exists()
    with pytest.raises(ValueError):
        write_results(tmp_path, _mod(decision="maybe"))
    with pytest.raises(ValueError):
        write_results(tmp_path, VALID, per.drop(columns="metric"))
    (tmp_path / "bad.json").write_text(json.dumps(_mod(split="x")))
    with pytest.raises(ValueError):
        load_results(tmp_path / "bad.json")
