import json

import numpy as np
import pytest

from core import RunLogger, seed_everything, start_run
from core.config import load_config, runs_root, repo_root
from core.disk import require_free_space


def test_logger_writes_files(tmp_path):
    lg = RunLogger("prediction", run_id="r1", root=tmp_path, config={"a": 1}, seed=3)
    assert lg.dir == tmp_path / "prediction" / "r1"
    lg.log("hello")
    lg.metrics(step=0, loss=np.float32(1.5))
    lg.metrics(step=1, loss=1.0)
    lg.summary(best=1.0)
    assert json.loads((lg.dir / "config.json").read_text()) == {"a": 1}
    assert json.loads((lg.dir / "meta.json").read_text())["seed"] == 3
    assert [m["loss"] for m in lg.read_metrics()] == [1.5, 1.0]
    assert "hello" in (lg.dir / "log.txt").read_text()
    assert json.loads((lg.dir / "summary.json").read_text()) == {"best": 1.0}


def test_logger_refuses_existing_run_and_low_disk(tmp_path):
    RunLogger("prediction", run_id="r1", root=tmp_path)
    with pytest.raises(FileExistsError):
        RunLogger("prediction", run_id="r1", root=tmp_path)
    with pytest.raises(OSError):
        require_free_space(tmp_path, 1e9)


def test_seed_reproducible(tmp_path):
    a = start_run("goalshift", seed=5, run_id="a", root=tmp_path).rng.random(3)
    b = start_run("goalshift", seed=5, run_id="b", root=tmp_path).rng.random(3)
    assert np.allclose(a, b)
    assert np.allclose(seed_everything(1).random(2), seed_everything(1).random(2))


def test_runs_root_default_inside_repo():
    assert runs_root() == repo_root() / "runs"
    assert load_config()["gpu"]["memory_fraction"] == 0.4
