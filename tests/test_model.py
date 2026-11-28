import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from core.config import runs_root
from core.model import (
    FIG2_BASE, MODEL_REPO, Controller, NextStepRNN, frozen_replay, load_activations, load_checkpoint,
    load_payload, load_replay_trajectory, with_args,
)


def test_with_args_overrides_and_flags():
    a = with_args(FIG2_BASE, seed=3, rnn_rl_lr=0, fixed_goal=None, reward_pred_head=True)
    assert a[a.index("--seed") + 1] == "3" and a[a.index("--rnn_rl_lr") + 1] == "0"
    assert "--fixed_goal" not in a and "--reward_pred_head" in a
    assert a.count("--n_trials") == 1 and FIG2_BASE.count("--fixed_goal") == 1


def _tiny(tmp_path, obs_dim=7):
    torch.manual_seed(0)
    rnn, ctrl = NextStepRNN(obs_dim, hidden_dim=16), Controller(hidden_dim=16)
    p = tmp_path / "ck.pt"
    torch.save({"rnn_state_dict": rnn.state_dict(), "controller_state_dict": ctrl.state_dict()}, p)
    return rnn, p


def test_checkpoint_roundtrip_and_replay(tmp_path):
    rnn, p = _tiny(tmp_path)
    loaded = load_checkpoint(p)["rnn"]
    rng = np.random.default_rng(0)
    obs, act = rng.random((50, 7)).astype(np.float32), rng.integers(0, 8, 50)
    h = frozen_replay(loaded, obs, act)
    hh, bb = torch.zeros(1, 16), torch.zeros(1, 16)
    ref = []
    with torch.no_grad():
        for t in range(50):
            a = torch.zeros(1, 8)
            a[0, act[t]] = 1
            hh, bb = rnn.forward_step(torch.tensor(obs[t])[None], a, hh, bb)
            ref.append(hh[0].numpy())
    assert h.shape == (50, 16) and np.allclose(h, np.array(ref), atol=1e-6) and (h >= 0).all()
    hb = frozen_replay(loaded, np.stack([obs, obs[::-1]]), np.stack([act, act[::-1]]))
    assert hb.shape == (2, 50, 16) and np.allclose(hb[0], h, atol=1e-6)


def test_payload_and_activations_readers(tmp_path):
    lib = MODEL_REPO / "code" / "lib"
    if not lib.exists():
        pytest.skip("model clone not present")
    sys.path.insert(0, str(lib))
    from dataframe_io import save_payload

    d = tmp_path / "run" / "data"
    d.mkdir(parents=True)
    traj = {"obs": np.arange(12, dtype=np.float32).reshape(4, 3), "act_idx": np.array([0, 3, 7, 1]),
            "x": np.zeros(4, np.float32), "y": np.ones(4, np.float32), "theta": np.zeros(4, np.float32)}
    save_payload(d / "replay_traj_replay_c1_pred.parquet", traj)
    got = load_replay_trajectory(tmp_path / "run")
    assert all(np.array_equal(got[k], v) for k, v in traj.items())
    h = np.arange(6, dtype=np.float32).reshape(3, 2)
    pd.DataFrame({"timestep": np.repeat(np.arange(3), 2), "neuron_id": np.tile(np.arange(2), 3),
                  "activity": h.ravel()}).to_parquet(d / "df_activations_p.parquet", index=False)
    assert np.array_equal(load_activations(tmp_path / "run", "p"), h)


def test_run_model_script_passes_args_threads_and_logs(tmp_path):
    from core.model import run_model_script

    script = tmp_path / "dummy.py"
    script.write_text("import os, sys\nprint('ARGS', ' '.join(sys.argv[1:]))\nprint('THREADS', os.environ['OMP_NUM_THREADS'])\n"
                      "print('a\\rb')\nsys.exit(3 if '--fail' in sys.argv else 0)\n")
    res = run_model_script(script, ["--seed", "5"], tmp_path / "out", "r1", memory_fraction=0.05, cpu_threads=2)
    log = res["log"].read_text()
    assert res["returncode"] == 0 and res["run_dir"] == (tmp_path / "out" / "r1").resolve()
    assert f"ARGS --seed 5 --output_dir {(tmp_path / 'out').resolve()} --run_name r1" in log
    assert "THREADS 2" in log and "] a\n" in log and "] b\n" in log
    assert run_model_script(script, ["--fail"], tmp_path / "out", "r2", memory_fraction=0.05)["returncode"] == 3


def _timing_run():
    runs = sorted((runs_root() / "core-model-timing").glob("seed*/data/df_activations_replay_c1_postrl.parquet"))
    return runs[0].parent.parent if runs else None


@pytest.mark.skipif(_timing_run() is None, reason="no finished timing run under runs/core-model-timing")
def test_frozen_replay_reproduces_model_run():
    run = _timing_run()
    traj = load_replay_trajectory(run)
    n = 2000
    pre = load_checkpoint(run / "checkpoints" / "phase1_final.pt")["rnn"]
    post_ck = sorted((run / "checkpoints").glob("phase2_ep_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))[-1]
    post = load_checkpoint(post_ck)["rnn"]
    for rnn, period in ((pre, "replay_c1_pred"), (post, "replay_c1_postrl")):
        h = frozen_replay(rnn, traj["obs"][:n], traj["act_idx"][:n])
        ref = load_activations(run, period)[:n]
        assert np.allclose(h, ref, atol=1e-4), period
