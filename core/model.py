"""Shared access to the spatial_predictive_RL model (external/spatial_predictive_RL, read-only clone).

The simulator scripts parse arguments and train at import time, so they cannot be imported. This module:
- launches a simulator script as a GPU-capped subprocess with a timestamped log (`run_model_script`);
- re-declares the network classes (copied from code/model/ratinabox_v11.py at MODEL_COMMIT) so checkpoints load;
- loads replay trajectories, activations and behavior written by a run;
- re-runs a recorded (obs, action) trajectory through frozen weights (`frozen_replay`), as run_replay_probe does.

Checkpoint to replay correspondence (with `--n_cycles 1 --replay_cycle 1`): `phase1_final.pt` holds the weights
that produced `replay_c1_pred`; `phase2_ep_<max_episodes>.pt` (needs `--checkpoint_every` dividing
`--max_episodes`) holds the post-RL weights that produced `replay_c1_postrl`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import repo_root

MODEL_REPO = repo_root() / "external" / "spatial_predictive_RL"
MODEL_COMMIT = "64fd0b7"
SCRIPTS = {
    "v11": MODEL_REPO / "code" / "model" / "ratinabox_v11.py",
    "relocation": MODEL_REPO / "code" / "model" / "ratinabox_relocation.py",
    "extinction": MODEL_REPO / "code" / "model" / "ratinabox_extinction.py",
}
# FIG2_BASE from code/runs/run_fig23_extra_seeds.py at MODEL_COMMIT (the paper's no-head base arguments).
FIG2_BASE: list[str] = [
    "--n_trials", "1000", "--timesteps", "100", "--phase1_epochs", "100", "--max_episodes", "1000",
    "--max_steps", "20", "--checkpoint_every", "2000", "--n_cycles", "1", "--interleave_epochs", "20",
    "--interleave_lr", "1e-4", "--fixed_goal", "--rnn_rl_lr", "5e-5", "--pred_loss_weight", "0.3",
    "--replay_cycle", "1", "--reward_pred_sigma", "0.15", "--reward_pred_weight", "0.3",
    "--reward_x", "0.3", "--reward_y", "0.3", "--no_show",
]
ACT_DIM = 8
HIDDEN_DIM = 512


def with_args(base: Sequence[str], **overrides) -> list[str]:
    """Copy of an argument list with `--key value` overrides (key uses underscores; value None drops the flag)."""
    out = list(base)
    for key, value in overrides.items():
        flag = f"--{key}"
        if flag in out:
            i = out.index(flag)
            has_value = i + 1 < len(out) and not out[i + 1].startswith("--")
            del out[i:i + (2 if has_value else 1)]
        if value is True:
            out.append(flag)
        elif value is not None and value is not False:
            out += [flag, str(value)]
    return out


class SparseBiasReLU(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.bias = nn.Parameter(torch.ones(hidden_size) * -0.2)

    def forward(self, x):
        return F.relu(x + self.bias)


class NextStepRNN(nn.Module):
    def __init__(self, obs_dim, act_dim=ACT_DIM, hidden_dim=HIDDEN_DIM, lambda_b=0.1, eta_b=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.W_in = nn.Linear(obs_dim, hidden_dim, bias=False)
        self.W_act = nn.Linear(act_dim, hidden_dim, bias=False)
        self.W_rec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_out = nn.Linear(hidden_dim, obs_dim)
        self.lambda_b = lambda_b
        self.eta_b = eta_b
        self.c_readout = nn.Linear(hidden_dim, 1, bias=False)
        self.g_strength = nn.Parameter(torch.zeros(1))
        self.g = SparseBiasReLU(hidden_dim)

    def forward_step(self, obs, act, h, b):
        o_in = self.W_in(obs)
        b = (1 - self.lambda_b) * b + self.eta_b * o_in
        denominator = 1 + F.softplus(self.g_strength) * self.c_readout(h)
        h = self.g((self.W_rec(h) + o_in + self.W_act(act) + b) / denominator)
        return h, b

    def predict_obs(self, h):
        return torch.sigmoid(self.W_out(h))


class Controller(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, act_dim=ACT_DIM, num_heads=2, no_goal_vec=False):
        super().__init__()
        self.no_goal_vec = no_goal_vec
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.goal_encoder = nn.Linear(2, hidden_dim)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.actor = nn.Sequential(nn.Linear(hidden_dim, 64), nn.Tanh(), nn.Linear(64, act_dim))
        self.critic = nn.Sequential(nn.Linear(hidden_dim, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, h, goal_vec):
        h = self.input_norm(h)
        if self.no_goal_vec:
            goal_vec = torch.zeros_like(goal_vec)
        g_emb = self.goal_encoder(goal_vec).unsqueeze(1)
        h_seq = h.unsqueeze(1)
        attn_out, _ = self.attention(h_seq, g_emb, g_emb)
        x = (h_seq + attn_out).squeeze(1)
        x = x + self.fc(x)
        return torch.clamp(self.actor(x), min=-20, max=20), self.critic(x)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu", no_goal_vec: bool = False) -> dict:
    """Returns {"rnn": NextStepRNN (eval), "controller": Controller (eval), "payload": raw checkpoint dict}."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    sd = payload["rnn_state_dict"]
    hidden_dim, obs_dim = sd["W_in.weight"].shape
    rnn = NextStepRNN(obs_dim, sd["W_act.weight"].shape[1], hidden_dim).to(device)
    rnn.load_state_dict(sd)
    ctrl = Controller(hidden_dim, sd["W_act.weight"].shape[1], no_goal_vec=no_goal_vec).to(device)
    ctrl.load_state_dict(payload["controller_state_dict"])
    return {"rnn": rnn.eval(), "controller": ctrl.eval(), "payload": payload}


@torch.no_grad()
def frozen_replay(rnn: NextStepRNN, obs: np.ndarray, act_idx: np.ndarray,
                  device: str | torch.device | None = None) -> np.ndarray:
    """Hidden states [T, hidden] for a recorded trajectory, from zero state, as run_replay_probe computes them.
    obs: [T, obs_dim] or [B, T, obs_dim]; act_idx: [T] or [B, T] (heading index 0-7). Batched input gives [B, T, hidden]."""
    device = device or next(rnn.parameters()).device
    single = np.ndim(act_idx) == 1
    obs_t = torch.as_tensor(np.array(obs, np.float32), device=device)
    act_t = torch.as_tensor(np.array(act_idx, np.int64), device=device)
    if single:
        obs_t, act_t = obs_t[None], act_t[None]
    n_b, n_t = act_t.shape
    act_1h = F.one_hot(act_t, ACT_DIM).float()
    h = torch.zeros(n_b, rnn.hidden_dim, device=device)
    b = torch.zeros_like(h)
    out = torch.empty(n_b, n_t, rnn.hidden_dim, device=device)
    for t in range(n_t):
        h, b = rnn.forward_step(obs_t[:, t], act_1h[:, t], h, b)
        out[:, t] = h
    out = out.cpu().numpy()
    return out[0] if single else out


def load_payload(path: str | Path) -> dict:
    """Read a dict-of-arrays Parquet written by the model's dataframe_io.save_payload."""
    import pyarrow.parquet as pq

    table = pq.read_table(Path(path))
    spec = json.loads((table.schema.metadata or {})[b"srl_payload"])
    out = {}
    for key, info in spec.items():
        if info["kind"] == "ndarray":
            flat = table.column(key).combine_chunks().values.to_numpy(zero_copy_only=False)
            out[key] = np.asarray(flat, dtype=info["dtype"]).reshape(info["shape"])
        elif info["kind"] == "tuple":
            out[key] = tuple(info["value"])
        elif info["kind"] == "none":
            out[key] = None
        else:
            out[key] = info["value"]
    return out


def run_data_dir(run_dir: str | Path) -> Path:
    return Path(run_dir) / "data"


def load_replay_trajectory(run_dir: str | Path, period: str = "replay_c1_pred") -> dict:
    """{"obs" [T, obs_dim], "act_idx" [T], "x", "y", "theta"} recorded for a frozen replay."""
    return load_payload(run_data_dir(run_dir) / f"replay_traj_{period}.parquet")


def load_activations(run_dir: str | Path, period: str) -> np.ndarray:
    """Hidden activity [T, hidden] from the long-format df_activations_<period>.parquet."""
    df = pd.read_parquet(run_data_dir(run_dir) / f"df_activations_{period}.parquet")
    n_t, n_h = int(df["timestep"].max()) + 1, int(df["neuron_id"].max()) + 1
    out = np.full((n_t, n_h), np.nan, np.float32)
    out[df["timestep"].to_numpy(), df["neuron_id"].to_numpy()] = df["activity"].to_numpy()
    return out


def load_behavior(run_dir: str | Path, period: str) -> pd.DataFrame:
    return pd.read_parquet(run_data_dir(run_dir) / f"df_behavior_{period}.parquet")


_LAUNCHER = (
    "import os, runpy, sys, torch\n"
    "from core.seed import limit_gpu\n"
    "if os.environ.get('OMP_NUM_THREADS'):\n"
    "    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))\n"
    "limit_gpu(0, float(sys.argv[1]))\n"
    "script = sys.argv[2]\n"
    "sys.argv = [script] + sys.argv[3:]\n"
    "try:\n"
    "    runpy.run_path(script, run_name='__main__')\n"
    "finally:\n"
    "    if torch.cuda.is_available():\n"
    "        print(f'[core.model] max_memory_allocated_gb={torch.cuda.max_memory_allocated() / 1e9:.3f}')\n"
)


def run_model_script(script: str | Path, args: Sequence[str], output_dir: str | Path, run_name: str,
                     gpu: int = 0, memory_fraction: float = 0.4, log_name: str = "model_log.txt",
                     timeout_s: float | None = None, cpu_threads: int | None = 4) -> dict:
    """Run a simulator script in a subprocess on one GPU with a CUDA memory cap and at most `cpu_threads` CPU
    threads (None leaves the library defaults, 64 torch threads on this machine).
    Writes <output_dir>/<run_name>/<log_name> with each output line prefixed by elapsed seconds
    (tqdm carriage returns are split into lines). Returns {"returncode", "wall_s", "run_dir", "log"}."""
    script = Path(SCRIPTS.get(str(script), script)).resolve()
    run_dir = Path(output_dir).resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / log_name
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "MPLBACKEND": "Agg",
           "PYTHONPATH": os.pathsep.join([str(repo_root()), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
           "PYTHONUNBUFFERED": "1"}
    if cpu_threads is not None:
        env.update({k: str(cpu_threads) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    cmd = [sys.executable, "-c", _LAUNCHER, str(memory_fraction), str(script), *args,
           "--output_dir", str(Path(output_dir).resolve()), "--run_name", run_name]
    t0 = time.time()
    with open(log, "w") as f:
        f.write(f"# cmd: {' '.join(cmd[3:])}\n# gpu={gpu} memory_fraction={memory_fraction} cpu_threads={cpu_threads}\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=repo_root())
        buf = b""
        try:
            while True:
                chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                *lines, buf = buf.replace(b"\r", b"\n").split(b"\n")
                for line in lines:
                    if line.strip():
                        f.write(f"[{time.time() - t0:9.1f}] {line.decode(errors='replace')}\n")
                f.flush()
                if timeout_s is not None and time.time() - t0 > timeout_s:
                    proc.kill()
                    break
            if buf.strip():
                f.write(f"[{time.time() - t0:9.1f}] {buf.decode(errors='replace')}\n")
        finally:
            rc = proc.wait()
    return {"returncode": rc, "wall_s": time.time() - t0, "run_dir": run_dir, "log": log}
