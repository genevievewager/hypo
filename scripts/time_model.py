"""Time one reduced-budget run of the base model (FIG2_BASE with smaller phase-1 and RL budgets).
Usage: python scripts/time_model.py [--seed 100] [--gpu 0] [--n_trials 200] [--phase1_epochs 20] [--max_episodes 200]
Writes runs/core-model-timing/<run-name>/ (model outputs, timestamped model_log.txt, timing.json)."""
import argparse
import json

from core.config import runs_root
from core.model import FIG2_BASE, run_model_script, with_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--memory_fraction", type=float, default=0.4)
    ap.add_argument("--n_trials", type=int, default=200)
    ap.add_argument("--phase1_epochs", type=int, default=20)
    ap.add_argument("--max_episodes", type=int, default=200)
    a = ap.parse_args()
    args = with_args(FIG2_BASE, seed=a.seed, n_trials=a.n_trials, phase1_epochs=a.phase1_epochs,
                     max_episodes=a.max_episodes, checkpoint_every=a.max_episodes)
    name = f"seed{a.seed}_t{a.n_trials}_e{a.phase1_epochs}_ep{a.max_episodes}"
    res = run_model_script("v11", args, runs_root() / "core-model-timing", name, gpu=a.gpu,
                           memory_fraction=a.memory_fraction)
    out = {"args": args, "returncode": res["returncode"], "wall_s": res["wall_s"]}
    (res["run_dir"] / "timing.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out | {"run_dir": str(res["run_dir"])}, indent=2))


if __name__ == "__main__":
    main()
