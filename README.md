# hypo

Shared core for the **locked four** hypothesis agents (`covariance`, `coupling`, `sparse`, `behavior-linked`). Specs and shared protocol: `docs/specs/` (start with `docs/specs/README.md`). Historical selection notes: `docs/hypothesis-selection-v2.md` / `docs/hypothesis-selection.md` (superseded as the peer set). Archived demoted peers: `docs/specs/archive/`.

## Layout
- `core/` shared code: `config` (+ `config.yaml`), `data` (read-only session adapter), `metrics`, `runlog` (run logger and `start_run`), `seed` (`seed_everything`, `limit_gpu`), `disk`, `splits` (shared dev/test session split, room epochs, within-epoch folds, unit-selection rule), `model` (GPU-capped launcher for the simulator scripts, network classes, checkpoint/replay/activation loaders, frozen replay), `noise` (shared spikes-from-h recipe), `units` (duplicate-unit audit), `results` (results.json schema validator and writer). Hypothesis agents import it and must not edit it.
- `scripts/time_model.py` times one reduced-budget model run (`runs/core-model-timing/`).
- `hypotheses/<word>/` one folder per hypothesis, each with its own branch `hyp/<word>`. The old H# ids map to words in `docs/hypothesis-selection.md`.
- `tests/`, `scripts/smoke_core.py`, `docs/`.
- `runs/<hypothesis>/<run-id>/` outputs (gitignored). `external/` read-only reference clones, e.g. `external/spatial_predictive_RL` (gitignored).

Everything lives inside this folder: venv, caches, outputs, external clones.

## Setup
The venv is `/home/gmwager/projects/hypo/.venv`. It reuses the system torch 2.9.1 (CUDA 12.8) from `/opt/venvs/main` through a `.pth` file, so torch is not installed twice. `/home` is nearly full (check with `df -h /home`); keep caches inside the repo.

```bash
cd /home/gmwager/projects/hypo
export PIP_CACHE_DIR=$PWD/.cache/pip UV_CACHE_DIR=$PWD/.cache/uv
uv venv --system-site-packages --python /usr/bin/python3.12 .venv
echo /opt/venvs/main/lib/python3.12/site-packages > .venv/lib/python3.12/site-packages/system_main.pth
uv pip install --python .venv/bin/python --no-deps -e . pytest==9.2.0   # numpy/pandas/scipy/PyYAML/torch come from /opt/venvs/main
uv pip install --python .venv/bin/python --no-deps ratinabox==1.15.3 tqdm==4.67.1 pyarrow==22.0.0 shapely==2.1.2   # model simulator deps; --no-deps keeps numpy/scipy/matplotlib from /opt/venvs/main
source .venv/bin/activate
python -m pytest -q
python scripts/smoke_core.py            # writes runs/core-smoke/<session>/
```

`requirements.txt` pins the versions in use (torch/numpy/pandas/scipy/PyYAML come from the system env; they match the pins).

## Rules
- Recordings at `/data/ecephys/Shai_Daniel_12032026` are read-only. Use `core.data.Session`; never copy them into the repo or write there.
- One GPU at most, memory capped at 0.4: `core.seed.limit_gpu(device, 0.4)`. Another user's jobs share both GPUs; never touch processes you did not start.
- Check free space before large writes (`core.disk.require_free_space`; `RunLogger` does this, default 5 GB).
- Seeded runs: `run = core.start_run("covariance", seed=0)` then `run.logger.log/metrics/summary`.
- Session split and unit selection come from `core.splits` only. Test sessions stay unopened until the hypothesis's analysis plan is committed (`docs/specs/README.md`).

## Data notes (see `core/data.py`)
- 73 sessions, 20 Hz (0.05 s bins), 16 to 860 units per session, 41 to 72 min. Sorted output (`Clusters.mat`, `clusters_dataset.csv`) exists for all.
- `dataset.csv` and `spike_count_rect` are a centered 0.25 s window sum: non-causal. Use `Session.binned_counts()` (raw bins) or `Session.spike_times()` for causal models.
- `data_loader.py` and `preprocess.py` in the data folder are one-line wrappers importing a `utils` package that is not included; they cannot run here. Details and what was found elsewhere: `docs/data-notes.md`.
