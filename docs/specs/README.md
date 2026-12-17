# Shared protocol for the four locked hypothesis agents

**LOCKED FOUR (2026-12-07; specs revised 2026-12-17):** [`covariance`](covariance.md), [`coupling`](coupling.md), [`rarity`](rarity.md), [`behavior-linked`](behavior-linked.md).

Project-store lock: coordinator `docs/hypothesis-direction-revision.md`. PhD framing: `docs/phd-proposal-suggestions.md`. VTA↔sim write-in: coordinator `docs/four-hypotheses-sim-vta.md`. Data facts: `docs/data-notes.md`. Historical selection: `docs/hypothesis-selection-v2.md` (superseded as the peer set).

**Not peer science (archived):** [`archive/transitions.md`](archive/transitions.md) (dropped), [`archive/prediction.md`](archive/prediction.md) (Aim 1 / methods only), [`archive/context.md`](archive/context.md) (folded into `behavior-linked`). Fail-only `adapt_bound` lives under `rarity` (formerly `sparse`) as a secondary contrast only.

**Naming.** The hypothesis formerly called `sparse` is now **`rarity`** everywhere (spec, `hypotheses/rarity/`, branch `hyp/rarity`, results id).

Status: **draft for user review.** No hypothesis code exists yet. Agents start only after the user approves the specs and the pre-launch items in section 10. **Do not** start the 20-seed cohort or launch coding agents until explicitly approved.

## 1. Branches and file ownership

- One branch per hypothesis, `hyp/<word>`, created from `main` by that agent (`covariance`, `coupling`, `rarity`, `behavior-linked`). Agents never push to `main` or to another agent's branch. The coordinator merges to `main` after the user signs off a checkpoint. (Spec-only edits on `main` are allowed when the user authorises them.)
- An agent writes only under `hypotheses/<word>/` (code, configs, its `CORE_REQUESTS.md`, its notes) and `runs/<word>/` (outputs; gitignored). The one exception is its own spec, `docs/specs/<word>.md`, where it fills in the analysis plan and the "Deviations" section.
- No edits to `core/` (except via accepted `CORE_REQUESTS.md`), `tests/` (except new tests under `hypotheses/<word>/tests/`), `external/`, other `hypotheses/*`, other specs, or root `README.md`.
- `external/spatial_predictive_RL` (commit `64fd0b7`) is read-only. Run its scripts through `core.model.run_model_script` and load their outputs with `core.model` (section 6). Copy simulator code into `hypotheses/<word>/sim/` only to extend it (e.g. goal-probe for `behavior-linked`), with a header naming the source file and commit. Never edit the clone.
- Recordings (`/data/ecephys/Shai_Daniel_12032026`) and `~/projects/npx_analysis_Gen` are read-only; read them through `core.data.Session` only.

## 2. Proposing core changes: `CORE_REQUESTS.md`

When an agent needs something shared (a bug fix, a helper that another hypothesis will also need, a dependency), it does not write it into `core/`. It appends an entry to `hypotheses/<word>/CORE_REQUESTS.md` on its branch, and may prototype the code inside its own folder meanwhile:

```markdown
## R<n>: <short title>            (status: open | accepted | done | declined)
- Need: what and why, which milestone it blocks.
- Proposed API: function signatures, inputs/outputs, units.
- Prototype: hypotheses/<word>/<path> (if any), with tests.
- Other users: which hypotheses would also use it.
```

The coordinator reads all four files at every checkpoint, implements accepted requests on `main` with tests, and agents then merge `main` into their branch. Agents must not depend on another agent's prototype.

## 3. Shared data rules

**Session split (`core.splits`, version `split-v1`).** Sessions are stratified by animal and by family (A-B-A' vs other), ranked by `sha256("hypo-split-v1:<name>")`, and the first `round(0.25 n)` of each stratum go to test. The split is frozen by a test (`tests/test_splits.py`). All four hypotheses use it.

- **Primary sessions** = `primary_sessions(split)`: room order A, B, A' (`a`) with every epoch at least 10 min. Dev: 45 sessions (animals 1120, 1130, 1140, 1150, 1170, 7394). Test: 17 sessions (1120 x7, 1140 x1, 1150 x2, 1170 x6, 7394 x1):
  `1120_06062024_2rooms, 1120_08052024_2rooms, 1120_10062024_2rooms, 1120_11062024_2rooms, 1120_21042024_2rooms, 1120_23052024_2rooms, 1120_23072024_2rooms, 1140_09092024_2rooms, 1150_09102024_2rooms, 1150_27102024_2rooms, 1170_02032025_2rooms_s1, 1170_03032025_2rooms_s1, 1170_12032025_2rooms_s1, 1170_16022025_2rooms_s1, 1170_20012025_2rooms_4hs, 1170_23032025_2rooms_s1, 7394_18072024_2roomsB`.
- **Other sessions** (morph, 3-room, A-B only) keep the same dev/test label. Dev: `1130_25092024_morph` (A-mA-a), `1150_12112024/18112024/28112024_3rooms` (A-B-mA-b), `1150_10112024_3rooms` (A-B-C), `1170_22012025_2rooms_4hs` (A-B). Test: `1130_23092024_morph` (A-mA), `1150_14112024_3rooms` (A-B-mA-b). Available for development; not required by the locked four unless a spec says so.
- **Excluded from primary** for a short A' epoch (under 10 min): `1120_07072024_2rooms`, `1170_23012025_2rooms_4hs`, `7394_03072024_2rooms` (all dev). They may be used for development only.
- **What "test" means.** Models are session-specific (units differ), so a test session's model is still fit on that session's own training folds. "Test" means: every design choice (hyperparameters, latent dimension, window, thresholds, matching calipers, the statistic itself) is fixed on dev sessions, and test sessions are run once, after the analysis plan is committed (section 7).

**Within-session time folds.** `within_epoch_folds(timestamps, epochs, n_folds=5, gap_s=1.0)`: fold k tests on the k-th fifth of every room epoch and trains on in-epoch bins more than 1 s away, so each fold covers A, B and A' equally. Use these folds for every within-session fit. Bins between epochs (room NaN) are in no fold.

**Unit selection (`UnitRule`, version `units-v1`).** Region in {MEC, SUB, LEC, PARA} (VI, TEa, NC excluded); `BClabel != NON-SOMA` (unlabeled units, which are all units in 7 sessions, are kept); session rate `fr >= 0.1` Hz; at least 0.05 Hz in every epoch analysed (pass `spike_times` and `epochs` to `select_units`). A primary session needs at least 20 selected units (all 62 pass today). A hypothesis may restrict further (e.g. GOOD only, one region) but must state it in its spec and report `unit_filter` in results.

**Causal binning.** Use `Session.binned_counts()` (raw 50 ms `spike_count_bin`) or `Session.spike_times()`. Never use `dataset.csv`, `spike_count_rect`, `spike_rate` or `Session.centered_counts()` as model input or target: they include 125 ms of future spikes. Any smoothing must be causal (a one-sided kernel ending at the current bin). Behavioral covariates (X, Y, V, HD from `postions_dataset.csv`) at bin t are allowed as inputs at t. Rows with `valid == False` are dropped from targets but kept as spike history. Per-unit tuning metrics in `clusters_dataset.csv` (SI, Gridness, ...) were computed on whole sessions with centered bins; use them only for descriptive matching, never as model inputs, and say so.

**Duplicate units.** Kilosort can split one neuron into two templates, which fakes zero-lag covariance, coupling and spillover. Every agent uses `core.units` (version `dups-v1`): `duplicate_pairs(unit_table, spike_times, cells)` flags two selected units with `|depth difference| <= 40` um (depth is in 20 um channel steps) whose spike-time cross-correlogram density within +-1 ms exceeds 5 times its density over 20-50 ms lags (both sides); `drop_duplicates(cells, pairs)` removes the unit with fewer spikes. Spike times have 30 kHz resolution. Report the number of pairs removed and `AUDIT_VERSION`. The rule catches templates that double-count spikes, not units whose spikes were partitioned between two templates.

**Region.** Results pool all hippocampal-formation regions by default and also report per region (MEC sessions come from 1120 and 1150; SUB from 1130/1140/1150/1170/7394; LEC from 1170; PARA from 1130). Region and animal are confounded, so per-region results are descriptive.

## 4. Statistics conventions

- **Unit of analysis.** Real data: the session (one number per session per arm). Simulation: the network seed, paired across conditions (same seed means identical pre-RL network, environment and replay trajectory).
- **Primary estimate.** Real data: animal-weighted mean (average sessions within animal, then average animals). CI: 95% hierarchical bootstrap (resample animals, then sessions within animal; 10,000 resamples; seed 0). p-value: one-sided sign-flip permutation test on session-level effects (10,000 permutations; seed 0). Also report the session-level median and the number of animals whose mean has the predicted sign. Simulation: mean of seed-level paired differences, 95% bootstrap CI over seeds, one-sided sign-flip test over seeds.
- **Decision rule.** Each spec pre-registers a direction and a smallest effect size of interest (SESOI). `supported`: one-sided p < 0.05 and point estimate >= SESOI. `falsified`: the 90% CI lies entirely below SESOI (equivalence), or p < 0.05 in the opposite direction. Otherwise `inconclusive`. Secondary arms use the same rule; multiple secondary statistics are Holm-corrected within a hypothesis.
- **Sample size.** Real data: all primary sessions in the split; no optional stopping. Simulation: 20 seeds (0-19); if `inconclusive`, at most one pre-registered extension to 50 seeds (0-49). Seeds that fail the model's quality gate (5.0-bit threshold from `results/aggregate/cohorts.json` in the clone) are recorded as failed, never renumbered or silently replaced.

## 5. Run ids, seeds and outputs

- Create runs with `core.start_run("<word>", seed=..., run_id=...)`; outputs go to `runs/<word>/<run-id>/`.
- **Run id:** `<arm>-<kind>-<split>-<YYYYMMDD-HHMM>`, where arm is `primary` or the secondary id (`n7`, `n6`, `adapt_bound`, `context`), kind is `data` or `sim`, split is `dev`, `test` or `sim`. Example: `primary-data-test-20261220-0900`. A run id containing `-test-` must reference the committed analysis plan (section 7).
- **Seeds.** Data analyses use seed 0 for every random step (bootstrap, permutation, k-means and FA initialisation, unit halves); repeat with seeds 1-4 only as a reported robustness check. Model networks use seeds 0-19 (or 0-49), passed as the model's `--seed`. Noise replicates on model activity use `seed = 1000 * network_seed + replicate`.
- **Disk.** Each agent keeps `runs/<word>/` under 20 GB, prunes model runs with the clone's `code/runs/prune_run.py` (keep the replay pair and the checkpoints it needs; a pruned run is about 175 MB, an unpruned one about 440 MB), and checks `core.disk.require_free_space` before large writes.

### Standard `results.json`

Every analysis run that produces a hypothesis-level number writes `runs/<word>/<run-id>/results.json` (one object; additional files are free-form). Required fields:

```json
{
  "schema_version": "results-v1",
  "hypothesis": "covariance",
  "arm": "primary",
  "kind": "data",
  "split": "test",
  "run_id": "primary-data-test-20261220-0900",
  "git_hash": "<commit of hyp/<word> used>",
  "spec_commit": "<commit where docs/specs/<word>.md analysis plan was locked, or null for exploratory runs>",
  "split_version": "split-v1",
  "unit_rule_version": "units-v1",
  "unit_filter": "default | description of any extra restriction",
  "seeds": [0],
  "sessions": ["1120_06062024_2rooms", "..."],
  "n_sessions": 17, "n_animals": 5, "n_units_total": 4321,
  "statistic": {
    "name": "R_1s_excess_reliability",
    "units": "correlation",
    "direction": "greater",
    "estimate": 0.0, "ci95": [0.0, 0.0], "ci90": [0.0, 0.0], "p_one_sided": 1.0,
    "sesoi": 0.10,
    "aggregation": "animal-weighted mean of session values",
    "n_animals_predicted_sign": 0
  },
  "effect_size": {"name": "e.g. standardized mean difference or ratio", "estimate": 0.0, "ci95": [0.0, 0.0]},
  "control": {"name": "e.g. A' vs A, or rnn_rl_lr=0", "estimate": 0.0, "ci95": [0.0, 0.0], "passed": true},
  "decision": "supported | falsified | inconclusive | exploratory",
  "per_unit_of_analysis": "per_session.csv",
  "deviations": [],
  "runtime_s": 0.0,
  "gpu": {"device": "cuda:0 | cpu", "memory_fraction_cap": 0.4, "max_allocated_gb": 0.0}
}
```

Write it with `core.results.write_results(run_dir, results, per_unit_table)`, which validates both files (required fields and types, allowed hypothesis/arm/kind/split/decision values, `-<split>-` in the run id, `spec_commit` required for test runs, `exploratory` required for dev runs, CI ordering, memory cap at most 0.4) and refuses to write invalid ones. `core.results.load_results` validates on read.

`per_session.csv` (or `per_seed.csv` for simulations) is long format with columns `hypothesis, arm, split, session, animal, region, epoch_pair, n_units, metric, value, control_value`; use `region = "pooled"` and `epoch_pair = "all"` where they do not apply. Exploratory runs on dev data use `"decision": "exploratory"` and `"spec_commit": null`. These two files are what the cross-hypothesis comparison reads; nothing else is required to be comparable.

## 6. Shared simulation conventions

- **Model runs.** Base arguments are `FIG2_BASE` from `external/spatial_predictive_RL/code/runs/run_fig23_extra_seeds.py` (`--n_trials 1000 --timesteps 100 --phase1_epochs 100 --max_episodes 1000 --max_steps 20 --n_cycles 1 --interleave_epochs 20 --interleave_lr 1e-4 --fixed_goal --rnn_rl_lr 5e-5 --pred_loss_weight 0.3 --replay_cycle 1 --reward_x 0.3 --reward_y 0.3 --no_show`). Each spec lists only what it changes. With `--n_cycles 1 --replay_cycle 1`, the frozen-replay pair (`replay_c1_pred` from post-phase-1 weights, `replay_c1_postrl` from post-RL weights) differs only through RL updates to the RNN, because interleaved predictive training happens after the replay. So `--rnn_rl_lr 0` gives bit-identical replay activity: an exact null that every sim arm must reproduce as a sanity check.
- **VTA write-in mapping (all four).** Real experiments may use VTA electrical or optogenetic stimulation as the reinforcer. The sim **cannot** inject VTA light or current. Map that reinforcer to the **existing** controller reward pathway, with optional `--rnn_rl_lr` as the dopamine-like update into the RNN. Do not add a VTA module. Details: each spec’s Simulation arm and the Project-store note `docs/four-hypotheses-sim-vta.md`.
- **Determinism.** The scripts re-seed before phase 1, so one `--seed` gives the same object layout, pre-RL network and replay trajectory in every condition. Conditions are paired by seed.
- **Launching.** The scripts parse arguments and train at import and do not cap GPU memory. Use `core.model.run_model_script("v11" | "relocation" | "extinction", args, output_dir=runs/<word>/<run-id>/model, run_name=f"seed{k}", gpu=<assigned>, memory_fraction=...)`: it runs the script in a subprocess on one GPU under `limit_gpu`, writes a timestamped `model_log.txt` (ending with the peak GPU memory), and returns the exit code and wall time. Build argument lists with `core.model.with_args(FIG2_BASE, seed=k, rnn_rl_lr=0, ...)`. To compare post-RL weights with the replay, set `--checkpoint_every` to a divisor of `--max_episodes` so that `checkpoints/phase2_ep_<max_episodes>.pt` is saved (`FIG2_BASE` uses 2000, which saves none).
- **Reading runs.** `core.model.load_checkpoint`, `load_replay_trajectory`, `load_activations`, `load_behavior`, and `frozen_replay(rnn, obs, act_idx)` (batched over trajectories), so agents never copy the network classes or import the scripts.
- **Noise-added activity ("spikes from h").** `core.noise.spikes_from_h(h, rng, rate_pool_hz=core.noise.dev_rate_pool(), sigma_g=...)` (version `noise-v1`). Model step = one 50 ms bin. For unit i, scale `h_i` so its mean rate equals a rate drawn (seeded) from the dev-session HF unit rate distribution, then `counts ~ Poisson(g_t * rate_i(t) * 0.05)`, with shared gain `g_t = exp(sigma_g * z_t - sigma_g^2 / 2)` and `z_t` a unit-variance AR(1) with time constant 20 steps. Default `sigma_g = 0.2`; `sigma_g = 0` is the independent-noise case. Units silent on the whole trajectory are dropped. All four hypotheses use this recipe so model effect sizes are comparable.
- **GPU.** One GPU per agent, total memory cap 0.4 of that GPU summed over the agent's concurrent processes (e.g. four processes at 0.1). Proposed assignment: GPU 0 for `covariance`, `coupling`; GPU 1 for `rarity`, `behavior-linked`. Another user's jobs share both GPUs; never touch processes you did not start. Measured peak use is 0.13 GB for a model run and 0.18 GB for in-process replay (section 6.1), so 0.1 per process (about 4.9 GB) is ample.
- **CPU.** The machine is shared. Cap threads: `run_model_script` sets 4 by default; in-process code calls `torch.set_num_threads(4)`. At most 32 CPU threads per agent in total (e.g. 8 worker processes x 4 threads), and at most 4 concurrent model runs per agent.

### 6.1 Measured model cost

One reduced-budget `FIG2_BASE` run (seed 100; `--n_trials 200 --phase1_epochs 20 --max_episodes 200 --checkpoint_every 200`; GPU 0 under `limit_gpu(0.4)`; default 64 threads; machine load about 140-150), timed with `scripts/time_model.py` on 2026-11-28 (`runs/core-model-timing/seed100_t200_e20_ep200/`):

| Part | Measured (s) | Scales with | Full `FIG2_BASE` (s) |
|---|---|---|---|
| Phase-1 data generation (100 steps per trial) | 30.5 | `n_trials` (x5) | 153 |
| Phase-1 training | 7.3 | `n_trials x phase1_epochs` (x25) | 183 |
| RL episodes | 49.5 | `max_episodes` (x5) | 248 |
| Interleave data generation | 64.2 | `n_trials` (x5) | 321 |
| Interleave training | 6.7 | `n_trials` (x5) | 34 |
| Fixed: seven probes (four of 50,000 steps, `before`/`after` random walks at about 480 steps/s, `replay_c1_pred` at about 620 steps/s, 50-episode goal-conditioned probe 200 s), figures, place-cell reports | 655 | nothing (set in the script) | 655 |
| **Total** | **813 (13.6 min)** | | **about 1,590 (27 min)** |

- Peak GPU memory 0.134 GB. Exit code 0. Phase-1 loss 0.094 to 0.011 in 20 epochs.
- Disk per run: 438 MB unpruned (seven activation files of about 70 MB each, 55 MB of checkpoints). Keeping only the replay pair and `phase1_final.pt` plus `phase2_ep_<max>.pt` leaves about 175 MB.
- In-process (`core.model`): `frozen_replay` of 50,000 steps takes 5.7 s on CPU or 8.8 s on GPU; 16 trajectories x 5,000 steps batched takes 1.1 s on GPU; `spikes_from_h` on 50,000 x 266 units takes 0.8 s.
- The extrapolation assumes linear scaling and the same machine load; the thread cap (now the launcher default) was not active in this run, so these are upper bounds if load stays similar. The shared base cohort (20 seeds) is about 9 h of run time, about 2.5 h wall at four concurrent runs, and about 3.5 GB pruned — **not started** (section 10).

## 7. Pre-registered analysis plan rule

1. All development uses dev sessions and simulations only. Test sessions are not loaded, not even for unit counts or plots, until step 3.
2. Before the first test run, the agent fills the analysis-plan section of its spec on its branch: the exact statistic, direction, SESOI, sessions (by `primary_sessions("test")`), unit filter, hyperparameters fixed from dev, matching rules, exclusion rules, the decision rule, and the code entry point plus its commit. It commits this as `Lock analysis plan: <word>` and reports the commit hash at the checkpoint.
3. After the user approves, the agent runs the test analysis once with `spec_commit` set to that hash. Any later change is a deviation: it is listed in the spec's "Deviations" section and in `results.json`, and the originally planned result is still reported.
4. The same rule applies to simulation statistics: lock the statistic before running the seed cohort that produces the reported number (pilot seeds 100-104 may be used freely for development and are never reported).

Every locked-four spec uses these required sections: **Claim**, **Offline / real-data arm**, **Simulation arm** (including VTA write-in mapping), **Controls / nulls**, **Primary outcomes**, plus deliverables/milestones/deviations as needed.

## 8. Checkpoints

Every spec ends with ordered milestones. At each one marked **[checkpoint]**, the agent stops, writes a short note in `hypotheses/<word>/CHECKPOINTS.md` (what was done, key numbers, plots under `runs/<word>/`, open questions, `CORE_REQUESTS.md` changes) and reports to the coordinator. It continues only after the user or coordinator approves. The analysis-plan lock is always a checkpoint.

## 9. Ownership boundaries between agents

| Agent | Owns | Must not build |
|---|---|---|
| `covariance` | Residual correlation of place-field ensemble pairs (partial overlap; aligned pairs separated, less-aligned merged); optional lead/lag (N7); rate-matched bidirectional write-in | Single-unit coupling |
| `coupling` | Single-cell hit success; population and pairwise coupling; matched cell sets; specificity and spillover among successful hits (N6) | Ensemble covariance |
| `rarity` | Graded spontaneous-occupancy learnability (units or groups); whole-population tracking; secondary synthetic `adapt_bound` fail | Prediction/LDS methods; peer invent-bound hyp |
| `behavior-linked` | Speed-control behavioral arm; separate neural / behavioral / occupancy outcomes; folded state-dependent (`context`) targets and manifolds | Transitions / natural-order; standalone peer `context` |

**Methods only (not an agent peer):** causal LDS vs static next-bin prediction — see [`archive/prediction.md`](archive/prediction.md). May be shared Aim 1 infrastructure later; do not launch as a fifth science agent under this lock.

## 10. Pre-launch items (coordinator, before agents start)

1. Done: simulation dependencies installed into `.venv` with `--no-deps` (`ratinabox==1.15.3`, `tqdm==4.67.1`, `pyarrow==22.0.0`, `shapely==2.1.2`); `matplotlib` 3.10.7 and `scikit-learn` 1.7.2 are reused from `/opt/venvs/main`. Pinned in `requirements.txt`.
2. Done: shared helpers in `core/`: `core.model` (launcher, classes, loaders, `frozen_replay`), `core.noise` (`spikes_from_h`, `dev_rate_pool`), `core.units` (duplicate audit), `core.results` (validator and writer), all tested. A test checks that `frozen_replay` from the saved checkpoints reproduces the model's own `replay_c1_pred` and `replay_c1_postrl` activations.
3. Open: the shared base cohort (`FIG2_BASE`, seeds 0-19) is **not** trained yet. **Do not start** until the user explicitly approves.
4. Create the four branches only when each agent starts (not before).
5. Done (this revision): specs remapped to the locked four; demoted peers archived.

## 11. Run order (simulation)

1. **`covariance` runs first in simulation.** Its feasibility gate (criterion fires often enough; residual signal repeatable above shuffle) and write-in pilot come before the other three start sim work.
2. The other three (`coupling`, `rarity`, `behavior-linked`) follow after the covariance sim pilot checkpoint, in an order the coordinator sets. Branches are created and the 20-seed cohort started only on explicit user approval (section 10, item 3).
