# Shared protocol for the five hypothesis agents

Specs: [`prediction`](prediction.md), [`transitions`](transitions.md), [`covariance`](covariance.md), [`coupling`](coupling.md), [`context`](context.md). Selection rationale: `docs/hypothesis-selection-v2.md`. Data facts: `docs/data-notes.md`.

Status: **draft for user review.** No hypothesis code exists yet. Agents start only after the user approves the specs and the pre-launch items in section 10.

## 1. Branches and file ownership

- One branch per hypothesis, `hyp/<word>`, created from `main` by that agent. Agents never push to `main` or to another agent's branch. The coordinator merges to `main` after the user signs off a checkpoint.
- An agent writes only under `hypotheses/<word>/` (code, configs, its `CORE_REQUESTS.md`, its notes) and `runs/<word>/` (outputs; gitignored). The one exception is its own spec, `docs/specs/<word>.md`, where it fills in the analysis plan (section 7) and the "Deviations" section.
- No edits to `core/`, `tests/` (except new tests under `hypotheses/<word>/tests/`), `external/`, other `hypotheses/*`, other specs, or `README.md`.
- `external/spatial_predictive_RL` (commit `64fd0b7`) is read-only. Run its scripts as subprocesses (section 6) or copy the few classes needed into `hypotheses/<word>/sim/`, with a header naming the source file and commit. Never edit the clone.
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

The coordinator reads all five files at every checkpoint, implements accepted requests on `main` with tests, and agents then merge `main` into their branch. Agents must not depend on another agent's prototype.

## 3. Shared data rules

**Session split (`core.splits`, version `split-v1`).** Sessions are stratified by animal and by family (A-B-A' vs other), ranked by `sha256("hypo-split-v1:<name>")`, and the first `round(0.25 n)` of each stratum go to test. The split is frozen by a test (`tests/test_splits.py`). All five hypotheses use it.

- **Primary sessions** = `primary_sessions(split)`: room order A, B, A' (`a`) with every epoch at least 10 min. Dev: 45 sessions (animals 1120, 1130, 1140, 1150, 1170, 7394). Test: 17 sessions (1120 x7, 1140 x1, 1150 x2, 1170 x6, 7394 x1):
  `1120_06062024_2rooms, 1120_08052024_2rooms, 1120_10062024_2rooms, 1120_11062024_2rooms, 1120_21042024_2rooms, 1120_23052024_2rooms, 1120_23072024_2rooms, 1140_09092024_2rooms, 1150_09102024_2rooms, 1150_27102024_2rooms, 1170_02032025_2rooms_s1, 1170_03032025_2rooms_s1, 1170_12032025_2rooms_s1, 1170_16022025_2rooms_s1, 1170_20012025_2rooms_4hs, 1170_23032025_2rooms_s1, 7394_18072024_2roomsB`.
- **Other sessions** (morph, 3-room, A-B only) keep the same dev/test label. Dev: `1130_25092024_morph` (A-mA-a), `1150_12112024/18112024/28112024_3rooms` (A-B-mA-b), `1150_10112024_3rooms` (A-B-C), `1170_22012025_2rooms_4hs` (A-B). Test: `1130_23092024_morph` (A-mA), `1150_14112024_3rooms` (A-B-mA-b). Only `context` uses them (graded-context check).
- **Excluded from primary** for a short A' epoch (under 10 min): `1120_07072024_2rooms`, `1170_23012025_2rooms_4hs`, `7394_03072024_2rooms` (all dev). They may be used for development only.
- **What "test" means.** Models are session-specific (units differ), so a test session's model is still fit on that session's own training folds. "Test" means: every design choice (hyperparameters, latent dimension, window, thresholds, matching calipers, the statistic itself) is fixed on dev sessions, and test sessions are run once, after the analysis plan is committed (section 7).

**Within-session time folds.** `within_epoch_folds(timestamps, epochs, n_folds=5, gap_s=1.0)`: fold k tests on the k-th fifth of every room epoch and trains on in-epoch bins more than 1 s away, so each fold covers A, B and A' equally. Use these folds for every within-session fit. Bins between epochs (room NaN) are in no fold.

**Unit selection (`UnitRule`, version `units-v1`).** Region in {MEC, SUB, LEC, PARA} (VI, TEa, NC excluded); `BClabel != NON-SOMA` (unlabeled units, which are all units in 7 sessions, are kept); session rate `fr >= 0.1` Hz; at least 0.05 Hz in every epoch analysed (pass `spike_times` and `epochs` to `select_units`). A primary session needs at least 20 selected units (all 62 pass today). A hypothesis may restrict further (e.g. GOOD only, one region) but must state it in its spec and report `unit_filter` in results.

**Causal binning.** Use `Session.binned_counts()` (raw 50 ms `spike_count_bin`) or `Session.spike_times()`. Never use `dataset.csv`, `spike_count_rect`, `spike_rate` or `Session.centered_counts()` as model input or target: they include 125 ms of future spikes. Any smoothing must be causal (a one-sided kernel ending at the current bin). Behavioral covariates (X, Y, V, HD from `postions_dataset.csv`) at bin t are allowed as inputs at t. Rows with `valid == False` are dropped from targets but kept as spike history. Per-unit tuning metrics in `clusters_dataset.csv` (SI, Gridness, ...) were computed on whole sessions with centered bins; use them only for descriptive matching, never as model inputs, and say so.

**Duplicate units.** Kilosort can split one neuron into two templates, which fakes zero-lag covariance, coupling and spillover. Until a shared audit exists in `core/` (pre-launch item 2), every agent applies the same interim rule: two selected units with `|depth difference| <= 40` um (depth is in 20 um channel steps) whose spike-time cross-correlogram within +-1 ms exceeds 5 times its mean over 20-50 ms lags (both sides) are a duplicate pair; keep the unit with more spikes. Spike times have 30 kHz resolution. Report the number of pairs removed.

**Region.** Results pool all hippocampal-formation regions by default and also report per region (MEC sessions come from 1120 and 1150; SUB from 1130/1140/1150/1170/7394; LEC from 1170; PARA from 1130). Region and animal are confounded, so per-region results are descriptive.

## 4. Statistics conventions

- **Unit of analysis.** Real data: the session (one number per session per arm). Simulation: the network seed, paired across conditions (same seed means identical pre-RL network, environment and replay trajectory).
- **Primary estimate.** Real data: animal-weighted mean (average sessions within animal, then average animals). CI: 95% hierarchical bootstrap (resample animals, then sessions within animal; 10,000 resamples; seed 0). p-value: one-sided sign-flip permutation test on session-level effects (10,000 permutations; seed 0). Also report the session-level median and the number of animals whose mean has the predicted sign. Simulation: mean of seed-level paired differences, 95% bootstrap CI over seeds, one-sided sign-flip test over seeds.
- **Decision rule.** Each spec pre-registers a direction and a smallest effect size of interest (SESOI). `supported`: one-sided p < 0.05 and point estimate >= SESOI. `falsified`: the 90% CI lies entirely below SESOI (equivalence), or p < 0.05 in the opposite direction. Otherwise `inconclusive`. Secondary arms use the same rule; multiple secondary statistics are Holm-corrected within a hypothesis.
- **Sample size.** Real data: all primary sessions in the split; no optional stopping. Simulation: 20 seeds (0-19); if `inconclusive`, at most one pre-registered extension to 50 seeds (0-49). Seeds that fail the model's quality gate (5.0-bit threshold from `results/aggregate/cohorts.json` in the clone) are recorded as failed, never renumbered or silently replaced.

## 5. Run ids, seeds and outputs

- Create runs with `core.start_run("<word>", seed=..., run_id=...)`; outputs go to `runs/<word>/<run-id>/`.
- **Run id:** `<arm>-<kind>-<split>-<YYYYMMDD-HHMM>`, where arm is `primary` or the secondary id (`n4`, `n6`, `n7`, `n8`), kind is `data` or `sim`, split is `dev`, `test` or `sim`. Example: `n8-sim-sim-20261205-1410`, `primary-data-test-20261220-0900`. A run id containing `-test-` must reference the committed analysis plan (section 7).
- **Seeds.** Data analyses use seed 0 for every random step (bootstrap, permutation, k-means and FA initialisation, unit halves); repeat with seeds 1-4 only as a reported robustness check. Model networks use seeds 0-19 (or 0-49), passed as the model's `--seed`. Noise replicates on model activity use `seed = 1000 * network_seed + replicate`.
- **Disk.** `/home` has about 160 GB free (95% used). Each agent keeps `runs/<word>/` under 20 GB, prunes model runs with the clone's `code/runs/prune_run.py` (keep the replay pair and checkpoints it needs), and checks `core.disk.require_free_space` before large writes.

### Standard `results.json`

Every analysis run that produces a hypothesis-level number writes `runs/<word>/<run-id>/results.json` (one object; additional files are free-form). Required fields:

```json
{
  "schema_version": "results-v1",
  "hypothesis": "prediction",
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
    "name": "delta_bits_per_spike_lds_minus_static",
    "units": "bits/spike",
    "direction": "greater",
    "estimate": 0.0, "ci95": [0.0, 0.0], "ci90": [0.0, 0.0], "p_one_sided": 1.0,
    "sesoi": 0.01,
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

`per_session.csv` (or `per_seed.csv` for simulations) is long format with columns `hypothesis, arm, split, session, animal, region, epoch_pair, n_units, metric, value, control_value`; use `region = "pooled"` and `epoch_pair = "all"` where they do not apply. Exploratory runs on dev data use `"decision": "exploratory"` and `"spec_commit": null`. These two files are what the cross-hypothesis comparison reads; nothing else is required to be comparable.

## 6. Shared simulation conventions

- **Model runs.** Base arguments are `FIG2_BASE` from `external/spatial_predictive_RL/code/runs/run_fig23_extra_seeds.py` (`--n_trials 1000 --timesteps 100 --phase1_epochs 100 --max_episodes 1000 --max_steps 20 --n_cycles 1 --interleave_epochs 20 --interleave_lr 1e-4 --fixed_goal --rnn_rl_lr 5e-5 --pred_loss_weight 0.3 --replay_cycle 1 --reward_x 0.3 --reward_y 0.3 --no_show`). Each spec lists only what it changes. With `--n_cycles 1 --replay_cycle 1`, the frozen-replay pair (`replay_c1_pred` from post-phase-1 weights, `replay_c1_postrl` from post-RL weights) differs only through RL updates to the RNN, because interleaved predictive training happens after the replay. So `--rnn_rl_lr 0` gives bit-identical replay activity: an exact null that every sim arm must reproduce as a sanity check.
- **Determinism.** The scripts re-seed before phase 1, so one `--seed` gives the same object layout, pre-RL network and replay trajectory in every condition. Conditions are paired by seed.
- **Launching.** The scripts parse arguments and train at import and do not cap GPU memory. Launch each as a subprocess with `CUDA_VISIBLE_DEVICES=<assigned GPU>` through a small launcher that calls `core.seed.limit_gpu(0, fraction)` and then `runpy.run_path(script, run_name="__main__")` with `sys.argv` set, and `--output_dir runs/<word>/<run-id>/model --run_name seed<k>`.
- **Noise-added activity ("spikes from h").** Model step = one 50 ms bin. For unit i, scale `h_i` so its mean rate equals a rate drawn (seeded) from the dev-session HF unit rate distribution, then `counts ~ Poisson(g_t * rate_i(t) * 0.05)`, with shared gain `g_t = exp(sigma_g * z_t - sigma_g^2 / 2)` and `z_t` a unit-variance AR(1) with time constant 20 steps. Default `sigma_g = 0.2`; `sigma_g = 0` is the independent-noise case. Units silent on the whole trajectory are dropped. All five hypotheses use this recipe so model effect sizes are comparable.
- **GPU.** One GPU per agent, total memory cap 0.4 of that GPU summed over the agent's concurrent processes (e.g. four processes at 0.1). Proposed assignment: GPU 0 for `prediction`, `covariance`, `coupling`; GPU 1 for `transitions`, `context`. Another user's jobs share both GPUs; never touch processes you did not start. The 512-unit RNN is small; the simulators are mostly CPU-bound (RatInABox observations), so expect well under 2 GB of GPU memory per process.
- **CPU.** At most 16 concurrent worker processes per agent (128 cores shared by five agents and another user).

## 7. Pre-registered analysis plan rule

1. All development uses dev sessions and simulations only. Test sessions are not loaded, not even for unit counts or plots, until step 3.
2. Before the first test run, the agent fills section 7 ("Analysis plan") of its spec on its branch: the exact statistic, direction, SESOI, sessions (by `primary_sessions("test")`), unit filter, hyperparameters fixed from dev, matching rules, exclusion rules, the decision rule, and the code entry point plus its commit. It commits this as `Lock analysis plan: <word>` and reports the commit hash at the checkpoint.
3. After the user approves, the agent runs the test analysis once with `spec_commit` set to that hash. Any later change is a deviation: it is listed in the spec's "Deviations" section and in `results.json`, and the originally planned result is still reported.
4. The same rule applies to simulation statistics: lock the statistic before running the seed cohort that produces the reported number (pilot seeds 100-104 may be used freely for development and are never reported).

Every spec uses the same sections: 1 Hypothesis, 2 Model-simulation arm, 3 Real-data arm, 4 Primary statistic and falsification, 5 Confounds, 6 Deliverables and compute, 7 Analysis plan (locked before test), 8 Milestones, 9 Interfaces and ownership, 10 Deviations.

## 8. Checkpoints

Every spec ends with ordered milestones. At each one marked **[checkpoint]**, the agent stops, writes a short note in `hypotheses/<word>/CHECKPOINTS.md` (what was done, key numbers, plots under `runs/<word>/`, open questions, `CORE_REQUESTS.md` changes) and reports to the coordinator. It continues only after the user or coordinator approves. The analysis-plan lock is always a checkpoint.

## 9. Ownership boundaries between agents

| Agent | Owns | Must not build |
|---|---|---|
| `prediction` | Causal LDS vs static latent model; next-state map change (N8) in data (A vs B vs A') and model (pre/post-RL) | Discrete state catalogue; closed-loop design |
| `transitions` | Discrete state catalogue, direction asymmetry, goal x direction in the model (N4) | Its own LDS comparison (uses simple per-session clustering) |
| `covariance` | Two-ensemble residual covariance and lead/lag (N7), window and sorting-noise stability | Single-unit coupling |
| `coupling` | Population and pairwise coupling, matched cell sets, model controllability and spillover (N6) | Ensemble covariance |
| `context` | Per-room manifolds, alignment, two-arena model training, target-pattern input learner | Transition or covariance analyses |

## 10. Pre-launch items (coordinator, before agents start)

1. Install the simulation dependencies into `.venv` (missing today: `ratinabox==1.15.3`, `tqdm`, `matplotlib`, `scikit-learn`, `pyarrow`, `shapely`), pinned per the clone's `code/requirements.txt`, and add them to `requirements.txt`.
2. Decide which shared helpers go into `core/` before launch (recommended in the decision list reported with these specs): model class loader and frozen replay, the noise recipe above, the duplicate-unit audit, a results.json validator.
3. Create the five branches only when each agent starts.
