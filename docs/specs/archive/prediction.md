> **DEPRECATED as peer science (2026-12-07).** Not one of the LOCKED FOUR (`covariance`, `coupling`, `sparse`, `behavior-linked`). Kept for history only.
> Demoted to Aim 1 / methods only (causal LDS vs static). Not a peer science chapter. See `docs/hypothesis-direction-revision.md`.

# Spec: `prediction` (H8, secondary arm N8)

Status: draft for user review. Shared rules: [README](README.md). Branch `hyp/prediction`; code `hypotheses/prediction/`; outputs `runs/prediction/`.

## 1. Hypothesis

**Primary (H8).** In MEC/SUB/LEC/PARA population activity during free foraging, a causal linear dynamical model (LDS) predicts held-out spike counts 50 ms ahead better than a static latent model given the same spike history through its best causal filter, the same latent dimension budget, the same readout and the same causal behavioral covariates. The gain is in future-spike likelihood beyond behavior, not only in position decoding.

**Secondary (N8).** The next-state map (the transition operator of the latent dynamics) depends on behavioral context within one arena: the same current state is followed by different next states while the animal runs than while it is slow, more than between two time-separated samples of the same state. In the model, RL training changes the next-state map at matched current state, in proportion to `rnn_rl_lr`.

### Novelty and prior work (H8)

- **Already shown (motor cortex, macaques).** Degenhart et al. 2020 (*Nat Biomed Eng* 4:672-685, doi:10.1038/s41551-020-0542-9): a 10-dimensional factor-analysis latent state of binned threshold-crossing counts, re-aligned across days (Procrustes) and passed to a fixed Kalman decoder, recovers BCI control after imposed baseline shifts, electrode/unit dropout and tuning changes. Gallego et al. 2020 (*Nat Neurosci* 23:260-270, doi:10.1038/s41593-019-0555-4): in PMd, M1 and S1 during reaching, CCA-aligned low-dimensional latent trajectories stay stable for up to about two years despite neuron turnover, and support a fixed decoder. So: aligned latents support stable decoding, and low-dimensional latent dynamics are stable over time in motor cortex. Both are about stability and alignment of latents across days, with the latent used to decode behavior; neither tests whether a fitted transition operator predicts next-bin spikes better than a static latent. The dynamical-vs-static latent comparison is itself standard in motor cortex (novelty risk "high" in `docs/hypothesis-selection-v2.md`).
- **What H8 tests that they do not.** Whether a dynamical model's transition (`A`) predicts held-out next-bin spikes (50 ms ahead) better than a static latent with matched causal filtering, in hippocampal formation (MEC/SUB/LEC/PARA) during free foraging, with behavior covariates held equal and a behavior-only baseline. Within session; H8 makes no claim about cross-day stability or alignment.
- **Open design question (analysis unchanged; flagged for the user).** As specified (section 3), the LDS differs from the static comparator in more than `A`: it also uses the Kalman filter (an optimal, model-based filter) instead of a fixed exponential kernel, and forecasts with `A^k` instead of persistence. A gain therefore shows that the LDS bundle beats the static bundle, not by itself that `A` carries the gain. A third arm, the same LDS with `A` fixed to the identity (or a scaled identity), would isolate `A`. Not added; needs the user's decision.

## 2. Model-simulation arm

Uses `external/spatial_predictive_RL/code/model/ratinabox_v11.py` unmodified, with `FIG2_BASE` (README section 6).

- **Cohort.** Seeds 0-19 x `--rnn_rl_lr` in {0, 2e-6, 5e-5, 2e-4} (80 runs). Everything else is `FIG2_BASE`. Keep `replay_c1_pred` and `replay_c1_postrl` activations, behavior files and checkpoints; prune the rest.
- **Activity.** The 50,000-step frozen replay through pre-RL (`replay_c1_pred`) and post-RL (`replay_c1_postrl`) weights, on the identical (observation, action) trajectory. Convert to counts with the shared noise recipe (`sigma_g = 0.2`), using the same noise seed for pre and post so that differences come from weights only. Train segment: steps 0-39,899; gap 100 steps; test segment: steps 40,000-49,999.
- **H8 positive control.** On pre-RL noisy activity, the same LDS-vs-static comparison as in the data (section 3). The RNN has recurrence and a slow trace, so the LDS should win; this gives the expected sign and an effect-size scale in bits/spike.
- **N8 test.** Fit the LDS on the pre-RL train segment. On the test segment, compute for pre-RL and post-RL activity the held-out log-likelihood gain from refitting the dynamics (`A`, `Q`) with emissions refit freely, against a model whose dynamics are fixed to the pre-RL fit and only emissions are refit (section 4). The N8 sim statistic is `G_post - G_pre`.
- **Null and controls.** `rnn_rl_lr = 0`: post-RL replay is bit-identical to pre-RL, so `G_post - G_pre` must be exactly 0 (sanity check; any nonzero value is a pipeline bug). Dose-response across the four learning rates is the positive control. A noise-only control: two independent noise draws on pre-RL activity give the null spread of `G`.
- **Extension needed.** None to the model. Uses `core.model` (launcher, replay loaders, `frozen_replay`) and `core.noise`.

## 3. Real-data arm

- **Sessions.** `primary_sessions("dev")` (45) for development; `primary_sessions("test")` (17) once, after the plan lock.
- **Units.** Default `UnitRule` with per-epoch rates on A, B, A'; duplicate pairs removed with `core.units`. Pooled regions; per-region results secondary.
- **Binning.** `Session.binned_counts()` 50 ms; model input `y_t = sqrt(counts_t)`, z-scored per unit with training-fold statistics. Causal behavior at t: room-specific 5x5 B-spline basis over valid X, Y; `log(1 + V)`; `cos HD`, `sin HD`; epoch indicator.
- **Models** (fit per session, per fold, on `within_epoch_folds(n_folds=5, gap_s=1.0)` training bins):
  - Dynamic: Gaussian LDS on `y`, EM initialised from FA (seed 0), causal Kalman filter gives `x_{t|t}`; forecast `x_{t+k|t} = A^k x_{t|t}`.
  - Static: FA on causally filtered `y` (exponential kernel, time constant `tau`) gives `z_t`; forecast `z_{t+k|t} = z_t`.
  - Shared readout: per-unit Poisson GLM, `log rate_{i,t+k} = w_i . latent_forecast + v_i . behavior_t + b_i`, ridge on `w, v` (penalty chosen on dev). Behavior-only GLM (no latent) is the baseline for bits/spike.
  - Hyperparameters chosen on dev sessions only, separately per model to be fair: latent dimension `d` in {2, 4, 8, 16, 32}, `tau` in {50, 100, 200, 400, 800} ms, ridge penalty. Then fixed.
- **Metrics** (`core.metrics`): `bits_per_spike(counts, rate, baseline_rate)` against the behavior-only GLM on test-fold bins with `valid == True`; `pseudo_r2`; horizons `k` = 1 (primary), 2, 4, 8 bins. Position decoding (secondary, engineering only): causal ridge decoder from `x_{t|t}` vs `z_t` to X, Y per room, `position_error` (median cm).
- **N8 data.** Per session and epoch, states as in `context` (running = speed at or above the epoch's 60th percentile, slow = at or below the 40th, segments of at least 1 s; the LDS is fit on concatenated segments with the filter reset at each segment start). Source: the running bins of a random half of the `within_epoch_folds` (half R1, seed 0); fit the LDS there. Targets: the slow bins (all folds) and the running bins of the other fold half (R2, time-separated from R1). On each target `e`, fit two models on `e`'s training folds and score on `e`'s test folds: (i) dynamics fixed to the source's `A, Q`, emissions `C, R` refit; (ii) everything refit. `G_e` = held-out log-likelihood gain of (ii) over (i), per spike. Behavior matching: before fitting, resample the slow and R2 bins (seed 0) to the R1 joint distribution of position (8 x 8 bins) and heading (8 sectors), with equal bin counts. Speed is the state variable, so it is not matched. Per-epoch results are replicates (A, B and A' epochs analysed separately; the arena contrast is not used). Robustness (secondary): the v2 unit-split nearest-neighbor version (state from a random half of units, next-step error scored on the other half, slow and R2 bins matched one-to-one on state within 0.25 SD, position and heading).
- **Train/test.** By time within session (folds above); by session for confirmation (dev vs test).

## 4. Primary statistic and falsification

- **H8 primary.** Per session: `delta_bps = bps(LDS) - bps(static)` at k = 1, averaged over folds. Aggregate per README section 4. Direction: greater. SESOI: 0.01 bits/spike.
- **Expected effect (prior guess, revise at M2 on dev).** 0.01-0.03 bits/spike at 50 ms, a larger relative gain at 200-400 ms; latent models of hippocampal-formation populations usually add on the order of 0.05-0.3 bits/spike over behavior, so the dynamics gain is expected to be a modest fraction of that.
- **H8 falsified** if the 90% CI of `delta_bps` lies below 0.01, or is significantly negative: the static filter captures everything a linear dynamics model can use at this timescale.
- **N8 primary.** `delta_G = G_slow - G_R2` per session (bits/spike; mean over epochs). Direction: greater. SESOI: 0.002 bits/spike (provisional; set from the M3 sim scale and the M4 dev noise floor before the lock). Falsified by the README equivalence rule: the slow state needs no more change in dynamics than a time-separated sample of the running state does, given emissions are free to change.
- **N8 sim.** `G_post - G_pre` over seeds at `rnn_rl_lr = 5e-5`, direction greater; plus Spearman correlation between `rnn_rl_lr` and `G_post - G_pre` over all 80 runs (expected positive). Exact zero at `rnn_rl_lr = 0` is required.

## 5. Confounds and controls

| Confound | Control |
|---|---|
| Causal leakage from centered bins | Raw 50 ms bins only; causal filters; covariates at t predict t+k |
| Behavior explains the gain | Both models get identical causal behavior covariates; bits/spike is measured against the behavior-only GLM |
| Unequal capacity or tuning | `d`, `tau`, ridge chosen per model on dev; report the full `d` curve |
| Duplicate templates | `core.units` audit |
| Errors in variables (noisy state conditioning) | N8 uses nested held-out likelihood, not regression on an estimated state; unit-split version as robustness |
| State-dependent gain or emission changes inflate error | Emissions refit in both nested models, so only the dynamics term is tested |
| Drift over time | Running and slow bins are interleaved in time; the R2 control is time-separated from the source like the slow bins are |
| Unequal behavior across states | Position and heading resampling to the source distribution; equal bin counts |
| Fold leakage | 1 s gaps around test blocks |

## 6. Deliverables and compute

- `runs/prediction/<run-id>/results.json` and `per_session.csv` (or `per_seed.csv`) for: H8 primary (dev exploratory, test), N8 data, H8 sim positive control, N8 sim.
- Figures: `delta_bps` per session by animal and region; bits/spike vs horizon; vs `d`; N8 `G_slow` vs `G_R2`; sim dose-response.
- Code: LDS (EM, Kalman filter), static FA plus filter, GLM readout, behavior basis, N8 nested fit, sim loader and noise, with unit tests on synthetic data (an LDS with known `A` must be recovered; a static process must give `delta_bps` near 0).
- **Compute (estimates; measured at M1).** Real data CPU only: about 10-30 CPU-hours for the dev sweep, under 3 h wall on 16 workers; test run under 1 h. Sim (measured, README section 6.1): about 27 min per full `FIG2_BASE` run and 0.13 GB peak GPU memory, so 80 runs is about 36 h of run time, about 9 h wall at four concurrent runs on GPU 0 (0.1 memory fraction each, 4 CPU threads each). In-process replay and noise are seconds per network. Disk: about 175 MB per pruned run, about 14 GB for the cohort; prune as each run finishes (about 440 MB before pruning).

## 7. Analysis plan (locked before test)

Not locked. Fill in at M4 per README section 7: final `d`, `tau`, ridge, horizons, exact N8 matching and SESOI, code entry point and commit.

## 8. Milestones

1. **Setup.** Branch, launcher, data loading for one dev session, unit selection, folds, behavior-only GLM. One full `FIG2_BASE` run (seed 100) to confirm the measured 27 min under current load; confirm `rnn_rl_lr = 0` replay is bit-identical. **[checkpoint]**: runtime per seed, bits/spike of behavior-only GLM, GPU memory actually used.
2. **H8 on dev.** Synthetic-data tests pass. Sweep `d`, `tau`, ridge on dev sessions; LDS vs static on all dev sessions (exploratory). H8 sim positive control on pilot seeds 100-104. **[checkpoint]**: dev effect size, chosen hyperparameters, proposed SESOI.
3. **N8 sim.** Lock the sim statistic, then run seeds 0-19 x four learning rates. **[checkpoint]**: dose-response, null exactness.
4. **N8 on dev, then lock.** N8 data on dev sessions with matching diagnostics (coverage, bins kept). Write section 7. **[checkpoint: analysis-plan lock]**
5. **Test.** One run on `primary_sessions("test")`, H8 and N8. `results.json`. **[checkpoint]**: final report in `hypotheses/prediction/CHECKPOINTS.md`.

## 9. Interfaces and ownership

- **Uses from `core/`:** `core.start_run`, `RunLogger`; `core.data.Session` (`binned_counts`, `spike_times`, `positions`, `unit_table`, `config`); `core.splits` (`primary_sessions`, `session_meta`, `within_epoch_folds`, `epoch_masks`, `select_units`, `UnitRule`, `SPLIT_VERSION`, `UNIT_RULE_VERSION`); `core.metrics` (`bits_per_spike`, `poisson_loglik`, `pseudo_r2`, `position_error`, `r2_score`); `core.seed.limit_gpu`, `seed_everything`; `core.disk.require_free_space`.
- **May add:** anything under `hypotheses/prediction/` (e.g. `lds.py`, `static.py`, `glm.py`, `behavior.py`, `n8.py`, `sim/launch.py`, `sim/replay.py`, `run_h8.py`, `run_n8.py`, `tests/`, `CORE_REQUESTS.md`, `CHECKPOINTS.md`) and `runs/prediction/`.
- **Provides to others (after merge to main only):** the LDS latents can later replace `transitions`' clustering state space; any such reuse goes through a `CORE_REQUESTS.md` entry, not a cross-branch import.
- **Results:** standard `results.json` with arms `primary` (H8) and `n8`, kinds `data` and `sim`.

## 10. Deviations

None yet.
