> **DEPRECATED as peer science (2026-12-07).** Not one of the LOCKED FOUR (`covariance`, `coupling`, `sparse`, `behavior-linked`). Kept for history only.
> Folded into peer hyp `behavior-linked` (state-dependent arm alongside `speed_control`). Active spec: `../behavior-linked.md`. See `docs/hypothesis-direction-revision.md`.

# Spec: `context` (N1)

Status: draft for user review. Shared rules: [README](README.md). Branch `hyp/context`; code `hypotheses/context/`; outputs `runs/context/`. Replaces `goalshift` (H2, now first alternate). Single arena throughout: the context is a behavioral state, not a room.

## 1. Hypothesis

**N1.** How learnable a fixed target population pattern is depends on its alignment with the neural manifold of the current behavioral context, not with a manifold pooled over contexts. A target that lies within the running-state manifold but outside the slow-state manifold is easier to produce while the animal runs than while it is slow. The decisive test (the same target trained in both states, counterbalanced, at matched spontaneous hit rates) needs a closed-loop experiment. Testable now:

- **Model (decisive for the mechanism).** In a network trained to reach a goal, the free-minus-goal-directed difference in a target's alignment predicts the difference in how easily an input learner can produce it. Contexts: free exploration vs goal-directed episodes toward the training goal (reward-linked behavior).
- **Data (prerequisite and design).** Within one arena, the running-state and slow-state manifolds differ beyond what sampling and time separation produce, and each session offers candidate targets whose alignment differs between the two states, is stable across epochs, and has matched spontaneous hit rates.

No secondary arm. The v1 alternate H1 (manifold constrains learning) is absorbed here.

## 2. Model-simulation arm

- **Networks.** The shared `FIG2_BASE` cohort (README section 6), seeds 0-19, unmodified `ratinabox_v11.py`; no training specific to this spec. If the cohort is not available when needed, the same 20 runs (about 27 min each) are shared with `covariance` and `coupling`, not private to `context`. Weights: `phase2_final.pt` (RNN and controller; the goal is fixed at (0.3, 0.3) by `--fixed_goal`).
- **Contexts.**
    - Free exploration (`S_free`): the recorded random-walk replay trajectory (`replay_c1_*`, 50,000 steps of observation and heading, via `core.model.load_replay_trajectory`) replayed through the final weights with `core.model.frozen_replay`.
    - Goal-directed (`S_goal`): episodes toward the training goal under the trained controller. The model's goal-conditioned probe records behavior and hidden states but not observations, so `hypotheses/context/sim/goal_probe.py` is a copy of its environment, observation and `run_goal_conditioned_probe` code (header naming the source file and commit `64fd0b7`) that also saves observation, heading and episode boundaries, including the 10 warm-up steps. Same settings as the script (50 episodes, 50,000 steps, temperature 0.3, reset at the goal). The hidden states are then recomputed offline with `frozen_replay`, state reset at every episode start.
    - Reward and goal do not enter the RNN (only the controller); the contexts differ through the state distribution the agent visits (occupancy, heading persistence), which is the point of the contrast.
- **Port checks (milestone 1).** (i) Regenerated observations along the recorded `replay_c1_pred` x, y, heading reproduce the recorded observations (confirms the seeded object layout and sensor copy); (ii) offline replay of the new goal trajectories reproduces the script's own `goal_conditioned` activations for the same seed within 1e-4.
- **Matching.** Resample both states to equal step counts per (position bin x heading) cell (8 x 8 position bins over the arena, 8 headings; seed 0) and report coverage per state. The target set and statistic below are computed on matched data only.
- **Activity.** README noise recipe (`sigma_g = 0.2`; same noise seed in both states). Train segment: first 80% of steps (free) or of episodes (goal); the last 20% is held out for alignment and for the learner's evaluation.
- **Manifolds.** Per state: subtract the state's mean, FA with d chosen by held-out likelihood (cap 20). Pooled: FA on both states after per-state mean removal.
- **Targets and alignment.** Readout directions `w` (unit-norm in unit space): 50 from the free manifold, 50 from the goal manifold, 50 random. `align_X(w)` = variance of held-out state-X activity along `w` divided by the maximum variance along any direction in that activity (Elsayed-style alignment, cross-validated).
- **Learner.** Frozen RNN; an additive observation-space input pattern `u` (24 numbers, the same pattern at every step; `obs_t + u` enters through `W_in` and the slow trace) is optimised (Adam, 200 steps, fixed learning rate, seeded) to raise `w . (h - mean_X)` by 2 baseline SD on state-X trajectories (batched `frozen_replay`). Learnability `ell_X(w)` = negative log of the input norm at criterion (higher is easier); targets not reaching criterion get the budget norm and are flagged. The trajectory is fixed (open loop: actions are not re-chosen under `u`), and `u` has only 24 dimensions; both are stated limitations.
- **Primary sim statistic.** Per network: Spearman correlation across targets between `align_free(w) - align_goal(w)` and `ell_free(w) - ell_goal(w)`. Direction: greater. The pooled manifold gives each target one alignment for both states, so it predicts no free-goal difference; the within-target design isolates the context-specific part.
- **Null / controls.** (i) State labels permuted over 1 s segments within each network (100 permutations): correlation near 0. (ii) Random-direction targets alone. (iii) Secondary: across targets within one state, `rho(align_ctx, ell)` vs `rho(align_pooled, ell)`, expected higher for the context manifold. (iv) Secondary context, pre vs post RL: `replay_c1_pred` vs `replay_c1_postrl` on the identical trajectory (the contexts differ only through the weights); reported separately, not pooled with the primary. At `rnn_rl_lr = 0` the pair is bit-identical, so this contrast must be exactly 0.

## 3. Real-data arm

- **Sessions.** `primary_sessions("dev")`; `primary_sessions("test")` after the lock. Each epoch is analysed separately (the arena contrast is not used); results per epoch are replicates, and agreement of epochs A and A' (same arena, time-separated) is the reproducibility check.
- **Units.** Default `UnitRule` with per-epoch rates on every epoch used (the same units in all epochs); duplicates removed with `core.units`. Results per region are important here (section 4).
- **Activity.** 50 ms counts, causal exponential smoothing (tau = 200 ms, revisable on dev), sqrt; subtract the state's mean (otherwise the mean-rate difference between states dominates).
- **States.** Within an epoch, on valid bins: running = speed `V` at or above the epoch's 60th percentile, slow = at or below its 40th percentile; the middle fifth is dropped; segments shorter than 1 s are dropped.
- **Matching.** Resample both states to equal bin counts per (position bin x heading sector) cell (8 x 8 position bins, 8 sectors; seed 0); report coverage per state and the bins kept. Speed is the state variable, so it is not matched.
- **Manifolds and distances.** FA per state on training folds (`within_epoch_folds`), d chosen on dev (cap 20). Distance `D(X, Y) = 1 - alignment`, with alignment = variance of Y's held-out activity captured by X's top-d subspace divided by that captured by Y's own top-d subspace (averaged over both directions). Principal angles reported alongside. Because running often raises overall gain, `D` is reported both on mean-removed activity and on activity divided by each state's total standard deviation.
- **Noise floor.** `D(S, S')` for each state, where `S'` is a time-separated block of the same state (different folds, 1 s gap), with the same bin counts. Running and slow bins are interleaved in time, so slow drift cancels in `D(run, slow)`.
- **Design arm (targets).** Candidate directions within the running manifold (estimated on half the folds); keep those with `align_run - align_slow >= 0.3`, `|align_run(epoch A) - align_run(epoch A')| <= 0.1` (estimated on the other half of the folds, so selection and validation are disjoint), and spontaneous hit rates (fraction of 1 s windows with readout above a threshold set per state) within 20% between states. Count per session; the mirror set (within slow, outside running) as well.
- **Train/test.** Manifold fit vs evaluation by time folds; selection vs validation by fold halves; dev vs test sessions for confirmation.

## 4. Primary statistic and falsification

- **Data primary.** Per session and epoch `Delta_e = D(run, slow) - mean(D(run, run'), D(slow, slow'))`; per session, the mean over the epochs used; aggregated per README section 4. Direction: greater. SESOI: 0.05.
- **Expected effect (prior guess).** Region-dependent. Running state changes gain and population timing in most hippocampal-formation populations, so `Delta` of about 0.05-0.2 is plausible; grid-cell populations in MEC keep low-dimensional structure and may show less. Pooled sessions are dominated by animals 1120 (MEC) and 1170 (SUB/LEC), so per-region results are reported next to the pooled primary.
- **Data falsified** if the 90% CI of `Delta` lies below 0.05: running and slow manifolds are no more different than two samples of the same state, so behavioral state cannot change target alignment and N1 has no lever in these regions. A region-specific result is a valid, reportable outcome and decides which regions a closed-loop N1 test should target.
- **Sim primary.** Mean over networks of the Spearman correlation in section 2; direction greater; SESOI 0.20. **Falsified** if the 90% CI lies below 0.20: even in the model, context-specific alignment does not predict which context makes a target easier.
- **Expected sim effect.** Moderate to strong (0.3-0.6) if goal-directed and free trajectories produce distinct manifolds; if the two manifolds turn out nearly identical (check at M2: the free and goal states visit the same positions with similar heading statistics), the sim test has no variance to explain, and this is reported as a checkpoint result rather than a falsification.

## 5. Confounds and controls

| Confound | Control |
|---|---|
| States differ in occupancy, heading, coverage | Resampling to equal bins per position x heading cell; coverage reported |
| Time drift | Running and slow bins interleaved in time; time-separated same-state noise floor |
| Gain scaling of the same manifold (running raises rates) | `D` on mean-removed and on variance-normalised activity; both reported |
| Circularity (alignment estimated on data used to pick targets) | Selection and validation on disjoint fold halves; held-out steps in the model |
| Spontaneous hit-rate differences | Thresholds set per state to match hit rates within 20% |
| Pooled manifold inflated by mean-rate differences | Per-state mean removal before FA |
| Model has no speed | Model contrast is goal-directed vs free exploration, data contrast is running vs slow: analogues (both are behavior states reached by different policies), not the same variable; stated in the report |
| Region and animal confounded | Per-region results; descriptive only |
| Model learner is not an animal | Stated limitation: open-loop, 24-dimensional input; the model tests whether geometry predicts difficulty for a gradient learner |

## 6. Deliverables and compute

- `results.json` and `per_session.csv` / `per_seed.csv` for data primary and sim primary. Candidate target tables per session (`runs/context/<run-id>/targets.parquet`).
- Goal-probe copy with its port checks (`sim/goal_probe.py`).
- **Compute (estimates).** No training specific to this spec (the earlier two-arena plan, about 6.5 h of run time, is dropped). Per network: goal-probe regeneration about 200-250 s (the measured goal-conditioned probe takes 200 s inside a run) plus offline replays and noise (seconds; README section 6.1), so about 1.5 h for 20 networks serial, or about 25 min at four concurrent on GPU 1 (0.1 memory fraction, 4 CPU threads each). Learner: 150 targets x 2 states x 20 networks of short optimisations; batched replay of 16 x 5,000 steps takes about 1 s on GPU, so a few GPU-hours at most, at about 0.2 GB. Data: CPU, under 2 h wall. Disk under 5 GB beyond the shared cohort.

## 7. Analysis plan (locked before test)

Not locked. Fill in at M4: smoothing, d, speed percentiles, matching grid, distance definition, target thresholds, SESOIs, code entry point and commit.

## 8. Milestones

1. **Setup and port checks.** Branch; goal-probe copy passes both port checks for a pilot seed (100); one dev session state split, matching and manifold pipeline. **[checkpoint]**
2. **Manifold difference.** Pilot seeds 100-104: free vs goal manifolds and `D` in the model; one dev session per region: `D(run, slow)` vs the noise floor. **[checkpoint]**: is there enough between-state difference to test N1 in the model and in the data?
3. **Sim test.** Lock the sim statistic; goal probes and learner on the cohort seeds 0-19 (plus the pre/post-RL secondary). **[checkpoint]**
4. **Data on dev and plan lock.** `Delta` on all dev sessions by region; candidate target counts. Write section 7. **[checkpoint: analysis-plan lock]**
5. **Test.** One run on `primary_sessions("test")`. **[checkpoint]**: final report with recommended regions and targets for the closed-loop design.

## 9. Interfaces and ownership

- **Uses from `core/`:** `core.start_run`; `core.data.Session` (`binned_counts`, `spike_times`, `positions`, `unit_table`, `config`); `core.splits` (`primary_sessions`, `session_split`, `session_meta`, `within_epoch_folds`, `epoch_masks`, `select_units`, `UnitRule`, versions); `core.model` (`load_checkpoint`, `load_replay_trajectory`, `frozen_replay`); `core.noise`; `core.units`; `core.metrics` (`r2_score`); `core.seed`; `core.disk`.
- **May add:** `hypotheses/context/` (e.g. `states.py`, `manifolds.py`, `alignment.py`, `targets.py`, `sim/goal_probe.py`, `sim/learner.py`, `sim/launch.py`, `run_data.py`, `run_sim.py`, `tests/`, `CORE_REQUESTS.md`, `CHECKPOINTS.md`) and `runs/context/`. If another agent later needs the goal-probe copy or the learner, it is proposed through `CORE_REQUESTS.md`.
- **Does not build** transition or covariance analyses.
- **Results:** arm `primary`, kinds `data` and `sim`.

## 10. Deviations

None yet.
