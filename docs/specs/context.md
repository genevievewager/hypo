# Spec: `context` (N1)

Status: draft for user review. Shared rules: [README](README.md). Branch `hyp/context`; code `hypotheses/context/`; outputs `runs/context/`. Replaces `goalshift` (H2, now first alternate).

## 1. Hypothesis

**N1.** How learnable a fixed target population pattern is depends on its alignment with the neural manifold of the current behavioral context, not with a manifold pooled over contexts. A target that lies within room A's manifold but outside room B's is easier to produce in A than in B. The decisive test (the same target trained in both rooms, counterbalanced, at matched spontaneous hit rates) needs a closed-loop experiment. Testable now:

- **Model (decisive for the mechanism).** In a network trained on two arenas, the A-minus-B difference in a target's alignment predicts the A-minus-B difference in how easily an input learner can produce it.
- **Data (prerequisite and design).** Per-room manifolds in the hippocampal formation differ between rooms beyond time drift and sampling (B vs A exceeds A' vs A), and each session offers candidate targets whose alignment differs between A and B, is stable from A to A', and has matched spontaneous hit rates.

No secondary arm. The v1 alternate H1 (manifold constrains learning) is absorbed here.

## 2. Model-simulation arm

- **Extension (new code under `hypotheses/context/sim/`).** `ratinabox_v11.py` builds one arena with 36 objects (3 types x 12) placed by `np.random` after seeding. Build a copy of its environment, observation and phase-1 code (header naming the source file and commit `64fd0b7`) with two arenas: same 32x32 walls, object layouts drawn from layout seeds `2 * seed` (arena A) and `2 * seed + 1` (arena B). Phase-1 predictive training only (no RL), `--n_trials 1000 --timesteps 100 --phase1_epochs 100` as in `FIG2_BASE`, with trials alternating between arenas. The agent must show at M1 that a one-arena run of the copy reproduces the original script's phase-1 loss curve for the same seed (port check).
- **Networks.** Two-arena networks, seeds 0-19. Reference: one-arena networks (arena A only), seeds 0-9.
- **Activity.** Frozen random-walk probes, 20,000 steps per arena; README noise recipe (`sigma_g = 0.2`); first 15,000 steps for manifolds, last 5,000 held out.
- **Manifolds.** Per arena: subtract each unit's arena mean, FA with d chosen by held-out likelihood (cap 20). Pooled: FA on both arenas after per-arena mean removal.
- **Targets and alignment.** Readout directions `w` (unit-norm in unit space): 50 from A's manifold, 50 from B's, 50 random. `align_X(w)` = variance of held-out arena-X activity along `w` divided by the maximum variance along any direction in that activity (Elsayed-style alignment, cross-validated).
- **Learner.** Frozen RNN; an additive observation-space input pattern `u` is optimised (Adam, 200 steps, fixed learning rate, seeded) to raise the readout `w . (h - mean_X)` by 2 baseline SD on probe trajectories in arena X. Learnability `ell_X(w)` = negative log of the input norm at criterion (higher is easier); targets not reaching criterion get the budget norm and are flagged.
- **Primary sim statistic.** Per network: Spearman correlation across targets between `align_A(w) - align_B(w)` and `ell_A(w) - ell_B(w)`. Direction: greater. The pooled manifold gives each target one alignment for both arenas, so it predicts no A-B difference; the within-target design isolates the context-specific part.
- **Null / controls.** (i) Arena labels permuted within each network before computing alignment (100 permutations): correlation near 0. (ii) Random-direction targets alone. (iii) Secondary: across targets within one arena, `rho(align_ctx, ell)` vs `rho(align_pooled, ell)`, expected higher for the context manifold.

## 3. Real-data arm

- **Sessions.** `primary_sessions("dev")`; `primary_sessions("test")` after the lock. Graded-context check (descriptive): dev `1130_25092024_morph`, `1150_12112024_3rooms`, `1150_18112024_3rooms`, `1150_28112024_3rooms`; test `1130_23092024_morph`, `1150_14112024_3rooms` (README section 3).
- **Units.** Default `UnitRule` with per-epoch rates on every epoch used (the same units in all epochs); duplicates removed. Results per region are important here (section 4).
- **Activity.** 50 ms counts, causal exponential smoothing (tau = 200 ms, revisable on dev), sqrt; subtract each unit's epoch mean (otherwise remapping of mean rates dominates).
- **Matching across epochs.** Equal bin counts in A, B, A' by resampling (seed 0) to a common speed distribution (4 quantile bins); valid bins only; report each room's spatial coverage.
- **Manifolds and distances.** FA per epoch on training folds (`within_epoch_folds`), d chosen on dev (cap 20). Distance `D(X, Y) = 1 - alignment`, with alignment = variance of Y's held-out activity captured by X's top-d subspace divided by that captured by Y's own top-d subspace (averaged over both directions). Principal angles reported alongside.
- **Design arm (targets).** Candidate directions within A's manifold (estimated on half the folds); keep those with `align_A - align_B >= 0.3`, `|align_A - align_A'| <= 0.1` (estimated on the other half, so selection and validation are disjoint), and spontaneous hit rates (fraction of 1 s windows with readout above a threshold set per room) within 20% between A and B. Count per session; the mirror set (within B, outside A) as well.
- **Train/test.** Manifold fit vs evaluation by time folds; selection vs validation by fold halves; dev vs test sessions for confirmation.

## 4. Primary statistic and falsification

- **Data primary.** Per session `Delta = mean(D(A, B), D(B, A')) - D(A, A')`, aggregated per README section 4. Direction: greater. SESOI: 0.05. A' is further from A in time than B, so drift works against the hypothesis.
- **Expected effect (prior guess).** Region-dependent. MEC grid-cell populations keep their low-dimensional structure across environments (toroidal manifolds are preserved), so in MEC sessions `Delta` may be near 0; SUB and LEC populations remap more and should show `Delta` of about 0.1-0.3. Pooled sessions are dominated by animals 1120 (MEC) and 1170 (SUB/LEC), so per-region results are reported next to the pooled primary.
- **Data falsified** if the 90% CI of `Delta` lies below 0.05: room manifolds are no more different than A vs A', so context cannot change target alignment and N1 has no lever in these regions. A region-specific result (MEC preserved, SUB/LEC not) is a valid, reportable outcome and decides which regions a closed-loop N1 test should target.
- **Sim primary.** Mean over networks of the Spearman correlation in section 2; direction greater; SESOI 0.20. **Falsified** if the 90% CI lies below 0.20: even in the model, context-specific alignment does not predict which context makes a target easier.
- **Expected sim effect.** Moderate to strong (0.3-0.6) if the two arenas produce distinct manifolds; if the two-arena network's manifolds turn out nearly identical (check at M2), the sim test has no variance to explain, and this is reported as a checkpoint result rather than a falsification.

## 5. Confounds and controls

| Confound | Control |
|---|---|
| Rooms differ in occupancy, speed, coverage | Speed-matched resampling, equal bins, coverage reported |
| Time drift | A' control (time-separated, same room) |
| Circularity (alignment estimated on data used to pick targets) | Selection and validation on disjoint fold halves; held-out probe steps in the model |
| Unequal unit yield across rooms | Same units across epochs (per-epoch rate criterion) |
| Spontaneous hit-rate differences | Thresholds set per room to match hit rates within 20% |
| Pooled manifold inflated by mean-rate remapping | Per-epoch mean removal before FA |
| Region and animal confounded | Per-region results; descriptive only |
| Model learner is not an animal | Stated limitation; the model tests whether geometry predicts difficulty for a gradient learner |

## 6. Deliverables and compute

- `results.json` and `per_session.csv` / `per_seed.csv` for data primary and sim primary. Candidate target tables per session (`runs/context/<run-id>/targets.parquet`). Morph ordering table.
- Two-arena simulator copy with its port test.
- **Compute (estimates).** Phase-1-only training, extrapolated from the measured run (README section 6.1): about 13 min per two-arena network (2,000 trials x 100 epochs plus two 20,000-step probes), 30 networks, so about 6.5 h of run time, about 1.7 h wall at four concurrent on GPU 1 (0.1 memory fraction, 4 CPU threads each). Learner: 150 targets x 2 arenas x 20 networks of short optimisations; batched replay of 16 x 5,000 steps takes about 1 s on GPU, so a few GPU-hours at most, at about 0.2 GB. Data: CPU, under 2 h wall. Disk under 10 GB.

## 7. Analysis plan (locked before test)

Not locked. Fill in at M4: smoothing, d, resampling, distance definition, target thresholds, SESOIs, code entry point and commit.

## 8. Milestones

1. **Setup and port check.** Branch; two-arena copy; one-arena port reproduces the original phase-1 loss for seed 100; one dev session manifold pipeline. **[checkpoint]**
2. **Two-arena networks.** Train pilot seeds 100-104; show per-arena manifolds and A vs B distance in the model. **[checkpoint]**: is there enough A-B difference to test N1 in the model?
3. **Sim test.** Lock the sim statistic; train seeds 0-19 (and one-arena 0-9); run the learner. **[checkpoint]**
4. **Data on dev and plan lock.** `Delta` on all dev sessions by region; candidate target counts; morph ordering. Write section 7. **[checkpoint: analysis-plan lock]**
5. **Test.** One run on `primary_sessions("test")` plus the test morph sessions (descriptive). **[checkpoint]**: final report with recommended regions and targets for the closed-loop design.

## 9. Interfaces and ownership

- **Uses from `core/`:** `core.start_run`; `core.data.Session` (`binned_counts`, `spike_times`, `positions`, `unit_table`, `config`); `core.splits` (`primary_sessions`, `session_split`, `session_meta`, `within_epoch_folds`, `epoch_masks`, `select_units`, `UnitRule`, versions); `core.metrics` (`r2_score`); `core.seed`; `core.disk`.
- **May add:** `hypotheses/context/` (e.g. `manifolds.py`, `alignment.py`, `targets.py`, `sim/two_arena.py`, `sim/learner.py`, `sim/launch.py`, `run_data.py`, `run_sim.py`, `tests/`, `CORE_REQUESTS.md`, `CHECKPOINTS.md`) and `runs/context/`. If another agent later needs the two-arena environment or the learner, it is proposed through `CORE_REQUESTS.md`.
- **Does not build** transition or covariance analyses.
- **Results:** arm `primary`, kinds `data` and `sim`.

## 10. Deviations

None yet.
