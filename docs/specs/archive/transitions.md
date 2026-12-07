> **DEPRECATED as peer science (2026-12-07).** Not one of the LOCKED FOUR (`covariance`, `coupling`, `sparse`, `behavior-linked`). Kept for history only.
> Dropped as peer (too close to published reverse-trajectory BCI framing). See Project store `docs/hypothesis-direction-revision.md`.

# Spec: `transitions` (H4, secondary arm N4)

Status: draft for user review. Shared rules: [README](README.md). Branch `hyp/transitions`; code `hypotheses/transitions/`; outputs `runs/transitions/`.

## 1. Hypothesis

**Primary (H4, read-side part testable now).** Spontaneous transitions between population states in the hippocampal formation have a natural order: for some state pairs, i to j is more frequent than j to i, and this asymmetry is reproducible across a return to the same room (A to A') beyond what the animal's trajectory and heading explain. This is the prerequisite for the closed-loop claim that natural-order transitions are easier to learn to produce; the learning test itself needs a closed-loop experiment and is out of scope here.

**Secondary (N4).** Changing the goal flips the direction advantage on fixed states: in the model, with identical input trajectories, training toward goal G1 makes goal-ward transitions (toward G1) more frequent relative to before training, and training toward the opposite goal G2 reverses this on the same state pairs. The flip scales with how much RL may reshape the recurrent network (`rnn_rl_lr`) and is absent when it may not.

## 2. Model-simulation arm (N4 is decided here)

Uses `ratinabox_v11.py` unmodified with `FIG2_BASE` (README section 6); only the goal and `rnn_rl_lr` change.

- **Cohort.** Goals G1 = (0.3, 0.3) (`--reward_x 0.3 --reward_y 0.3`) and G2 = (0.7, 0.7). Seeds 0-19 x {G1, G2} x `--rnn_rl_lr` in {5e-5, 2e-4} (80 runs), plus seeds 0-4 x {G1, G2} at `--rnn_rl_lr 0` (10 runs, exact null). Same seed means the same arena, pre-RL network and replay trajectory, so the two goals are compared on identical inputs. Keep `replay_c1_pred`, `replay_c1_postrl` and the final goal-conditioned probe activations.
- **Fixed state detector.** Per seed, from the pre-RL replay with the README noise recipe (`sigma_g = 0.2`): PCA to 20 dimensions, k-means with k = 16 (seed 0). The detector (PCA basis plus centroids) is then frozen and applied to every condition of that seed. State spatial centroid = mean (x, y) of its pre-RL occupancy.
- **Transitions.** State sequence from nearest centroid per step; runs shorter than 2 steps are merged into the preceding run; transitions are changes between consecutive runs. For pair (i, j): asymmetry `AI_ij = (N_ij - N_ji) / (N_ij + N_ji)`; pairs need `N_ij + N_ji >= 20` in every condition used.
- **Flip-eligible pairs.** Centroids at least 4 grid cells apart, and i to j is goal-ward for G1 (centroid j at least 2 cells closer to G1 than i) and therefore goal-away for G2. Orientation `o_ij = +1` in that case.
- **Three comparisons** (v2 design):
  - (a) Free goal-conditioned probes: AI computed on each goal's own probe. Behavior differs, so a flip here is expected and trivial; it is reported to make the behavioral confound explicit, never as evidence.
  - (b) Identical frozen trajectory: `dAI_ij(G) = AI_ij(post-RL, G) - AI_ij(pre-RL)`. The flip index per seed is `F = mean over eligible pairs of o_ij * (dAI_ij(G1) - dAI_ij(G2))`.
  - (c) As (b) at `rnn_rl_lr = 0`: the RNN is not changed by RL, post-RL replay equals pre-RL bit for bit, so `F` must be exactly 0. Only the controller learned; this is the null that a goal changes behavior but not the representation's dynamics.
- **Extension needed.** None to the model. The detector, AI and flip index live in `hypotheses/transitions/`.

## 3. Real-data arm (H4 baseline asymmetry)

- **Sessions.** `primary_sessions("dev")` for development, `primary_sessions("test")` once after the lock. No N4 real-data arm: the recordings have no goals or rewards.
- **Units.** Default `UnitRule` with per-epoch rates on A and A'; duplicates removed with `core.units`.
- **Population vectors.** 50 ms counts, causal exponential smoothing (tau = 200 ms, revisable on dev), sqrt, z-score with A statistics.
- **Fixed detector per session.** Fit on room A only: PCA to 10 dimensions, k-means with k chosen on dev from {8, 12, 16, 24} (seed 0). Apply unchanged to A and A'. Room B is not used for the primary test (remapping makes A's states meaningless there); B-only detectors are a descriptive secondary.
- **Transitions and AI.** As in the model (2-bin minimum run). Heading balance: each transition is tagged with the heading sector (8 sectors) at the transition; counts are weighted by `1 / (sector occupancy in that epoch)` so heading distributions do not differ between A and A'. Pairs need at least 20 weighted transitions in both A and A'.
- **Behavioral surrogate.** A multinomial logistic classifier (on the position basis plus `cos HD, sin HD`, fit on A's training folds) predicts the state from behavior alone. Its predicted state sequence in A and A' gives `AI_pos`. Any asymmetry that the surrogate reproduces is trajectory order, not neural order.
- **Train/test.** The detector and surrogate are fit on A only; A' is fully held out in time (A' is 20-40 min later). Dev vs test sessions for confirmation.

## 4. Primary statistic and falsification

- **H4 primary.** Per session: partial Spearman correlation across eligible pairs between `AI(A)` and `AI(A')`, controlling for `AI_pos(A)`, `AI_pos(A')` and the A-to-A' change in log occupancy ratio `log(occ_j / occ_i)`. Fisher-z per session, aggregated per README section 4. Direction: greater. SESOI: rho = 0.10.
- **Expected effect (prior guess).** Small, rho about 0.1-0.3: in open-field foraging most order is trajectory order, so the surrogate should absorb much of the raw reproducibility (the raw, unpartialled correlation is reported too and is expected to be much higher).
- **H4 falsified** if the 90% CI of partial rho lies below 0.10, or is significantly negative: state-order asymmetry is no more reproducible than behavior predicts, and natural order offers no neural handle beyond trajectory.
- **N4 primary.** `F` at `rnn_rl_lr = 5e-5`, mean over seeds 0-19, direction greater, SESOI 0.02 (AI units; provisional, set from pilot seeds before the lock). Supported if the README rule holds and `F(2e-4) > F(5e-5)` (dose-response, sign-flip test over seeds) and `F(0) = 0` exactly. **Falsified** if the 90% CI of `F` at 5e-5 lies below SESOI: the goal does not change transition order in the representation; any flip in (a) is behavioral.
- **Expected effect.** Small but nonzero: RL reshapes the map weakly at 5e-5 (the model paper reports field shifts toward reward), so `F` of a few hundredths, larger at 2e-4.

## 5. Confounds and controls

| Confound | Control |
|---|---|
| Movement direction (state order is trajectory order) | Heading-balanced AI; behavioral surrogate partialled out; in the model, identical input trajectory in (b) |
| Occupancy imbalance between the two states | AI is normalised by pair count; change in log occupancy ratio partialled out; model: report occupancy change per pair |
| Detector changes across conditions | One detector per session (data) or per seed (model), frozen |
| Pretraining transition frequency | `AI(pre-RL)` subtracted in the model; reported as a covariate |
| Goal changes speed or arousal | Not present in (b) (identical inputs); acknowledged for the later experiment |
| Field shifts toward the goal mimic a flip | Report per-pair centroid shifts; recompute `F` on pairs whose centroids move less than 1 grid cell |
| Flicker at state boundaries | 2-bin minimum run; vary 1-3 as robustness |
| Duplicate units | `core.units` audit |

## 6. Deliverables and compute

- `results.json` and `per_session.csv` / `per_seed.csv` for: H4 primary (dev exploratory, test) and N4 sim. A state-pair catalogue per dev session (`runs/transitions/<run-id>/pairs.parquet`: pair, counts, AI in A and A', AI_pos, occupancy) for the later closed-loop design.
- Figures: AI(A) vs AI(A') per session with surrogate; N4 flip index by condition and seed; example state maps.
- **Compute (estimates; measured at M1).** Data: CPU, under 2 h wall on 16 workers for all dev sessions. Sim (measured, README section 6.1): about 27 min per run, so 90 runs is about 40 h of run time, about 10 h wall at four concurrent runs on GPU 1 (0.1 memory fraction, 4 CPU threads each). Disk: about 175 MB per pruned run plus 73 MB for the goal-conditioned probe, which is kept for seeds 0-4 only (comparison (a)), about 16 GB in total; prune as each run finishes.

## 7. Analysis plan (locked before test)

Not locked. Fill in at M4: k, smoothing, minimum run, pair thresholds, SESOIs, code entry point and commit.

## 8. Milestones

1. **Setup.** Branch, launcher, one dev session loaded; one full run (seed 100, G1) to confirm the measured 27 min under current load; confirm the `rnn_rl_lr = 0` exact null. **[checkpoint]**
2. **Detector and AI on dev.** Choose k and smoothing on dev; catalogue pairs; raw and partial reproducibility on all dev sessions (exploratory). **[checkpoint]**: effect size, how much the surrogate absorbs.
3. **N4 pilot.** Pilot seeds 100-104 for (a), (b), (c); propose `F` SESOI; lock the sim statistic. **[checkpoint]**
4. **N4 cohort and plan lock.** Seeds 0-19 as in section 2. Write section 7 for the H4 test. **[checkpoint: analysis-plan lock]**
5. **Test.** One run on `primary_sessions("test")`. Final report. **[checkpoint]**

## 9. Interfaces and ownership

- **Uses from `core/`:** `core.start_run`; `core.data.Session`; `core.splits` (`primary_sessions`, `session_meta`, `epoch_masks`, `within_epoch_folds`, `select_units`, `UnitRule`, versions); `core.metrics` (`r2_score` for surrogate diagnostics); `core.seed`; `core.disk`.
- **May add:** `hypotheses/transitions/` (e.g. `detector.py`, `asymmetry.py`, `surrogate.py`, `sim/launch.py`, `sim/flip.py`, `run_h4.py`, `run_n4.py`, `tests/`, `CORE_REQUESTS.md`, `CHECKPOINTS.md`) and `runs/transitions/`.
- **Does not build** an LDS; if `prediction`'s latents are later merged into `core/`, swapping them in is a new, separately locked analysis.
- **Results:** arms `primary` (H4, data) and `n4` (sim).

## 10. Deviations

None yet.
