# Spec: `rarity` (graded spontaneous occupancy; formerly `sparse`)

Status: draft for user review (LOCKED FOUR, 2026-12-07; renamed and revised 2026-12-17 with user decisions). **Naming note: this hypothesis was formerly called `sparse`.** The spec file, `hypotheses/` directory, results id and branch are now `rarity` (branch `hyp/rarity`). Shared rules: [README](README.md). Code `hypotheses/rarity/`; outputs `runs/rarity/`. Project-store lock: `docs/hypothesis-direction-revision.md`. VTA↔sim mapping: Project store `docs/four-hypotheses-sim-vta.md`.

## Claim

**Primary.** Learnability of a **real** spontaneous activity pattern is **graded by how often it already occurs**: rarer-but-real structure is amplify-able; common structure is easy; inventing unused structure is the hard fail.

**What a target is (generic).** A target is either a **single unit** or a **group of units**. Any well-sorted unit class, or any group that represents a behavior (e.g. a speed class, a place-field group), can be a target. Which units are grouped, and how the group's activity is turned into a yes/no "hit" per window, is **chosen in the analysis plan**, not fixed here. The occupancy logic below is the same for every choice.

**Occupancy (definition).** For a target, **occupancy = the fraction of 1 s windows in which the target's activity is above its hit threshold**, measured on **held-out data** (the threshold and any pattern definition come from training folds; occupancy is scored on time the definition never saw).

**Secondary contrast only (not a peer hyp):** fail-only **`adapt_bound`** — rate-/hit-rate-matched **synthetic / never-expressed** targets (occupancy ≈ 0 on held-out data) should fail (or cost far more) under the same protocol. Keep this as a hard bound under `rarity`, not a fifth science chapter.

**What this is not.** Not prediction/LDS methods; not "enrich information" as a primary endpoint; not fail-only invent as the headline.

## Offline / real-data arm

- **Sessions.** `primary_sessions("dev")`; after lock, `primary_sessions("test")` once. Analyse within epochs; A vs A′ for reproducibility of occupancy ranks.
- **Units.** Default `UnitRule` + `dups-v1`. Pool HF regions by default; report per region descriptively. A plan may restrict to well-sorted units (e.g. GOOD-only, or an F1 isolation filter as in `covariance`); state it as the unit filter.
- **Activity.** Raw 50 ms counts; causal smoothing (τ chosen on dev, e.g. 200 ms); optional sqrt. Mean-remove within epoch before defining patterns.
- **Target catalogue (real targets; grouping set in the analysis plan).** Build a discrete set of single units or groups whose activity pattern **actually occurs**:
  - Option A (preferred start): soft clustering / FA + thresholded occupancy of latent bins, or k-means on causally smoothed population vectors fit on training folds only.
  - Option B: fixed readout directions `w` (unit-norm) drawn from the data manifold; a "hit" is a window with `w·x` above a threshold.
  - Option C: a single well-sorted unit or a behavior-representing group (e.g. slow-class units from `behavior-linked`), hit when its smoothed rate is above threshold.
- **Spontaneous occupancy (lock before test).** Per target: fraction of eligible **1 s** windows above the hit threshold on held-out folds within the same epoch. Report occupancy on A and A′; primary uses the training-fold definition applied to held-out time.
- **Baseline recording block (requirement).** Every animal gets an **initial baseline recording block** (no reward, before any closed-loop training) long enough to set its occupancy baselines per target (placeholder length; set from the offline occupancy-stability curve on dev). Occupancy rankings from this block define terciles (common / mid / rare-but-real) and the pre-training reference for every later comparison. **A separate literature check on how long hippocampal recordings must be for stable occupancy estimates is in progress**; its result sets the block length and replaces the placeholder.
- **Graded curve (offline prerequisite).** Across real targets, relate occupancy to spontaneous hit-rate stability and to an offline "amplify-ability" proxy if available (e.g. how much a small additive template raises hit rate in a linear readout). The closed-loop claim needs the occupancy definition + SESOI for the graded learning curve locked on dev.
- **Synthetic / never-expressed arm (`adapt_bound`, secondary).** Construct targets with matched mean rate / pairwise rate statistics (or matched projected variance) that **never** cross the hit threshold spontaneously on held-out data (occupancy ≈ 0). Same unit count and norm budget as real targets.
- **Design deliverable.** Per session: bins of real targets by occupancy tercile (common / mid / rare-but-real) with enough candidates for a closed-loop schedule; plus matched synthetic fails.

### Whole-population tracking (always logged)

Across the **entire experimental timeline** (baseline block, training, post-training), track **all recorded neurons that pass the unit filter**, not only the target's units, so effects beyond the target are always recorded. At least, per time block (e.g. per epoch and per N-minute segment):

| Metric | What it shows |
|---|---|
| Mean firing rate per unit | Global rate drift, matched-rate check |
| Residual correlation (after position, speed, heading, shared drive; as in `covariance`) | Collateral change in coordination |
| **Occupancy of the target pattern** (held-out 1 s windows) | The primary quantity, tracked through time |
| Collateral change | Change in each non-target unit's rate and in non-target occupancy (and in other catalogue patterns' occupancy) relative to the baseline block |

These are descriptive for every arm and are the denominator for any claim that learning was specific to the target. Whole-population tracking is included in the `results.json` tables for data and sim runs.

## Simulation arm (spatial_predictive_RL / hypo sim)

**Doable?** Yes. Occupancy is measurable on noise-added RNN activity; graded amplify and synthetic fail are implementable with contingent reward on the existing pathway. No new physiology.

### VTA write-in mapping (preferred)

Real: VTA stim (electrical or optogenetic) when the chosen target (unit or group) is expressed. Sim: **contingent controller reward** when the target hits, with `--rnn_rl_lr` allowing DA-like updates to the RNN.

| Real | Sim analogue | Match? |
|---|---|---|
| VTA stim on target hit | Reward when `w·h` (or cluster id, or unit / group rate) exceeds threshold on noise-added activity | Contingent reinforcer — **yes** |
| Learning / amplification over sessions | Rise in hit-rate or fall in input/reward cost across RL episodes at fixed `rnn_rl_lr` | Graded learning — **yes** (abstracted) |
| Rare real vs common real vs never-expressed | Same reward rule on targets stratified by pre-RL spontaneous occupancy; synthetic `w` orthogonal to occupied manifold | Occupancy grading — **yes** |
| Whole-population tracking | Same metrics on all model units (noise-added) across pre-RL, RL and post-RL | Collateral effects — **yes** |
| VTA stim modality / anatomy | Absent | **No** |

**Nulls:** `rnn_rl_lr = 0` (no map write-in); yoked reward ignoring target hits; scrambled / synthetic targets.

### How to implement the write-in / feedback

1. **Networks.** `FIG2_BASE`, seeds 0–19 (pilot 100–104). Frozen pre-RL replay defines spontaneous occupancy (the sim analogue of the baseline block); post-RL / during-RL evaluates learning.
2. **Occupancy on the model.** On `replay_c1_pred` (or free exploration) with `spikes_from_h` / activity, compute held-out 1 s-window occupancy for a bank of real targets (directions from FA of training segment, single units, or unit groups) and for synthetic never-hit directions (random on the sphere, reject if occupancy above ε).
3. **Contingent reward (VTA analogue).** For each target, run RL (or interleaved reward episodes) where reward is delivered only on target hits. Keep controller + `rnn_rl_lr` as the only plasticity path into the RNN.
4. **Graded outcome.** Learning score ℓ(occupancy) = Δ hit-rate (or −log input/reward cost to criterion) vs pre-RL occupancy across real targets; expect a graded curve (common easy, rare amplify-able but harder).
5. **Secondary fail.** Matched synthetic targets: ℓ near floor / fail to criterion under the same budget.
6. **Whole-population log.** Rate, residual correlation, target-pattern occupancy and collateral change for all units at each stage.
7. **Optional probe.** Frozen open-loop input learner (as in archived `context`) can rank difficulty without reward; useful for geometry checks, but the lock's write-in for real VTA is the **reward** path, not observation injection.

## What this tells BCI engineers

Two practical outputs. First, a **target-selection rule**: choose targets whose baseline occupancy is high enough to be reinforced often but not so high that there is nothing left to learn (and avoid never-expressed targets, which are the expected failures). Second, a **predictor of training cost from baseline occupancy**: with the baseline recording block in hand, the occupancy of a candidate target forecasts how many rewarded trials or how much time its training will need, before any closed-loop session is spent. The graded curve (occupancy → learnability) is that predictor.

## Controls / nulls

| Control / null | Role |
|---|---|
| Fit targets on training folds only; score occupancy on held-out time | Circular occupancy |
| A vs A′ occupancy rank agreement | Stability of "rare vs common" |
| Rate- / variance-matched synthetics | Fail arm not confounded by loudness |
| Yoked / shuffled contingency | Reward without target |
| `rnn_rl_lr = 0` | No DA-like map update |
| Position × heading resampling when comparing targets | Occupancy driven only by trajectory stereotypes |
| Norm / threshold matched across occupancy bins | Fair graded curve |
| Whole-population tracking vs baseline block | Distinguishes target-specific learning from global drift or arousal |

## Primary outcomes

- **Primary (science).** Graded learning / hit-rate (or input cost) vs spontaneous occupancy (held-out fraction of 1 s windows above threshold) of **real** targets. Direction and SESOI for the occupancy→learnability slope (or tercile contrasts) locked on dev + sim pilot before test. Prior: common > mid > rare-but-real ≫ synthetic.
- **Secondary.** Fail (or large cost gap) on matched synthetic / never-expressed targets (`adapt_bound`).
- **Always reported.** Whole-population tracking tables (rate, residual correlation, target-pattern occupancy, collateral change) for every run.
- **Offline prerequisite.** Reliable occupancy estimates and enough candidates per tercile; falsify the offline arm if occupancy ranks are unstable (A vs A′) or if rare-but-real bins are empty after matching.
- **Falsify primary** if, under contingent reward with controls, learnability is flat in occupancy among real targets (and synthetics are not harder), or if the slope has the wrong sign after pre-registered controls.

## Deliverables, compute, milestones

- `results.json`, per-session occupancy tables, per-seed graded curves, synthetic-fail summary, whole-population tracking tables.
- Compute: data CPU (clustering/FA + occupancy); sim = cohort + per-target reward loops (measure at pilot). Disk under 10 GB beyond shared cohort.
- Milestones: (1) occupancy pipeline one session **[checkpoint]**; (2) graded occupancy on all dev + synthetic construction + baseline-block length from literature check **[checkpoint]**; (3) sim write-in pilot, lock slope SESOI, seeds 0–19 **[checkpoint]**; (4) plan lock **[checkpoint]**; (5) test **[checkpoint]**.
- Analysis plan: not locked. Arms: `primary`, `adapt_bound`. Grouping of units into targets: chosen in the analysis plan. Open: baseline block length (literature check in progress). Deviations: none yet.
