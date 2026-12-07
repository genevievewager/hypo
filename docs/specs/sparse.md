# Spec: `sparse` (rarity / graded spontaneous occupancy)

Status: draft for user review (LOCKED FOUR, 2026-12-07). Preferred name: **`sparse`** (folder, branch `hyp/sparse`, results hypothesis id). “Rarity” is the same claim in plain language. Shared rules: [README](README.md). Code `hypotheses/sparse/`; outputs `runs/sparse/`. Project-store lock: `docs/hypothesis-direction-revision.md`. VTA↔sim mapping: Project store `docs/four-hypotheses-sim-vta.md`.

## Claim

**Primary.** Learnability of a **real** spontaneous population pattern is **graded by how often it already occurs**: rarer-but-real structure is amplify-able; common structure is easy; inventing unused structure is the hard fail.

**Secondary contrast only (not a peer hyp):** fail-only **`adapt_bound`** — rate-/hit-rate-matched **synthetic / never-expressed** targets should fail (or cost far more) under the same protocol. Keep this as a hard bound under `sparse`, not a fifth science chapter.

**What this is not.** Not prediction/LDS methods; not “enrich information” as a primary endpoint; not fail-only invent as the headline.

## Offline / real-data arm

- **Sessions.** `primary_sessions("dev")`; after lock, `primary_sessions("test")` once. Analyse within epochs; A vs A′ for reproducibility of occupancy ranks.
- **Units.** Default `UnitRule` + `dups-v1`. Pool HF regions by default; report per region descriptively.
- **Activity.** Raw 50 ms counts; causal smoothing (τ chosen on dev, e.g. 200 ms); optional sqrt. Mean-remove within epoch before defining patterns.
- **Pattern catalogue (real targets).** Build a discrete set of population patterns that **actually occur**:
  - Option A (preferred start): soft clustering / FA + thresholded occupancy of latent bins, or k-means on causally smoothed population vectors fit on training folds only.
  - Option B: fixed readout directions `w` (unit-norm) drawn from the data manifold; a “hit” is a window with `w·x` above a threshold.
- **Spontaneous occupancy (lock before test).** Per pattern: fraction of eligible 1 s (or W-bin) windows above the hit threshold on held-out folds within the same epoch. Report occupancy on A and A′; primary uses the training-fold definition applied to held-out time.
- **Graded curve (offline prerequisite).** Across real patterns, relate occupancy to spontaneous hit-rate stability and to an offline “amplify-ability” proxy if available (e.g. how much a small additive template raises hit rate in a linear readout). The closed-loop claim needs the occupancy definition + SESOI for the graded learning curve locked on dev.
- **Synthetic / never-expressed arm (`adapt_bound`, secondary).** Construct targets with matched mean rate / pairwise rate statistics (or matched projected variance) that **never** cross the hit threshold spontaneously (or appear with occupancy ≈ 0). Same unit count and norm budget as real targets.
- **Design deliverable.** Per session: bins of real targets by occupancy tercile (common / mid / rare-but-real) with enough candidates for a closed-loop schedule; plus matched synthetic fails.

## Simulation arm (spatial_predictive_RL / hypo sim)

**Doable?** Yes. Occupancy is measurable on noise-added RNN activity; graded amplify and synthetic fail are implementable with contingent reward on the existing pathway. No new physiology.

### VTA write-in mapping (preferred)

Real: VTA stim (electrical or optogenetic) when the chosen population pattern is expressed. Sim: **contingent controller reward** when the pattern hits, with `--rnn_rl_lr` allowing DA-like updates to the RNN.

| Real | Sim analogue | Match? |
|---|---|---|
| VTA stim on pattern hit | Reward when `w·h` (or cluster id) exceeds threshold on noise-added activity | Contingent reinforcer — **yes** |
| Learning / amplification over sessions | Rise in hit-rate or fall in input/reward cost across RL episodes at fixed `rnn_rl_lr` | Graded learning — **yes** (abstracted) |
| Rare real vs common real vs never-expressed | Same reward rule on targets stratified by pre-RL spontaneous occupancy; synthetic `w` orthogonal to occupied manifold | Occupancy grading — **yes** |
| VTA stim modality / anatomy | Absent | **No** |

**Nulls:** `rnn_rl_lr = 0` (no map write-in); yoked reward ignoring pattern hits; scrambled / synthetic targets.

### How to implement the write-in / feedback

1. **Networks.** `FIG2_BASE`, seeds 0–19 (pilot 100–104). Frozen pre-RL replay defines spontaneous occupancy; post-RL / during-RL evaluates learning.
2. **Occupancy on the model.** On `replay_c1_pred` (or free exploration) with `spikes_from_h` / activity, compute hit rates for a bank of real directions (from FA of training segment) and for synthetic never-hit directions (random on the sphere, reject if occupancy above ε).
3. **Contingent reward (VTA analogue).** For each target `w`, run RL (or interleaved reward episodes) where reward is delivered only on pattern hits. Keep controller + `rnn_rl_lr` as the only plasticity path into the RNN.
4. **Graded outcome.** Learning score ℓ(occupancy) = Δ hit-rate (or −log input/reward cost to criterion) vs pre-RL occupancy across real targets; expect a graded curve (common easy, rare amplify-able but harder).
5. **Secondary fail.** Matched synthetic targets: ℓ near floor / fail to criterion under the same budget.
6. **Optional probe.** Frozen open-loop input learner (as in archived `context`) can rank difficulty without reward; useful for geometry checks, but the lock’s write-in for real VTA is the **reward** path, not observation injection.

## Controls / nulls

| Control / null | Role |
|---|---|
| Fit patterns on training folds only; score occupancy on held-out time | Circular occupancy |
| A vs A′ occupancy rank agreement | Stability of “rare vs common” |
| Rate- / variance-matched synthetics | Fail arm not confounded by loudness |
| Yoked / shuffled contingency | Reward without pattern |
| `rnn_rl_lr = 0` | No DA-like map update |
| Position × heading resampling when comparing targets | Occupancy driven only by trajectory stereotypes |
| Norm / threshold matched across occupancy bins | Fair graded curve |

## Primary outcomes

- **Primary (science).** Graded learning / hit-rate (or input cost) vs spontaneous occupancy of **real** targets. Direction and SESOI for the occupancy→learnability slope (or tercile contrasts) locked on dev + sim pilot before test. Prior: common > mid > rare-but-real ≫ synthetic.
- **Secondary.** Fail (or large cost gap) on matched synthetic / never-expressed targets (`adapt_bound`).
- **Offline prerequisite.** Reliable occupancy estimates and enough candidates per tercile; falsify the offline arm if occupancy ranks are unstable (A vs A′) or if rare-but-real bins are empty after matching.
- **Falsify primary** if, under contingent reward with controls, learnability is flat in occupancy among real targets (and synthetics are not harder), or if the slope has the wrong sign after pre-registered controls.

## Deliverables, compute, milestones

- `results.json`, per-session occupancy tables, per-seed graded curves, synthetic-fail summary.
- Compute: data CPU (clustering/FA + occupancy); sim = cohort + per-target reward loops (measure at pilot). Disk under 10 GB beyond shared cohort.
- Milestones: (1) occupancy pipeline one session **[checkpoint]**; (2) graded occupancy on all dev + synthetic construction **[checkpoint]**; (3) sim write-in pilot, lock slope SESOI, seeds 0–19 **[checkpoint]**; (4) plan lock **[checkpoint]**; (5) test **[checkpoint]**.
- Analysis plan: not locked. Arms: `primary`, `adapt_bound`. Deviations: none yet.
