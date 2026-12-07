# Spec: `behavior-linked` (`speed_control` + folded `context`)

Status: draft for user review (LOCKED FOUR, 2026-12-07). Shared rules: [README](README.md). Branch `hyp/behavior-linked`; code `hypotheses/behavior-linked/`; outputs `runs/behavior-linked/`. Project-store lock: `docs/hypothesis-direction-revision.md`. Outcome hierarchy: Project store `docs/phd-proposal-suggestions.md` §5. Hippo offline speed readout: Project store `internal/hippo-speed-decoder-findings.md`. VTA↔sim mapping: Project store `docs/four-hypotheses-sim-vta.md`.

Archived peer claim for the state arm alone: [`archive/context.md`](archive/context.md) (DEPRECATED as peer; content folded here).

## Claim

**Primary behavioral arm (`speed_control`).** Animals can control neural activity that **already represents behavior**: rewarding population patterns that decode extreme **slow** (vs fast) shifts behavioral speed. Offline extremes slow/fast decode well (~0.95 balanced accuracy at ~250 ms in hippo); continuous speed regression is weak; **there is not yet a closed-loop “reward neural slow → mouse slows” result** — that is the claim to test.

**State arm (folded `context`, same idea).** The **same** behavior-representing target is easy only inside the **current state’s dominant signals**: learnable in the aligned behavioral state, hard in the misaligned state, at matched spontaneous hit rates.

**Outcome hierarchy (pre-register; always report both):**

1. **Primary:** behavioral speed shift (more time in the slow regime vs yoked / shuffled-contingency / arousal–position controls).
2. **Secondary:** neural / decoder hit-rate under frozen evaluation mappings.
3. **Divergence rule:** neural↑ + behavior flat → neural operant success only — **do not** claim speed control. Behavior↑ without neural↑ → contingency leak until controls clear it. Both↑ with controls → full `speed_control` support.

**What this is not.** Not transitions/natural-order BCI; not “enrich information” via decoder accuracy alone; not a room-remap context hyp (single-arena behavioral state).

## Offline / real-data arm

### Speed / representation (primary arm prerequisites)

- **Sessions.** `primary_sessions("dev")`; after lock, `primary_sessions("test")`.
- **Units.** Default `UnitRule` + `dups-v1`.
- **Labels.** Extreme slow vs fast from speed `V` (epoch percentiles or fixed cuts locked on dev; align with hippo package cuts where comparable). Middles unlabeled for offline scoring; online “forced” labeling is a decoder design choice, not a claim that the animal was forced.
- **Readout.** Causal population features (50–250 ms windows); logistic (or equivalent) slow-vs-fast decoder; report balanced accuracy on extremes and confidence-gate curves. Continuous speed regression reported as a negative control (expected weak).
- **Deliverable.** Frozen decoder / confidence gate for closed-loop; spontaneous hit rates for slow-class patterns; **no** claim of behavioral control from offline accuracy alone.

### State-dependent arm (folded context)

- **States.** Within an epoch, valid bins: running ≥ 60th percentile of `V`, slow ≤ 40th; drop middle; segments <1 s dropped.
- **Matching.** Resample states to equal bins per (position × heading) cell (8×8×8; seed 0); report coverage. Speed is the state variable — do not match it away.
- **Manifolds.** FA per state after mean removal (d by held-out likelihood, cap 20); distance `D = 1 − alignment` vs time-separated same-state noise floor; report mean-removed and variance-normalised versions.
- **Targets.** Directions inside the slow (or running) manifold with large alignment difference vs the other state, stable A vs A′, matched spontaneous hit rates (±20%) across states — candidates for “same target, different state” training.
- **Primary offline statistic (state).** Per session: `Delta = D(run, slow) − mean(D(run, run′), D(slow, slow′))`; SESOI **0.05** (revisable on dev). Per-region descriptive.

## Simulation arm (spatial_predictive_RL / hypo sim)

**Doable?** Partially to yes, with clear limits.

- **State / learnability arm:** Yes — reuse the archived `context` design: free exploration vs goal-directed episodes, manifold alignment → input- or reward-learnability. The model has **no explicit locomotion speed**; free vs goal-directed is the **analogue** of running vs slow, not the same variable.
- **Speed-control arm:** Only as a **proxy**. The base RatInABox agent has speed-like motion statistics, but there is no validated “neural slow class → agent slows” closed loop in hypo today. Implementable path: define a slow-like neural pattern from activity during low-speed trajectory segments; deliver contingent reward when that pattern hits; test whether post-learning occupancy shifts toward slower movement — **if** the environment and controller allow speed to vary under reward. If not, report the arm as **neural hit-rate only** in sim and reserve behavioral speed for the animal experiment.

### VTA write-in mapping (preferred)

Real: VTA stim (electrical or optogenetic) when the slow-class (or state-aligned) neural criterion is met. Sim: contingent **controller reward** + `--rnn_rl_lr` DA-like RNN update.

| Real | Sim analogue | Match? |
|---|---|---|
| VTA stim on neural-slow hit | Reward when slow-class readout / pattern hits | Contingent reinforcer — **yes** |
| Mouse slows (behavioral primary) | Shift in agent speed / low-speed occupancy if the env permits; else **not claimed in sim** | Behavioral coupling — **partial / maybe** |
| Same target easy in aligned state | Free vs goal (or pre-defined state masks) learnability gap predicted by alignment | State dependence — **yes** (analogue states) |
| Electrical vs opto VTA; midbrain | Absent | **No** |
| Hippo 250 ms slow/fast decoder | Pattern defined from low-speed segments of replay; not a copy of the hippo logistic | Representation of “slow” — **loose** |

**Nulls:** `rnn_rl_lr = 0`; yoked / shuffled contingency; high-speed-pattern reward as reverse control; state-label permutation for the folded context arm.

### How to implement the write-in / feedback

1. **Networks.** `FIG2_BASE` seeds 0–19; weights `phase2_final.pt` / post-RL as needed. Goal-probe copy under `hypotheses/behavior-linked/sim/` (port from archived context; header with source commit `64fd0b7`).
2. **Speed-proxy write-in.** On replay or goal episodes, label steps as slow-like by agent speed; fit a readout `w_slow` on training steps; reward when `w_slow·h` hits during RL; evaluate Δ neural hit-rate and Δ speed occupancy on held-out probes. If speed cannot move, pre-register neural-only sim success.
3. **State arm write-in.** Targets from free vs goal manifolds; contingent reward (preferred VTA analogue) or, as a secondary geometry probe, frozen open-loop observation input learner from archived `context`. Primary sim statistic for state: Spearman across targets of `(align_free − align_goal)` vs `(ℓ_free − ℓ_goal)`; SESOI **0.20** (as in archived context).
4. **Do not** add a fake VTA or dopamine neuron layer.

## Controls / nulls

| Control / null | Role |
|---|---|
| Yoked / shuffled contingency; arousal–position controls | Behavior shift without neural contingency |
| Frozen decoder evaluation | Avoid decoder drift masquerading as learning |
| Confidence gate / abstain | Forced mid-speed labels |
| Position × heading matching (state arm) | Occupancy confounds |
| Time-separated same-state `D` noise floor | Drift vs true state difference |
| Gain / variance normalisation | Running gain-only manifold change |
| `rnn_rl_lr = 0` | No DA-like map write-in |
| Reverse contingency (reward neural-fast) | Specificity of slow claim |
| Pre-registered divergence rule | Neural-only vs full speed control |

## Primary outcomes

- **Animal / claim-level primary.** Behavioral speed shift under neural-slow contingency (with controls).
- **Secondary.** Neural / decoder hit-rate change (frozen mapping).
- **State arm.** Same target learnable in aligned state, hard in misaligned state (hit-rate or learnability gap), predicted by state-specific alignment better than pooled alignment.
- **Offline.** Slow/fast extremes decoding quality (design); `Delta` manifold difference SESOI 0.05; candidate target counts.
- **Sim.** State-arm Spearman SESOI 0.20; speed-proxy: pre-register whether behavioral speed in sim is in scope or neural-only.
- **Falsify speed claim** if behavior does not shift under controls (even if neural hit-rate rises — report neural-only). **Falsify state arm** if `Delta` CI below SESOI offline, or sim alignment–learnability link CI below 0.20.

## Deliverables, compute, milestones

- `results.json`, decoder summaries, per-session `Delta` and target tables, per-seed sim curves.
- Compute: data CPU under ~2–3 h wall; sim goal-probe ~200–250 s/seed plus reward loops (measure at pilot). Disk under 5–10 GB beyond shared cohort.
- Milestones: (1) decoder + state split port checks **[checkpoint]**; (2) offline speed readout + `Delta` on dev **[checkpoint]**; (3) sim write-in pilot, lock stats **[checkpoint]**; (4) plan lock (include divergence rule) **[checkpoint]**; (5) test **[checkpoint]**.
- Analysis plan: not locked. Arms: `primary` (`speed_control`), `context` (folded state arm). Deviations: none yet.
