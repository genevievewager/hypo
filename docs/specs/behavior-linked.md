# Spec: `behavior-linked` (`speed_control` + folded `context`)

Status: draft for user review (LOCKED FOUR, 2026-12-07; revised 2026-12-17 with user decisions). Shared rules: [README](README.md). Branch `hyp/behavior-linked`; code `hypotheses/behavior-linked/`; outputs `runs/behavior-linked/`. Project-store lock: `docs/hypothesis-direction-revision.md`. Earlier outcome hierarchy (superseded by the three separate outcomes below): Project store `docs/phd-proposal-suggestions.md` §5. Hippo offline speed readout: Project store `internal/hippo-speed-decoder-findings.md`. VTA↔sim mapping: Project store `docs/four-hypotheses-sim-vta.md`.

Archived peer claim for the state arm alone: [`archive/context.md`](archive/context.md) (DEPRECATED as peer; content folded here).

## Claim

**Primary behavioral arm (`speed_control`).** Animals can control neural activity that **already represents behavior**: rewarding population patterns that decode extreme **slow** (vs fast) shifts behavioral speed. Offline extremes slow/fast decode well (~0.95 balanced accuracy at ~250 ms in hippo); continuous speed regression is weak; **there is not yet a closed-loop “reward neural slow → mouse slows” result** — that is the claim to test.

**State arm (folded `context`, same idea).** The **same** behavior-representing target is easy only inside the **current state’s dominant signals**: learnable in the aligned behavioral state, hard in the misaligned state, at matched spontaneous hit rates.

**Reward goes on the behavior representation itself.** VTA stimulation (real) and controller reward (sim) are delivered when the **behavior-representing pattern** (e.g. the slow class) is expressed, **never on spillover** (change in other units).

**Three separate, labeled outcomes (pre-register; always report all three, never merged into one score):**

1. **Neural change (N).** Change in neural / decoder hit-rate of the rewarded pattern under a frozen evaluation mapping.
2. **Behavioral change (B).** Change in behavior (time in the slow regime / speed distribution) vs yoked / shuffled-contingency / arousal–position controls. This is the claim-level outcome for `speed_control`.
3. **Representation occupancy (O).** Occupancy of the rewarded representation (fraction of 1 s windows in which the pattern is expressed, held-out), **always recorded**, per epoch across the experiment, alongside whole-population rate and residual-correlation tracking as in [`rarity`](rarity.md).

These three **may depend on each other** (for example, an animal that slows down will visit the slow representation more, so B can raise O without any neural learning; a rise in N can raise O). Each has its own statistic and CI. To keep dependence visible, O and N are also reported **stratified by actual speed** (matched speed bins), so a behavior-driven change in occupancy is separable from a change at matched behavior.

**Reading the three together (interpretation, not a merged statistic).** N↑ + B flat → neural operant success only; do **not** claim speed control. B↑ without N↑ → contingency leak until controls clear it. N↑ and B↑ with controls → full `speed_control` support. O is always reported so either of these readings can be checked against how often the representation was actually expressed.

**What this is not.** Not transitions/natural-order BCI; not “enrich information” via decoder accuracy alone; not a room-remap context hyp (single-arena behavioral state).

## Offline / real-data arm

### Speed / representation (primary arm prerequisites)

- **Sessions.** `primary_sessions("dev")`; after lock, `primary_sessions("test")`.
- **Units.** Default `UnitRule` + `dups-v1`.
- **Labels.** Extreme slow vs fast from speed `V` (epoch percentiles or fixed cuts locked on dev; align with hippo package cuts where comparable). Middles unlabeled for offline scoring; online “forced” labeling is a decoder design choice, not a claim that the animal was forced.
- **Readout.** Causal population features (50–250 ms windows); logistic (or equivalent) slow-vs-fast decoder; report balanced accuracy on extremes and confidence-gate curves. Continuous speed regression reported as a negative control (expected weak).
- **Gating rule (general pattern).** Reward is gated on **confident decoder extremes**: a window counts as a hit only when the decoder's posterior for the slow class (or fast class, for the reverse control) is above a confidence cut; mid-confidence windows are abstained (no reward, not labeled). Gating on confident slow vs fast extremes is accepted here. The same pattern applies to **any behavioral representation** (e.g. head-direction sector, a place group, a state): (1) define the behavioral extremes on dev, (2) fit a frozen causal decoder, (3) set a confidence cut and abstain band on dev, (4) log gate coverage (fraction of windows rewarded or abstained) and hit precision, (5) keep the gate frozen through closed-loop evaluation. Document gate cut, abstain band, coverage and precision for every use.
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
- **Speed-control arm:** Only as a **proxy**. The base RatInABox agent has speed-like motion statistics, but there is no validated “neural slow class → agent slows” closed loop in hypo today. Implementable path: define a slow-like neural pattern from activity during low-speed trajectory segments; deliver contingent reward when that pattern hits; test whether post-learning occupancy shifts toward slower movement — **if** the environment and controller allow speed to vary under reward. If not, report the arm as **neural hit-rate only** in sim and reserve behavioral speed for the animal experiment. **Open:** default for the sim speed arm is neural-only; add the proxy only if the environment allows speed to vary under reward (to be settled at the sim pilot).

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
| Confidence gate / abstain (documented cut, coverage, precision) | Forced mid-speed labels |
| Position × heading matching (state arm) | Occupancy confounds |
| Time-separated same-state `D` noise floor | Drift vs true state difference |
| Gain / variance normalisation | Running gain-only manifold change |
| `rnn_rl_lr = 0` | No DA-like map write-in |
| Reverse contingency (reward neural-fast) | Specificity of slow claim |
| Three separate outcomes (N, B, O) with stratification by actual speed; pre-registered reading rule | Neural-only vs full speed control; behavior-driven occupancy |
| Reward on the representation only, never on spillover | Keeps contingency on the behavior pattern itself |

## Primary outcomes

- **Behavioral change (B), claim-level for `speed_control`.** Behavioral speed shift (more time in the slow regime) under neural-slow contingency, with controls.
- **Neural change (N), reported separately.** Neural / decoder hit-rate change of the rewarded pattern (frozen mapping).
- **Representation occupancy (O), always recorded.** Occupancy of the rewarded representation per epoch (held-out 1 s windows), also stratified by actual speed; plus whole-population rate and residual-correlation tracking. N, B and O are separately labeled and never merged; dependence among them is noted in the report.
- **State arm.** Same target learnable in aligned state, hard in misaligned state (hit-rate or learnability gap), predicted by state-specific alignment better than pooled alignment.
- **Offline.** Slow/fast extremes decoding quality (design); `Delta` manifold difference SESOI 0.05; candidate target counts.
- **Sim.** State-arm Spearman SESOI 0.20; speed-proxy: default is **neural-only** (N and O in sim; B not claimed). A behavioral-speed proxy is added **only if the environment allows speed to vary under reward**; whether it does is an **open item** to resolve at the sim pilot and pre-register.
- **Falsify speed claim** if behavior does not shift under controls (even if N rises — report neural-only). **Falsify state arm** if `Delta` CI below SESOI offline, or sim alignment–learnability link CI below 0.20.

## Deliverables, compute, milestones

- `results.json`, decoder summaries, per-session `Delta` and target tables, per-seed sim curves.
- Compute: data CPU under ~2–3 h wall; sim goal-probe ~200–250 s/seed plus reward loops (measure at pilot). Disk under 5–10 GB beyond shared cohort.
- Milestones: (1) decoder + state split port checks **[checkpoint]**; (2) offline speed readout + `Delta` on dev **[checkpoint]**; (3) sim write-in pilot, lock stats **[checkpoint]**; (4) plan lock (include the N / B / O reading rule and gate documentation) **[checkpoint]**; (5) test **[checkpoint]**.
- Analysis plan: not locked. Arms: `primary` (`speed_control`), `context` (folded state arm). Deviations: none yet. Open: whether sim can support a speed proxy (default neural-only).
