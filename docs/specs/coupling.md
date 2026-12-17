# Spec: `coupling` (H6, secondary arm N6)

Status: draft for user review (LOCKED FOUR, 2026-12-07; revised 2026-12-17 with user decisions). Shared rules: [README](README.md). Branch `hyp/coupling`; code `hypotheses/coupling/`; outputs `runs/coupling/`. Project-store lock: `docs/hypothesis-direction-revision.md`. VTA↔sim mapping: Project store `docs/four-hypotheses-sim-vta.md`.

**Separate peer hyp** from `covariance` (ensemble residual cov). Same chapter theme (“control of coordination”), different scale and statistic.

## Claim

**Primary (H6): hit success.** Can the **target cell** be driven to its criterion at all under contingent reinforcement (up or down, at matched rate and tuning to comparison cells)? Hit success is the primary outcome. Its dependence on the cell's baseline population coupling is reported across coupling terciles.

**Conditional outcomes, evaluated among successful hits only.** Once a target has been driven to criterion:

- **Specificity** = target change minus mean neighbor change (matched for rate and tuning). Prediction: **weak** baseline population coupling gives higher specificity than strong coupling.
- **Spillover vs baseline coupling.** How the rest of the population moves as a function of the target's baseline population coupling, and (N6) of each neighbor's pairwise residual coupling to the target.

Specificity and spillover are never computed on failed targets, so a cell that cannot be hit cannot look "selective".

**Secondary (N6).** Neighbor change (spillover) tracks residual spike-timing coupling to the target at matched tuning similarity, among successful hits.

### How this differs from `covariance`

| | `covariance` | `coupling` |
|---|---|---|
| What is reinforced | A **relationship between two groups** (residual correlation of an ensemble pair, direction by starting alignment) | **One cell's firing** (the target reaches criterion) |
| What is asked | Can the relationship be moved up/down at matched rates? | How does the **rest of the population move** as a function of that cell's baseline population coupling? |
| Where reward lands | On the pair's residual correlation | **On the target cell only, never on spillover** |
| Role of other cells | The two groups are the object of control | Neighbors are read out; their change is an outcome, not a reinforced quantity |

**What this is not.** Not ensemble residual covariance (owned by `covariance`); not four signed co-modulation classes; not a methods footnote under covariance.

## Offline / real-data arm

- **Sessions.** `primary_sessions("dev")`; after lock, `primary_sessions("test")` once.
- **Units.** Default `UnitRule` on A, B, A′; duplicates removed (`dups-v1`). This agent reports the full duplicate-audit table (spillover is most sensitive to duplicates). Secondary: GOOD-only where `BClabel` exists.
- **Rate maps.** Per room, 4 cm bins, Gaussian σ 1.5 bins, min occupancy 0.5 s, from raw 50 ms counts. Skaggs SI recomputed; tuning similarity = same-room map correlation.
- **Population coupling.** Per unit and epoch: Pearson residuals from a Poisson GLM on position, speed, heading (training folds); `c_i` = correlation of unit i’s residual with the summed residual of other selected units >40 µm away (test folds). Rate-normalised spike-triggered population rate (Okun-style) as robustness.
- **Pairwise residual coupling.** Spike-time CCG within ±10 ms, 25 ms interval-jitter corrected (200 surrogates, seed 0); pairs >40 µm apart.
- **Trait stability (selection prerequisite).** Partial Spearman of `c(A)` vs `c(A′)` across units, controlling for log rate, SI, and depth.
- **Spontaneous hit feasibility.** Per candidate target, how often the up / down criterion is met spontaneously in the shortest usable window (enough hits for reward to reinforce); candidates that cannot fire are excluded and counted.
- **Matched sets (design deliverable).** High vs low coupling tercile targets matched on rate (±20%), SI (±20%), and spike-count stability A vs A′ (±20%); count per session.
- **N6 offline proxy.** (Predictor and outcome as below; conditional on spontaneous hits only.)
- **N6 offline proxy (detail).** Partial Spearman: 1 s residual co-modulation vs ms-scale pairwise coupling, controlling for map correlation and rates (predictor from training folds, outcome from test folds).

## Simulation arm (spatial_predictive_RL / hypo sim)

**Doable?** Yes, with current `core.model` / `core.noise` and hyp-local reward gating. No new physiology modules.

### VTA write-in mapping (preferred closed-loop analogue)

Real closed-loop: reward / reinforce when the **target cell** (or its decoded rate) hits criterion, via **VTA electrical or optogenetic stimulation**. Sim analogue = contingent **controller reward** + optional `--rnn_rl_lr` DA-like update to the RNN — same mapping as the other locked hyps.

| Real | Sim analogue | Match? |
|---|---|---|
| VTA stim on target-hit | Contingent reward when target unit’s (noise-added) rate / z-score crosses threshold | Contingent reinforcer — **yes** |
| Plasticity / learning after VTA | `rnn_rl_lr > 0` reshapes RNN; dose `{0, 5e-5, 2e-4}` | Partial DA-like map update — **yes at mechanism level** |
| Electrical vs opto VTA; current/light spread | Collapsed; absent anatomy | **No** |
| Target driven to criterion | Hit success: target's noise-added rate / z-score reaches criterion within budget | Primary outcome — **yes** |
| Single-unit specificity in tissue | Measured among successful hits as target vs non-target rate change on identical replay / paired seeds | Specificity statistic — **yes**; biophysics of stim — **no** |

**Null:** `rnn_rl_lr = 0` → exact bit-identical pre/post replay; selectivity differences that require map write-in must vanish.

### How to implement the write-in / feedback

1. **Networks.** `FIG2_BASE`, seeds 0–19 (pilot 100–104). Shared cohort preferred. Noise `sigma_g = 0.2` (`0` control).
2. **Coupling in the model.** Rate-map residuals on a grid + heading; `c_i` and pairwise `r_ij` as in data (lag 0–1 steps).
3. **Targets.** 64 active units stratified by coupling tercile, rate-matched across terciles.
4. **Contingent reward (VTA analogue).** For each target and direction (up/down), run episodes or windows where reward is delivered **only on the target's own criterion** (its residual/z-scored rate moves in the instructed direction), never on any neighbor's change; allow controller + `rnn_rl_lr` updates. Record **hit success** per target and direction (criterion reached within budget on held-out segments).
5. **H6 sim primary.** Hit success rate (overall and by coupling tercile).
6. **Conditional statistics (successful hits only).** Specificity `S_i = mean_{up,down}(|dz_target| − mean_j |dz_j|)` over successful hits, on held-out trajectory segments; Spearman(`c_i`, `S_i`) across rate-matched successful targets, direction **negative** (weak coupling → higher specificity). Spillover: how the rest of the population moves (`dz_j` for all non-targets) as a function of `c_i`.
7. **N6 sim.** Partial Spearman across non-targets of successful hits, `|dz_j|` vs `r_ij`, controlling for map correlation and rate; direction positive.
8. **Optional non-VTA probe.** Frozen-RNN observation-input optimisation (legacy controllability push). Treat as artificial cortical input, **not** VTA; report separately if used.

## Controls / nulls

| Control / null | Role |
|---|---|
| `dups-v1` + depth exclusion; full audit table | Fake coupling / spillover |
| Rate matched or partialled; rate-normalised variant | Coupling–rate confound |
| Map correlation partialled | Shared tuning |
| Circular shift each unit independently | Destroys coupling, keeps rates → `c`–`S` link must vanish |
| Yoked / shuffled target contingency | Reward without authentic target criterion |
| `rnn_rl_lr = 0` | No DA-like map write-in |
| Random same-norm input patterns (if using input probe) | Chance-level specificity |
| `sigma_g = 0` vs `0.2` | Shared-gain dependence |
| Hit success reported first; specificity and spillover only among successful hits | Success ≠ selectivity; failed targets cannot look selective |
| Reward on target criterion only (reward on spillover forbidden) | Keeps the claim about one cell, not a pattern |

## Primary outcomes

- **Primary (sim and closed-loop): hit success.** Fraction of targets (per direction) driven to criterion within budget, vs yoked / shuffled-contingency / `rnn_rl_lr=0` nulls; reported overall and by baseline-coupling tercile. SESOI for success rate over the yoked null locked at the sim-statistic checkpoint (pilot seeds first). Falsified if targets cannot be driven to criterion beyond the nulls.
- **Conditional (among successful hits): specificity vs baseline coupling.** Mean over seeds of Spearman(`c`, `S`) across successful targets; direction less than 0; SESOI **−0.15**. Falsified if 90% CI lies above −0.15. Not evaluated when too few successful targets per seed (threshold locked at pilot; counted and reported).
- **Conditional (among successful hits): spillover vs baseline coupling.** Population-wide change as a function of the target's baseline coupling, reported descriptively with CIs; N6 below is the pairwise version.
- **Data primary (trait stability).** Partial Spearman `c(A)`–`c(A′)` controlling for rate, SI, depth; direction greater; SESOI **0.30**. Falsified if 90% CI below 0.30.
- **Closed-loop claim (later experiment).** Hit success of single-unit feedback first; then specificity and spillover among successful hits, with N6 on matched neighbors. Offline + sim justify the cell-selection rule; they do not replace the animal experiment.
- **N6.** Sim partial Spearman SESOI **0.10**; data proxy SESOI **0.05**; Holm-corrected within the hyp.

## Deliverables, compute, milestones

- `results.json`, per-session/per-seed tables, `matched_sets.parquet`, duplicate audit.
- Compute: data ~4–8 h wall (jittered CCGs); sim on shared cohort + short reward / eval loops; disk under 10 GB.
- Milestones: (1) setup **[checkpoint]**; (2) data on all dev **[checkpoint]**; (3) sim write-in lock then seeds 0–19 **[checkpoint]**; (4) plan lock **[checkpoint]**; (5) test **[checkpoint]**.
- Analysis plan: not locked. Ownership: does **not** build ensemble covariance. Arms: `primary` (H6), `n6`. Open: SESOI for hit success; minimum successful targets per seed. Deviations: none yet.
