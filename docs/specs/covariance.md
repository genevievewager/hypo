# Spec: `covariance` (H7, secondary arm N7)

Status: draft for user review (LOCKED FOUR, 2026-12-07; revised 2026-12-17 with user decisions). Shared rules: [README](README.md). Branch `hyp/covariance`; code `hypotheses/covariance/`; outputs `runs/covariance/`. Project-store lock: `docs/hypothesis-direction-revision.md`. VTA↔sim mapping: Project store `docs/four-hypotheses-sim-vta.md`.

**Run order.** `covariance` is the **first hypothesis to run in simulation** (see [README](README.md) §11). Its feasibility gate and sim write-in pilot come before the other three start sim work.

## Claim

**Primary (H7).** The residual correlation between two groups of cells (an "ensemble pair"), after position, speed, heading and shared drive are removed, can be conditioned **in both directions at matched mean rates**: pairs that start out aligned can be pushed apart, and pairs that start out less aligned can be pulled together.

**Ensembles are defined by categorical activity patterns, not by probe depth.** A group is the set of units that share a discrete activity pattern. We start with the simplest such pattern, the **place field**: an ensemble is the unit (or small group of units) that fires in one place field, and a pair is two such ensembles. Later arms may use other categories (e.g. cell type, behavior-linked groups); the closed-loop logic is the same. Depth is kept only as an optional anatomical covariate and is not a selection rule.

**Why pairs need limited overlap.** If two place fields do not overlap at all, the animal is never in both fields at once and there is no shared activity to shift. If they overlap fully, they are the same ensemble. So a pair is eligible only when the fields overlap partially (a band, e.g. rate-map correlation or area overlap strictly between a floor and a ceiling; exact band is a placeholder locked on dev sessions).

**Direction rule.**

- Pair starts **more aligned** (overlapping; baseline residual correlation above the eligible-pair median, with place-field overlap reported alongside): the target is to **separate** them (DOWN, lower residual correlation).
- Pair starts **less aligned**: the target is to **merge** them (UP, higher residual correlation).

**Closed-loop score.** Residual **correlation**, after removing position, speed, heading and shared drive. Raw covariance is reported only as a secondary outcome (it mixes in variance and rate changes). **Matched mean rates must hold for both groups**: neither ensemble's mean rate may drift from baseline outside the rate band (default 5%).

**Secondary (N7, optional / later).** The same bidirectional control for lead/lag between the two ensembles at matched rates and matched zero-lag correlation. Not required for the lock.

**What this is not.** Not four signed co-modulation classes; not synaptic connectivity; not single-cell coupling (owned by `coupling`, which reinforces one cell, not a relationship between two groups; see the comparison in [`coupling.md`](coupling.md)).

## Offline / real-data arm

- **Sessions.** `primary_sessions("dev")`; after plan lock, `primary_sessions("test")` once.
- **Unit eligibility.** Default `UnitRule` (`units-v1`; per-epoch rates on A, B, A′) and duplicates removed (`dups-v1`), plus **well-isolated units only**: high F1 agreement between the offline sort and a **live-sorting-matched Kilosort** sort (the sort a real-time BCI could actually reproduce). The F1 threshold is a **placeholder to confirm** (for example F1 ≥ 0.8) and must be fixed on dev sessions before test. Where F1 is not yet available for a session, use `BClabel == GOOD` as a stand-in and report it as the unit filter.
- **Place-field pairs.** Per room, 4 cm bins, Gaussian σ 1.5 bins, min occupancy 0.5 s, from raw 50 ms counts. Define each unit's field(s) from the rate map (training folds only). Candidate ensembles: units sharing a field location (cluster by field centre, within a radius locked on dev). Eligible pairs: partial overlap band (above). Equalise group sizes by dropping lowest-rate units of the larger group; minimum group size is a placeholder (e.g. ≥ 3 units; single-unit pairs allowed as the smallest case with time-split reliability, below).
- **Residuals.** Per unit, Poisson GLM on room-specific position basis, `log(1+V)`, `cos HD`, `sin HD`, and shared drive (log of 1 + summed counts of selected units outside the pair at t), fit on training folds of `within_epoch_folds`; Pearson residuals on test folds. Ensemble signal = mean residual of its units.
- **Windowed residual correlation.** Non-overlapping windows W ∈ {0.25, 0.5, 1, 2, 4, 8} s within epochs; report correlation (primary) and covariance (secondary).
- **Direction assignment.** Per eligible pair, baseline residual correlation relative to the session median of eligible pairs sets its direction (more aligned → DOWN target; less aligned → UP target). Report the count of pairs per direction per session.
- **Feasibility gate (offline).** Before any closed-loop work, ask two plain questions and answer them per session:
  1. **Can the criterion fire often enough?** In the shortest window under consideration, how many times per minute does the residual-correlation criterion for each direction (UP: above the pair's baseline by a set margin; DOWN: below by a set margin) occur spontaneously, with both groups' rates inside the rate band? There must be enough spontaneous hits that a reward schedule has something to reinforce (placeholder: at least about 6 criterion events per minute per direction; lock on dev).
  2. **Is the residual signal repeatable above chance in short windows?** Split each ensemble into random halves (20 splits, seed 0); `rho(W)` = correlation across windows of the residual correlation computed from (E1a, E2a) against (E1b, E2b). For single-unit groups, split by alternating windows instead. **Null (shuffle):** circularly shift both E2 halves together by at least 30 s within the epoch (100 shifts). Excess repeatability `R(W) = rho(W) − mean rho_null(W)`. `R = 0` means the signal is no more repeatable than a shuffle; larger values mean the same pair gives the same residual correlation from independent halves of the cells. The SESOI (0.10) is a **placeholder** for "repeatable enough that a threshold criterion is right more often than a coin flip under realistic window counts"; it is to be calibrated on dev from the simulated hit precision at that `R`.
  - **Gate passes** for a session if both hold. Design deliverable: shortest W meeting both, ensemble sizes, expected SD of residual correlation, and criterion margins.
- **Sorting-noise stability** (stand-in until live-sorting replays): spike jitter, deletion, merging, false spikes; report `R(1 s)` and criterion rate under each.
- **N7 offline (optional).** Heading-balanced lag asymmetry `L` at 1–4 bins; circular-shift null; A vs A′ sign agreement; jitter survival.

## Simulation arm (spatial_predictive_RL / hypo sim)

**Doable?** Yes, in the current hypo stack on `external/spatial_predictive_RL` (commit `64fd0b7`) via `core.model` + `core.noise`, without inventing new physiology. **This is the first hypothesis to be run in simulation.**

### VTA write-in mapping (preferred closed-loop analogue)

Real experiments plan **VTA stimulation (electrical or optogenetic)** as the reinforcer when the residual-correlation criterion is met. The sim **cannot** inject VTA light or current. Map that reinforcer onto the **existing reward / dopamine-like pathway**:

| Real | Sim analogue (existing pathway) | Match? |
|---|---|---|
| VTA stim when residual corr hits criterion | Contingent **controller reward** when residual ensemble correlation (on noise-added activity) is beyond the direction's threshold | Contingent reinforcement tied to a neural criterion — **yes** |
| DA-dependent plasticity after VTA | `--rnn_rl_lr > 0` so reward learning may reshape the RNN (`NextStepRNN`); dose across `{0, 5e-5, 2e-4}` | Weak reward-driven map update — **partial** |
| Electrical vs optogenetic VTA | Not distinguished; both collapse to the same reward write-in | **No** (stim modality absent) |
| Midbrain / VTA anatomy, opsins, current spread | Absent | **No** |
| Spatial goal reward in `FIG2_BASE` | Retarget or gate reward by the **neural correlation criterion** on frozen or closed-loop trajectories (hyp-local extension under `hypotheses/covariance/sim/`); do not add a fake VTA module | Criterion swap on existing reward channel — **yes if implemented carefully** |

**Null that must hold:** `--rnn_rl_lr 0` → post-RL frozen replay bit-identical to pre-RL; any residual-correlation change under reward must vanish on the RNN (controller-only learning). That is the sim's "no DA write-in to the map" control.

### How to implement the write-in / feedback

1. **Networks.** `FIG2_BASE` (README §6), seeds 0–19 (pilot 100–104 for development only). Prefer the shared base cohort once trained; otherwise train locally under `runs/covariance/`. Keep checkpoints that allow post-RL replay (`--checkpoint_every` dividing `max_episodes`).
2. **Ensembles in the model.** Model units with place fields in the model's arena (rate maps from pre-RL replay); pick pairs with partial field overlap in the same band as the data arm. Assign direction by baseline alignment as in the data arm (aligned → DOWN, less aligned → UP). Residuals after a position/heading (and optional shared-gain) model on noise-added activity (`sigma_g ∈ {0, 0.2}`), W = 20 steps (1 s).
3. **Contingent reward (VTA analogue).** On each evaluation window (or episode), deliver the model's **existing reward** to the controller (and allow `rnn_rl_lr` updates) when residual correlation moves past the threshold in the pair's target direction. **Matched mean rates:** reject or penalise windows where either group's mean rate drifts >5% from baseline.
4. **Primary sim contrast.** Direction-assigned (aligned → separate; less aligned → merge) vs yoked / rate-only reward schedules on the **same seed** (identical pre-RL network and trajectory pairing). Also run the reversed direction as a specificity control. Outcome: change in residual correlation toward the target direction at rates held within tolerance.
5. **Optional mechanism probe (not the VTA analogue).** Open-loop additive observation-space input optimisation through a **frozen** RNN (legacy "covariance push"). That is closer to a cortical / artificial-input write-in than to VTA; report separately if used; do not call it VTA.

## Controls / nulls

| Control / null | Role |
|---|---|
| `dups-v1`; F1 isolation filter | Fake zero-lag from duplicate templates or poorly sorted units |
| Depth (optional covariate; report units within 40 µm of the partner group) | Shared-channel artefacts, now handled by duplicates + isolation rather than a depth gap |
| Behavior + shared-drive GLM residuals | Position, speed, heading, global gain |
| Circular-shift of E2 | Within-ensemble structure alone |
| Correlation alongside covariance; rate-matched / 5% rate band on both groups | Variance or rate masquerading as correlation change |
| Yoked / rate-only / shuffled-contingency reward | Arousal or reward timing without a correlation criterion |
| Reversed-direction reward (aligned pairs merged, less-aligned pairs separated) | Specificity of the direction rule |
| `rnn_rl_lr = 0` | Exact null: no DA-like map write-in |
| `sigma_g = 0` vs `0.2` | Shared-gain dependence |
| Random / scrambled pairings matched on field overlap (secondary) | Specificity to the actual place-field pairs |
| Heading-balanced `L` (N7) | Running-direction sequences |

## Primary outcomes

- **Offline feasibility gate (design, not the claim).** Per session: the criterion fires often enough in both directions, and `R(1 s)` (excess repeatability above shuffle) with direction greater and SESOI **0.10** (placeholder to calibrate on dev). Full `R(W)` curve and `W*` (shortest W passing both gate conditions) are design deliverables, not substitutes for the closed-loop claim.
- **Sim / closed-loop primary (claim-level).** Change in residual ensemble **correlation** toward the assigned direction (separate for aligned pairs, merge for less-aligned pairs) at **matched mean rates for both groups**, vs yoked / rate-only controls; both directions exceed their nulls. SESOI locked at the sim-statistic checkpoint (pilot seeds first). Raw covariance change is secondary.
- **Falsify offline gate** if the 90% CI of `R(1 s)` lies below 0.10, or the criterion cannot fire often enough with both rates inside the band (no feasible short-window residual signal to reinforce).
- **Falsify sim claim** if rate-matched shifts in the assigned direction are not achievable beyond yoked / `rnn_rl_lr=0` / reversed-direction nulls.
- **N7.** `|L|` z vs circular-shift null; SESOI z = 1.0 (optional arm).

## Deliverables, compute, milestones

- `results.json` + `per_session.csv` / `per_seed.csv` for data and sim; `R(W)`, criterion-rate and degradation tables; eligible pair list with direction assignment.
- Compute: data CPU under ~3 h wall on 16 workers; sim uses shared cohort or ~27 min/seed (README §6.1); disk under 10 GB.
- Milestones: (1) setup one session **[checkpoint]**; (2) feasibility gate on all dev **[checkpoint]**; (3) sim write-in pilot (first of the four hypotheses in sim) → lock sim statistic → seeds 0–19 **[checkpoint]**; (4) optional N7 + plan lock **[checkpoint]**; (5) one test run **[checkpoint]**.
- Analysis plan (section fill-in before test): not locked. Ownership: does **not** build single-unit coupling. Arms: `primary` (H7), `n7`. Deviations: none yet. **Open placeholders to confirm:** F1 isolation threshold; place-field overlap band; criterion-rate minimum; SESOI 0.10 calibration; minimum group size.
