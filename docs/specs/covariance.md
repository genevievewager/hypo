# Spec: `covariance` (H7, secondary arm N7)

Status: draft for user review (LOCKED FOUR, 2026-12-07). Shared rules: [README](README.md). Branch `hyp/covariance`; code `hypotheses/covariance/`; outputs `runs/covariance/`. Project-store lock: `docs/hypothesis-direction-revision.md`. VTA↔sim mapping: Project store `docs/four-hypotheses-sim-vta.md`.

## Claim

**Primary (H7).** Residual correlation (or covariance) between two spatially separate ensembles, after behavior and shared drive are removed, can be conditioned **up and down at matched mean rates**.

**Secondary (N7, optional / later).** The same bidirectional control for lead/lag between the two ensembles at matched rates and matched zero-lag covariance. Not required for the lock; keep as a later arm.

**What this is not.** Not four signed co-modulation classes; not synaptic connectivity; not single-cell coupling (owned by `coupling`).

## Offline / real-data arm

- **Sessions.** `primary_sessions("dev")`; after plan lock, `primary_sessions("test")` once.
- **Units and ensembles.** Default `UnitRule` (per-epoch rates on A, B, A′) and duplicates removed (`dups-v1`). Per session, HF region with the most selected units; E1 = shallowest third, E2 = deepest third, middle unused; ≥100 µm between E1’s deepest and E2’s shallowest; ≥8 units per ensemble (else exclude and count). Equalise sizes by dropping lowest-rate units of the larger set. Fixed projections mimic a BCI readout.
- **Residuals.** Per unit, Poisson GLM on room-specific position basis, `log(1+V)`, `cos HD`, `sin HD`, and shared drive (log of 1 + summed counts of selected units outside E1∪E2 at t), fit on training folds of `within_epoch_folds`; Pearson residuals on test folds. Ensemble signal = mean residual of its units.
- **Windowed residual covariance / correlation.** Non-overlapping windows W ∈ {0.25, 0.5, 1, 2, 4, 8} s within epochs; report both covariance and correlation.
- **Split-unit reliability.** Split each ensemble into random halves (20 splits, seed 0); `rho(W)` = correlation across windows of `c_W` from (E1a,E2a) vs (E1b,E2b). **Null:** circularly shift both E2 halves together by ≥30 s within the epoch (100 shifts). Excess reliability `R(W) = rho(W) − mean rho_null(W)`.
- **Sorting-noise stability** (stand-in until LSS replays): spike jitter, deletion, merging, false spikes; report `R(1 s)` under each.
- **Offline deliverable for closed loop.** Shortest W with `R ≥ 0.2`, ensemble sizes, and expected residual-covariance SD — design numbers for a rate-matched bidirectional covariance BCI (tone / reward contingent on residual score).
- **N7 offline (optional).** Heading-balanced lag asymmetry `L` at 1–4 bins; circular-shift null; A vs A′ sign agreement; jitter survival.

## Simulation arm (spatial_predictive_RL / hypo sim)

**Doable?** Yes, in the current hypo stack on `external/spatial_predictive_RL` (commit `64fd0b7`) via `core.model` + `core.noise`, without inventing new physiology.

### VTA write-in mapping (preferred closed-loop analogue)

Real experiments plan **VTA stimulation (electrical or optogenetic)** as the reinforcer when the residual-covariance criterion is met. The sim **cannot** inject VTA light or current. Map that reinforcer onto the **existing reward / dopamine-like pathway**:

| Real | Sim analogue (existing pathway) | Match? |
|---|---|---|
| VTA stim when residual cov hits criterion | Contingent **controller reward** when residual ensemble covariance (on noise-added activity) exceeds / falls below a threshold | Contingent reinforcement tied to a neural criterion — **yes** |
| DA-dependent plasticity after VTA | `--rnn_rl_lr > 0` so reward learning may reshape the RNN (`NextStepRNN`); dose across `{0, 5e-5, 2e-4}` | Weak reward-driven map update — **partial** |
| Electrical vs optogenetic VTA | Not distinguished; both collapse to the same reward write-in | **No** (stim modality absent) |
| Midbrain / VTA anatomy, opsins, current spread | Absent | **No** |
| Spatial goal reward in `FIG2_BASE` | Retarget or gate reward by the **neural covariance criterion** on frozen or closed-loop trajectories (hyp-local extension under `hypotheses/covariance/sim/`); do not add a fake VTA module | Criterion swap on existing reward channel — **yes if implemented carefully** |

**Null that must hold:** `--rnn_rl_lr 0` → post-RL frozen replay bit-identical to pre-RL; any residual-cov change under reward must vanish on the RNN (controller-only learning). That is the sim’s “no DA write-in to the map” control.

### How to implement the write-in / feedback

1. **Networks.** `FIG2_BASE` (README §6), seeds 0–19 (pilot 100–104 for development only). Prefer the shared base cohort once trained; otherwise train locally under `runs/covariance/`. Keep checkpoints that allow post-RL replay (`--checkpoint_every` dividing `max_episodes`).
2. **Readout.** Two disjoint ensembles (e.g. 32 active units each); residual covariance after a simple position/heading (and optional shared-gain) model on noise-added activity (`sigma_g ∈ {0, 0.2}`), W = 20 steps (1 s).
3. **Contingent reward (VTA analogue).** On each evaluation window (or episode), if residual cov is above (UP arm) or below (DOWN arm) a pre-set threshold, deliver the model’s **existing reward** to the controller (and allow `rnn_rl_lr` updates). Matched mean rates: reject or penalise trials where either ensemble’s mean rate drifts >5% from baseline.
4. **Primary sim contrast.** UP vs DOWN vs yoked / rate-only reward schedules on the **same seed** (identical pre-RL network and trajectory pairing). Outcome: bidirectional change in residual cov at rates held within tolerance.
5. **Optional mechanism probe (not the VTA analogue).** Open-loop additive observation-space input optimisation through a **frozen** RNN (legacy “covariance push”). That is closer to a cortical / artificial-input write-in than to VTA; report separately if used; do not call it VTA.

## Controls / nulls

| Control / null | Role |
|---|---|
| Depth gap ≥100 µm; `dups-v1` | Fake zero-lag from shared channels / duplicate templates |
| Behavior + shared-drive GLM residuals | Position, speed, heading, global gain |
| Circular-shift of E2 | Within-ensemble structure alone |
| Correlation alongside covariance; rate-matched / 5% rate band | Variance or rate masquerading as cov |
| Yoked / rate-only / shuffled-contingency reward | Arousal or reward timing without cov criterion |
| `rnn_rl_lr = 0` | Exact null: no DA-like map write-in |
| `sigma_g = 0` vs `0.2` | Shared-gain dependence |
| Random / scrambled ensembles (secondary) | Specificity to true depth-separated pair |
| Heading-balanced `L` (N7) | Running-direction sequences |

## Primary outcomes

- **Offline primary.** Per session: `R(1 s)` (excess split-unit reliability of residual covariance). Direction: greater. SESOI: **0.10**. Full `R(W)` curve and `W*` (shortest W with `R ≥ 0.2`) are design deliverables, not substitutes for the closed-loop claim.
- **Sim / closed-loop primary (claim-level).** Bidirectional change in residual ensemble covariance (or correlation) at **matched mean rates**, vs yoked / rate-only controls; UP and DOWN both exceed their nulls. SESOI locked at the sim-statistic checkpoint (pilot seeds first).
- **Falsify offline** if 90% CI of `R(1 s)` lies below 0.10 (no reliable short-window residual cov signal).
- **Falsify sim claim** if bidirectional rate-matched shifts are not achievable beyond yoked / `rnn_rl_lr=0` / random-contingency nulls.
- **N7.** `|L|` z vs circular-shift null; SESOI z = 1.0 (optional arm).

## Deliverables, compute, milestones

- `results.json` + `per_session.csv` / `per_seed.csv` for data and sim; `R(W)` and degradation tables.
- Compute: data CPU under ~3 h wall on 16 workers; sim uses shared cohort or ~27 min/seed (README §6.1); disk under 10 GB.
- Milestones: (1) setup one session **[checkpoint]**; (2) H7 on all dev **[checkpoint]**; (3) sim write-in pilot → lock sim statistic → seeds 0–19 **[checkpoint]**; (4) optional N7 + plan lock **[checkpoint]**; (5) one test run **[checkpoint]**.
- Analysis plan (section fill-in before test): not locked. Ownership: does **not** build single-unit coupling. Arms: `primary` (H7), `n7`. Deviations: none yet.
