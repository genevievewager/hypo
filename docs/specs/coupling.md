# Spec: `coupling` (H6, secondary arm N6)

Status: draft for user review. Shared rules: [README](README.md). Branch `hyp/coupling`; code `hypotheses/coupling/`; outputs `runs/coupling/`.

## 1. Hypothesis

**Primary (H6).** Among units matched for rate, waveform stability and spatial tuning, weakly population-coupled units can be driven more selectively (larger target change relative to non-targets) than strongly coupled units. The decisive test is a closed-loop single-unit feedback session; it is out of scope here. Testable now: (a) in the model, population coupling predicts input-driven selectivity, with weak coupling giving higher specificity; (b) in the data, population coupling is a stable unit trait (A vs A') that is not reducible to rate or tuning, which a cell-selection rule requires, and enough matched high/low-coupling target sets exist per session to run the experiment.

**Secondary (N6).** Spillover from driving a target onto non-targets follows their residual spike-timing coupling to the target, at matched tuning similarity. Testable now in the model (input-driven spillover) and offline as a proxy: millisecond-scale residual coupling predicts slow (1 s) co-modulation of a pair beyond tuning similarity.

## 2. Model-simulation arm

- **Networks.** `FIG2_BASE` (README section 6), seeds 0-9 (or the shared cohort). Activity: post-RL frozen replay, 50,000 steps; steps 0-39,899 for estimation and optimisation, 40,000-49,999 for evaluation. Noise per README (`sigma_g = 0.2`; `sigma_g = 0` as a control).
- **Coupling in the model.** Per unit: a rate-map model on the 32x32 grid plus heading (training segment); Pearson residuals; population coupling `c_i` = correlation of unit i's residual with the summed residual of all other active units; pairwise residual coupling `r_ij` = residual correlation at lag 0-1 steps.
- **Controllability.** Per network, 64 target units (active on at least 5% of steps), stratified by coupling tercile and matched on mean rate across terciles. For each target, optimise one additive observation-space input pattern `P` (norm budget 5% of the median observation norm) through the frozen RNN to raise, and separately to lower, the target's mean rate. On the evaluation segment: `dz_k` = rate change of unit k in units of its baseline SD; specificity `S_i = mean over up/down of (|dz_target| - mean over non-targets |dz_j|)`.
- **H6 sim statistic.** Per network: Spearman correlation between `c_i` and `S_i` across targets (rate-matched). Direction: negative.
- **N6 sim statistic.** Per network: partial Spearman correlation across non-targets between `|dz_j|` and `r_ij`, controlling for rate-map correlation with the target and for rate. Direction: positive.
- **Null / controls.** Coupling recomputed after circularly shifting each unit's activity independently (destroys coupling, keeps rates): the correlation with `S` must vanish. Random patterns of the same norm give chance-level specificity. `sigma_g = 0` shows how much the effect depends on shared gain.
- **Extension needed.** Input optimisation loop through the frozen RNN, built on `core.model.load_checkpoint` and `NextStepRNN.forward_step`.

## 3. Real-data arm

- **Sessions.** `primary_sessions("dev")`; `primary_sessions("test")` after the lock.
- **Units.** Default `UnitRule` (per-epoch rates on A, B, A'), duplicates removed with `core.units` (this agent reports the full duplicate audit table, since spillover is the most sensitive to duplicates). Secondary: GOOD-only units where `BClabel` exists.
- **Rate maps.** Per room, 4 cm bins, Gaussian smoothing sigma 1.5 bins, minimum occupancy 0.5 s, valid bins only, from raw 50 ms counts (not the CSV tuning metrics). Spatial information (Skaggs) recomputed from these maps. Tuning similarity = map correlation in the same room (works for grid cells, unlike peak distance).
- **Population coupling.** Per unit and epoch: residuals from a Poisson GLM on position basis, speed, heading (training folds of `within_epoch_folds`); `c_i` = correlation between the unit's Pearson residual and the summed residual of all other selected units more than 40 um away in depth (test folds). A rate-normalised spike-triggered population rate (Okun 2015) is computed as a robustness variant.
- **Pairwise residual coupling.** Spike-time cross-correlogram within +-10 ms, jitter-corrected (25 ms interval jitter, 200 surrogates, seed 0), normalised by the geometric mean rate; pairs more than 40 um apart.
- **Matched sets (design deliverable).** Candidate targets with a high-coupling and a low-coupling member (top vs bottom tercile of `c` in A) matched on rate (within 20%), spatial information (within 20%), and spike-count stability across A and A' (within 20%); count per session.
- **N6 offline proxy.** For pairs, 1 s co-modulation = correlation of 1 s binned residual rates (test folds); predictor = pairwise ms coupling from training folds; partial Spearman controlling for map correlation and rates.
- **Train/test.** By time within session (folds; A vs A'); by session for confirmation.

## 4. Primary statistic and falsification

- **H6 sim (core prediction).** Mean over networks of Spearman(`c`, `S`); direction less than 0; SESOI -0.15. **Falsified** if the 90% CI lies above -0.15 (coupling does not predict selectivity even in the model, so it is not a principled selection rule).
- **H6 data primary (trait stability).** Per session: partial Spearman across units between `c(A)` and `c(A')`, controlling for log rate in A and A', spatial information in A, and depth. Aggregated per README section 4. Direction: greater. SESOI: 0.30. **Falsified** if the 90% CI lies below 0.30: coupling is not a stable trait beyond rate and tuning, so it cannot select cells for a later session.
- **Expected effects (prior guesses).** Data: high, partial rho about 0.5-0.8 (population coupling was stable across conditions in cortex). Sim: moderate negative, about -0.2 to -0.4.
- **N6.** Sim: mean partial Spearman over networks, direction greater, SESOI 0.10. Data proxy: per-session partial Spearman, direction greater, SESOI 0.05. Holm-corrected with the other secondary statistics.

## 5. Confounds and controls

| Confound | Control |
|---|---|
| Duplicate templates produce fake coupling and spillover | `core.units` audit plus depth-distance exclusion; audit table reported |
| Coupling correlates with firing rate | Rate partialled out (data); rate-matched terciles (model); rate-normalised variant |
| Coupling reflects shared tuning | Position/speed/heading residuals; map correlation partialled out |
| Shared gain or arousal | Model `sigma_g` 0 vs 0.2; acknowledged for the experiment (yoked controls there) |
| Reward-success vs specificity | Specificity reported separately from target change |
| Waveform stability not measurable per epoch | Spike-count stability and `ContamPct` as proxies; flagged as a limitation |
| Model input is not a BCI learner | Stated limitation: the model shows what the network permits, not what an animal learns |

## 6. Deliverables and compute

- `results.json` and `per_session.csv` / `per_seed.csv` for H6 sim, H6 data, N6 sim, N6 data proxy. A per-session matched-set table (`runs/coupling/<run-id>/matched_sets.parquet`) and duplicate audit table.
- **Compute (estimates).** Data: CPU; jittered CCGs dominate (pairs x 200 surrogates), about 4-8 h wall on 16 workers for dev. Sim: 10 networks from the shared cohort, or about 27 min each if trained here (about 1.2 h wall at four concurrent; README section 6.1); then 64 targets x 2 directions x 10 networks of short optimisations on GPU 0 (measured replay peak 0.18 GB, cap 0.4). Disk under 10 GB.

## 7. Analysis plan (locked before test)

Not locked. Fill in at M4: coupling variant, map parameters, matching tolerances, SESOIs, code entry point and commit.

## 8. Milestones

1. **Setup.** Branch, one dev session: rate maps, GLM residuals, `c_i`, duplicate audit. **[checkpoint]**: duplicate counts, coupling distribution.
2. **Data on dev.** Trait stability on all dev sessions, pairwise CCG coupling, matched-set counts, N6 proxy (exploratory). **[checkpoint]**
3. **Sim.** Networks; controllability optimisation on pilot seeds 100-104; lock sim statistics; seeds 0-9. **[checkpoint]**: H6 and N6 sim results.
4. **Plan lock.** Write section 7 for the data test. **[checkpoint: analysis-plan lock]**
5. **Test.** One run on `primary_sessions("test")`. **[checkpoint]**: final report with recommended cell-selection rule and set counts for the closed-loop session.

## 9. Interfaces and ownership

- **Uses from `core/`:** `core.start_run`; `core.data.Session` (`binned_counts`, `spike_times`, `positions`, `unit_table`); `core.splits` (`primary_sessions`, `session_meta`, `within_epoch_folds`, `epoch_masks`, `select_units`, `UnitRule`, versions); `core.metrics` (`pseudo_r2`, `poisson_nll`); `core.seed`; `core.disk`.
- **May add:** `hypotheses/coupling/` (e.g. `ratemaps.py`, `popcoupling.py`, `ccg.py`, `matching.py`, `sim/launch.py`, `sim/control.py`, `run_h6.py`, `run_n6.py`, `tests/`, `CORE_REQUESTS.md`, `CHECKPOINTS.md`) and `runs/coupling/`. Duplicates come from `core.units`; changes to the audit go through `CORE_REQUESTS.md`.
- **Does not build** ensemble covariance (owned by `covariance`).
- **Results:** arms `primary` (H6) and `n6`, kinds `data` and `sim`.

## 10. Deviations

None yet.
