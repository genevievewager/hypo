# Spec: `covariance` (H7, secondary arm N7)

Status: draft for user review. Shared rules: [README](README.md). Branch `hyp/covariance`; code `hypotheses/covariance/`; outputs `runs/covariance/`.

## 1. Hypothesis

**Primary (H7).** The decisive claim (feedback contingent on positive vs negative covariance between two ensembles produces opposite covariance changes at matched mean rates) needs a closed-loop experiment. Testable now: in hippocampal-formation recordings, the residual covariance between two spatially separate ensembles, after position, speed, heading and shared population drive are removed, is a population-level signal that can be read reliably within a window short enough for feedback (about 1 s), survives sorting-like degradation, and, in the model, can be pushed in both directions by an input without changing the ensembles' mean rates.

**Secondary (N7).** The same, for the lead/lag between the two ensembles: a baseline lag asymmetry exists beyond heading-driven sequences, survives timing jitter, and in the model can be shifted at matched rates and matched zero-lag covariance.

## 2. Model-simulation arm (mechanism check)

- **Networks.** `FIG2_BASE` (README section 6), seeds 0-9, unmodified `ratinabox_v11.py` (or the shared cohort if the coordinator provides one). Activity: post-RL frozen replay (`replay_c1_postrl`), 50,000 steps; steps 0-39,899 for optimisation, 40,000-49,999 for evaluation.
- **Ensembles.** Two disjoint random sets of 32 units among units active on at least 5% of steps (seeded per network).
- **Noise.** README recipe with `sigma_g` in {0, 0.2}.
- **Covariance push.** Load the post-RL RNN weights (frozen) and optimise one additive observation-space input pattern `P` (norm budget 10% of the median observation norm), applied as `obs_t + m_t * P` with `m_t` a fixed seeded zero-mean AR(1) modulation (time constant 20 steps). Objective: maximise (or minimise) the residual covariance between ensemble means at W = 20 steps (1 s), with a penalty that keeps each ensemble's mean rate within 5% of baseline. Gradient through the frozen RNN on the replay trajectory.
- **Null / control.** (i) Random patterns of the same norm (100 draws): the chance-level shift. (ii) `sigma_g = 0` vs 0.2: whether the effect depends on shared gain. (iii) `m_t = 0`: no change (sanity).
- **N7 sim.** Same procedure with the objective on lag asymmetry `L` (section 3) at matched rates and with zero-lag covariance constrained within 5% of baseline.
- **Extension needed.** The input-optimisation loop, built on `core.model.load_checkpoint` and `NextStepRNN.forward_step`.

## 3. Real-data arm

- **Sessions.** `primary_sessions("dev")` and, after the lock, `primary_sessions("test")`.
- **Units and ensembles.** Default `UnitRule` (per-epoch rates on A, B, A') and duplicates removed. Per session, take the HF region with the most selected units; sort by depth; E1 = shallowest third, E2 = deepest third, middle third unused; require at least 100 um between E1's deepest and E2's shallowest unit and at least 8 units per ensemble (otherwise the session is excluded and counted). Equalise sizes by dropping the lowest-rate units of the larger ensemble. These fixed projections mimic a BCI readout.
- **Residuals.** Per unit, a Poisson GLM on the room-specific position basis, `log(1 + V)`, `cos HD`, `sin HD`, and shared drive (log of 1 + summed counts of all selected units outside E1 and E2 at t), fit on training folds of `within_epoch_folds`; Pearson residuals `(y - rate) / sqrt(rate)` on test folds. Ensemble signal = mean residual of its units.
- **Windowed covariance.** Non-overlapping windows W in {0.25, 0.5, 1, 2, 4, 8} s within epochs; `c_W(k)` = covariance of the two ensemble signals in window k. Correlation (variance-normalised) is computed alongside.
- **Split-unit reliability.** Split each ensemble into random halves (20 splits, seed 0); `rho(W)` = correlation across windows between `c_W` from (E1a, E2a) and from (E1b, E2b). **Null:** circularly shift both E2 halves together by a random offset of at least 30 s within the epoch (100 shifts); this keeps within-ensemble structure, which alone can make halves agree, and destroys E1-E2 timing. Excess reliability `R(W) = rho(W) - mean rho_null(W)`.
- **Sorting-noise stability** (stand-in for live sorting until LSS replays exist): spike-time jitter (sigma 1, 2, 5 ms), random spike deletion (10, 20, 30%), merging of 10% or 20% of units with a depth neighbour, 5% false spikes copied from a neighbour. Report `R(1 s)` under each, relative to clean.
- **N7 data.** Cross-covariance of the ensemble residual signals at lags 1-4 bins (50-200 ms); `L = (sum C(+tau) - sum C(-tau)) / (sum |C(+tau)| + sum |C(-tau)|)`, computed separately in 8 heading sectors and averaged with equal weights (heading-balanced). Null: the circular-shift distribution of `L`. Reproducibility: `L` in A vs A'. Jitter survival: `L` under spike jitter of 5-25 ms.
- **Train/test.** Residual models by time (folds); confirmation by session.

## 4. Primary statistic and falsification

- **H7 primary (data).** `R(1 s)` per session (excess split-unit reliability of residual covariance at a 1 s window), aggregated per README section 4. Direction: greater. SESOI: 0.10.
- **Expected effect (prior guess).** Modest: residual covariance after shared drive is weak, so `R(1 s)` of about 0.05-0.2, rising with W. The full `R(W)` curve and `W*` (shortest W with `R >= 0.2`) are reported as the design numbers for the closed-loop experiment.
- **H7 falsified (offline part)** if the 90% CI of `R(1 s)` lies below 0.10: two-ensemble covariance is not a reliable short-window signal once behavior and shared drive are removed, and a covariance BCI would be driven by noise or by shared gain. In that case the report gives the shortest W that would work, if any.
- **H7 sim (mechanism).** Per network: `S = min(shift_up, -shift_down)` in units of the baseline SD of `c_W`, at rates within 5%. Supported if mean S over seeds exceeds the 95th percentile of the random-pattern null; falsified if bidirectional shifts at fixed rates are not achievable beyond the null.
- **N7 primary (data).** Per session: `|L|` z-scored against its circular-shift null; direction greater, SESOI z = 1.0; plus sign agreement of `L` between A and A' (reported). Falsified if the 90% CI lies below SESOI, in which case N7 stays a later experiment (as v2 anticipated).

## 5. Confounds and controls

| Confound | Control |
|---|---|
| Shared channels or duplicate templates inflate zero-lag covariance | Depth-separated thirds with at least 100 um gap; `core.units` audit |
| Variance changes masquerade as covariance | Correlation reported alongside covariance; model constraint on rates |
| Within-ensemble structure makes halves agree | Circular-shift null on E2 |
| Shared drive (speed, arousal, global gain) | Speed in GLM; summed rate of other units as covariate; model `sigma_g` 0 vs 0.2 |
| Position-driven co-firing | Room-specific position basis in GLM |
| Theta (no LFP) | 50 ms bins average over theta; acknowledged, not controlled |
| Lead/lag follows running direction (phase-precession-like sequences) | Heading-balanced `L`; per-sector `L` reported |
| Live sorting differs from offline sorting | Degradation suite now; LSS replay when available |

## 6. Deliverables and compute

- `results.json` and `per_session.csv` / `per_seed.csv` for H7 data, H7 sim, N7 data, N7 sim. `R(W)` curves and degradation tables as CSV.
- **Compute (estimates).** Data: CPU, under 3 h wall on 16 workers (the null shifts dominate). Sim: 10 networks from the shared cohort, or about 27 min each if trained here (about 1.2 h wall at four concurrent; README section 6.1); optimisation runs of minutes each on GPU 0 (measured replay peak 0.18 GB, cap 0.4). Disk under 10 GB.

## 7. Analysis plan (locked before test)

Not locked. Fill in at M4: final windows, ensemble rule, SESOIs, exclusions, code entry point and commit.

## 8. Milestones

1. **Setup.** Branch, one dev session: ensembles, residual GLM, `c_W`, reliability, null on 1 session. **[checkpoint]**: ensemble sizes across dev sessions, exclusions.
2. **H7 on dev.** All dev sessions: `R(W)` curves, degradation suite. **[checkpoint]**: proposed primary window and SESOI.
3. **Sim.** Train or obtain networks; covariance push with null; N7 push. Lock sim statistics before seeds 0-9 (pilot seeds 100-104 first). **[checkpoint]**
4. **N7 on dev and plan lock.** Heading-balanced `L`, jitter survival. Write section 7. **[checkpoint: analysis-plan lock]**
5. **Test.** One run on `primary_sessions("test")`. **[checkpoint]**: final report, including the closed-loop design numbers (window, ensemble sizes, expected reliability).

## 9. Interfaces and ownership

- **Uses from `core/`:** `core.start_run`; `core.data.Session` (`binned_counts`, `spike_times`, `positions`, `unit_table`); `core.splits` (`primary_sessions`, `session_meta`, `within_epoch_folds`, `epoch_masks`, `select_units`, `UnitRule`, versions); `core.metrics` (`poisson_nll`, `pseudo_r2` for GLM checks); `core.seed`; `core.disk`.
- **May add:** `hypotheses/covariance/` (e.g. `ensembles.py`, `residuals.py`, `windowcov.py`, `degrade.py`, `lag.py`, `sim/launch.py`, `sim/push.py`, `run_h7.py`, `run_n7.py`, `tests/`, `CORE_REQUESTS.md`, `CHECKPOINTS.md`) and `runs/covariance/`.
- **Does not build** single-unit coupling estimates (owned by `coupling`).
- **Results:** arms `primary` (H7) and `n7`, kinds `data` and `sim`.

## 10. Deviations

None yet.
