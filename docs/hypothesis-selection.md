# Hippocampal BCI project: selection of 5 of 10 hypotheses

## Names (cross-reference)

The five picks are now named by one word in code, folders and branches (`hypotheses/<word>/`, branch `hyp/<word>`, `runs/<word>/`). This document keeps the original H# ids and the v1 reasoning; the current set was revised in `docs/hypothesis-selection-v2.md`, where `goalshift` (H2) was replaced by `context` (N1) and four new hypotheses became secondary arms. Per-hypothesis specs: `docs/specs/`.

| Id | Name | Tests | Secondary arm |
|---|---|---|---|
| H8 | `prediction` | A causal dynamics model predicts upcoming spikes beyond static temporal filtering | N8: the next-state map changes at matched current state (context; pre/post-RL) |
| H4 | `transitions` | Natural-order A to B transitions versus the B to A control | N4: flipping the goal flips the direction advantage |
| H7 | `covariance` | Bidirectional covariance control of two ensembles | N7: lead/lag at matched rates and matched zero-lag covariance |
| H6 | `coupling` | Population coupling predicts selective single-cell control | N6: spillover follows residual spike-timing coupling |
| N1 | `context` | Learnability of a fixed target depends on its alignment with the current context's manifold | none |
| H2 | `goalshift` (replaced; first alternate) | A new goal changes state selection before representation geometry | n/a |

Below, "H2" refers to the former fifth pick. It is no longer an active agent.

## Selection

| Rank | Hypothesis | One-line role |
|---|---|---|
| 1 | H8 Causal dynamics model predicts future spikes | Runs on data and pipeline the lab already has; supplies the decoder and state space the other picks need |
| 2 | H4 Natural-order transitions are easier to control | Closest to the lab's science: representation versus computation |
| 3 | H7 Bidirectional two-ensemble covariance control | Dissertation central experiment; the complement to H4 |
| 4 | H6 Population coupling predicts selective single-cell control | First selective closed-loop result |
| 5 | H2 A new goal first changes state selection | Directly supported by the model; the cheapest simulation-first pick |

Alternate (first in line if one pick fails): **H1** (manifold constrains learning). It scored level with H2 and H6 and is mostly absorbed into the H4/H7 design work (see Dependencies).

Ranking is by total score, ties broken by the platform guidance in the input file. Execution order differs (see Sequencing).

## What the model repo supports

I read `spatial_predictive_RL` (cloned read-only to `/home/gmwager/tmp/spatial_predictive_RL`; code under `code/model`, `code/lib`, `code/external`, cached results under `results/aggregate` and `data/`).

- **Architecture.** `NextStepRNN` is a recurrent ReLU network with a sparse-bias nonlinearity, divisive inhibition, a slow trace `b`, and action input. It is trained to predict the next observation. A separate `Controller` (actor-critic, goal-conditioned) reads the RNN hidden state `h`. Reward-driven RL updates reshape the map only weakly (`rnn_rl_lr`, `pred_loss_weight`), and the paper's thesis is that reward changes map use and map structure through distinct mechanisms. This representation/controller split is exactly what H2 and H4 need.
- **Protocols already implemented.** Three simulators: `ratinabox_v11.py` (fixed goal, random-walk and goal-conditioned probes, frozen-weight replay), `ratinabox_relocation.py` (reward moves A to B at a chosen cycle), and `ratinabox_extinction.py` (reward omission). Probes run with frozen weights on fixed trajectories, which is the model's version of feedback-free probes. Cohorts are 50+ matched seeds with deterministic seed-indexed drivers.
- **Analyses.** Place-field and Skaggs-information tables, field-centre shifts toward reward, a successor-representation comparison, occupancy-matched estimators, and reanalyses of two public datasets (Krishnan 2022, Sosa 2025 reward-relocation CA1 imaging).
- **Direct support.** H2 (relocation plus frozen-weight probes plus the representation/controller split) and H8 (a predictive recurrent model whose hidden dynamics can be compared against static latents; the real-data side is the lab's own Kilosort/LSS outputs).
- **What it lacks.** There are no spikes: `h` is a deterministic, noise-free rate vector in a 32x32 grid arena. There is no theta, no sleep or replay as a physiological state (replay is a frozen-trajectory probe), no BCI feedback loop or learning of a readout, no latency or sorting stage, and no unit-tracking or drift. Any pick that needs a spiking layer, a simulated animal learning a BCI mapping, or recording-stage noise requires extending it. The lab's existing end-to-end BCI simulation tooling (static vs dynamical representations, causal decoders under real-time constraints) is the natural place to add that.

## Scoring

Scale 1 to 5, equal weights. T = human translation, M = fit to the computational model, E = fit to experimental abilities (read-side strong, closed-loop and behavior sync less established), F = feasibility in one year.

| H | T | M | E | F | Total | Notes |
|---|---|---|---|---|---|---|
| H8 | 4 | 4 | 5 | 5 | 18 | Offline, existing data; dynamical decoders are the standard BCI route |
| H4 | 4 | 5 | 3 | 3 | 15 | Model separates representation from computation; needs state definition and feedback |
| H7 | 5 | 4 | 3 | 3 | 15 | Covariance control is the most BCI-relevant of the set; ensemble covariance is simulable in `h` |
| H1 | 4 | 3 | 3 | 4 | 14 | Simulation-first design, short closed-loop test; model has no manifold analysis yet |
| H2 | 3 | 5 | 3 | 3 | 14 | Simulable now; real test needs frozen decoder plus interleaved probes |
| H6 | 3 | 3 | 4 | 4 | 14 | Closest to the lab's live-sorter skills; single-unit rate control is the smallest closed-loop step |
| H5 | 4 | 4 | 2 | 3 | 13 | Goal-conditioned model fits; needs an open-field decoder and goal cues, no Lai-style rig yet |
| H3 | 4 | 2 | 2 | 2 | 10 | Needs multi-day unit tracking and a mature closed-loop first; a later study |
| H9 | 3 | 2 | 3 | 2 | 10 | Model has no theta; needs LFP sync and a two-destination task |
| H10 | 3 | 2 | 1 | 2 | 8 | Needs in-event replay detection with measured latency and sleep closed loop; hardest, but not impossible in a year |

Nothing was dropped for being impossible. H10 is the one closest to that line. H5, H3, H9 and H10 are held as follow-on work, not discarded.

## The five picks

### 1. H8: causal dynamics beats matched static prediction of future spikes
- **Establishes first:** whether hippocampal population spiking has temporal structure beyond measured behavior that a causal decoder can exploit. Separating future-spike prediction from position decoding is the key control: a position-only gain is engineering, a future-spike gain after conditioning on behavior is science.
- **Extra work:** an LDS (and a matched causal-filter static latent model) implementation; behavioral covariates synchronized to spikes (a stated gap); contiguous held-out splits; latency matching. On the model side, run the same comparison on `h` from the RNN (noise-added, spike-sampled) to give an expected effect size and a positive control.
- **Why top:** the only pick needing no new animal work; it yields the state-space model H4, H7 and H6 rely on.

### 2. H4: natural-order transitions are easier to control than reverse
- **Establishes first:** that spontaneous transition rates between hippocampal states are asymmetric (A to B vs B to A) at matched state occupancy in a defined behavioral epoch, and that this asymmetry is predicted by a recurrent dynamical model. This is a read-side result before any feedback.
- **Extra work:** a state definition on recorded spikes (from H8's latent space); a spiking layer on the RNN so asymmetry can be measured and ablated (`W_rec` shuffle or ablation, reversed-action control); a simulated BCI learner (readout trained by reward on a chosen A to B vs B to A mapping) to predict the learning-speed gap; then a closed-loop test with equal cue structure and feedback delay for both mappings.
- **Why it stays high:** the recurrent predictive structure gives a concrete mechanism for natural order; the missing closed-loop learner is extra work, not a barrier.

### 3. H7: bidirectional covariance control at matched mean rates
- **Establishes first:** the shortest window and projection that give a stable covariance estimate with live-sorted units, and that the covariance signal is not a position, speed or shared-drive artifact. Then the contingent-feedback result with yoked and rate-only controls.
- **Extra work:** two ensembles with fixed projections, rate-model baselines, covariance estimation over multiple bins, replay of existing recordings through LSS (already within the lab's skills), absolute acquisition-to-feedback latency measurement (not yet done), and a simulation that shows covariance can be shifted at fixed rates in a population like `h`.- **Note:** covariance control is a distinct milestone from rate control (H6); do not treat H6 success as evidence for H7.

### 4. H6: population coupling predicts selective single-cell control
- **Establishes first:** that contingent feedback selectively changes a targeted unit relative to simultaneously recorded non-target units, with specificity reported separately from reward success. This is the lab's first selective closed-loop result and a cell-selection rule for later work.
- **Extra work:** coupling estimates from baseline spikes after removing position and speed, matched cell sets (rate, waveform stability, place-field strength), bidirectional high/low cues, closed-loop latency characterization. Simulation: compute coupling of `h` units and test whether the rule is expected to work in the RNN, which supplies the null.
- **Why not higher:** the model fit is the weakest of the five. It earns its rank through experimental feasibility and its role as a stepping stone.

### 5. H2: a new goal first changes which state is selected
- **Establishes first:** in simulation, that after a reward reversal the controller output changes before the recurrent map geometry does. The relocation simulator and frozen-weight probes already contain this split, and Sosa 2025 gives a public CA1 relocation dataset (imaging, not Neuropixels) to compare against. Experimentally, a frozen-decoder check on two familiar states with interleaved feedback-free probes.
- **Extra work:** define two familiar states and their decoder in a spiking-compatible form; time-resolved controller-vs-map readout from the model (current analyses compare pre/post snapshots per cycle, not within-session timing); the reward-reversal protocol in animals.
- **Why last:** its translation value is lowest of the five, but it is the cheapest to bring to a result and it ties the model to the experiments.

## Dependencies and sequencing

- H8 first: it provides the latent state space and causal decoder used to define states for H4, to estimate covariance windows for H7, and to give prediction baselines for H6 and H2.
- H4 and H7 share the state-definition and projection machinery. H7 additionally needs the latency measurement; H4 additionally needs the transition catalogue.
- H6 should run before H7 in animals. It is the smaller closed-loop step and exercises the contingent-feedback, yoked-control and latency pipeline that H7 reuses.
- H1 is nearly free once H4 and H7 are set up: manifold fitting and within- vs outside-manifold mappings use the same tools, so it can run as a short side experiment.
- H2's simulation needs only model extensions; its animal arm should follow H6 because it needs a frozen decoder.
- Suggested order: H8, then H6 (H2 simulation in parallel), then H4 and H7. H4 transition identification can start during H8 on existing recordings.

## Main risk

The model is rate-based and deterministic, so its predictions for H4, H6 and H7 are mechanism checks until a spiking layer and noise are added. Closed-loop operation, behavior-spike sync and absolute latency are the lab's least established abilities; H6 is where they get settled, and H4, H7 and H2 inherit the risk.
