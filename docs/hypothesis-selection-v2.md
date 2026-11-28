# Hypothesis selection v2: ten new hypotheses (N1-N10) against the current five

Inputs: `internal/new-hypotheses-v2.md` (N1-N10), `internal/hypothesis-input.md` (lab context), `docs/hypothesis-selection.md` (v1 scoring), `docs/data-notes.md`, the model clone `external/spatial_predictive_RL`, and a read-only survey of `/data/ecephys/Shai_Daniel_12032026` (73 sessions). Assessment only; no code.

## Decision in brief

| Final | Name | Content | Source |
|---|---|---|---|
| 1 | `prediction` | Causal dynamics beats static prediction; **plus N8 offline/sim arm**: does the next-state map change at matched current state? | H8 + N8 |
| 2 | `transitions` | Natural-order A to B vs B to A; **plus N4 arm**: does flipping the goal flip the direction advantage? | H4 + N4 |
| 3 | `covariance` | Bidirectional two-ensemble covariance at matched rates; **plus N7 arm**: lead/lag at matched zero-lag covariance | H7 + N7 |
| 4 | `coupling` | Coupling predicts selective single-cell control; **plus N6 arm**: spillover follows residual spike-timing coupling | H6 + N6 |
| 5 | `context` (new) | N1: the learnability of a fixed target depends on its alignment with the manifold of the current behavioral context | N1 (absorbs v1 alternate H1) |

- **Replaced:** `goalshift` (H2). N4, merged into `transitions`, tests the same core claim (a goal changes access to a fixed representation) more sharply, so keeping both would make two agents collide on the same state detector and goal manipulation. `goalshift` also has no real-data arm: the recordings contain no reward events. N1 has the strongest offline arm of the new set (A/B/A sessions) and higher translation value. `goalshift` becomes the first alternate.
- **No new hypothesis outscores** `prediction`, `transitions` or `covariance`. N1, N4 and N8 tie with `coupling` and `goalshift` at 14. The tie was broken by independence across agents, real-data testability and overlap.
- **N8 does not subsume `prediction`.** N8 needs `prediction`'s validated causal transition model and its matched-state conditioning as its baseline. Its closed-loop arm ("reward one of two continuations") is a branching version of `transitions`. So N8's offline and model parts join `prediction`; its closed-loop part is noted as a later `transitions` design.

## Facts that change the assessment

1. **The recordings contain no CA1, CA3 or DG units.** Unit regions across the 73 sessions are MEC (animals 1120, 1150), subiculum (SUB; 1130, 1140, 1150, 1170, 7394), LEC (1170), parasubiculum (PARA, 1130), plus visual cortex (VI), TEa and unclassified (NC). Real-data tests are therefore in the hippocampal formation (MEC/SUB/LEC), not hippocampus proper. Hypotheses built on CA1-specific phenomena (remote place representations, sharp-wave replay, theta-cycle route alternation: N2, N5, N9, N10) have no real-data analogue here.
2. **Free foraging only.** Sessions are about 20 min per room in the order A, B, then A again (`A-B-a`, 65 of 73). The rest are morph (`A-mA`, `A-mA-a`, `A-B-mA-b`), one 3-room `A-B-C` and one `A-B` session. Room metadata vary (`rooms_orientation` 1-5, `rooms_split` 1-4, `symmetry` 0/1, `door` center/side/over); their meaning is undocumented. `AnalyzedLog.mat` has tracking only: there are no reward, goal or trial events, no sleep or rest epochs, and no LFP. **Return-to-A gives a built-in same-context, time-separated control** for every context comparison (B vs A must exceed A' vs A).
3. **Causal leakage.** `dataset.csv` and `spike_count_rect` are centered 0.25 s sums, so they contain 0.125 s of future spikes. Any prediction, transition or lag test must use `spike_count_bin` or spike times (`docs/data-notes.md`).
4. **The model** (`code/model/ratinabox_v11.py`, `ratinabox_relocation.py`, `ratinabox_extinction.py`):

| Capability | Status |
|---|---|
| Representation vs controller | Yes. `NextStepRNN` (512 ReLU units, slow trace `b`, divisive inhibition, action input) predicts the next observation. A separate actor-critic `Controller` reads `h`. RL reshapes the RNN only weakly (`--rnn_rl_lr`, `--pred_loss_weight`); both are adjustable. |
| Goal conditioning | Yes, in the controller only: an allocentric goal vector `goal_pos - pos` through an additive "attention" (sequence length 1). `--fixed_goal`, `--no_goal_vec`, and reward relocation A to B at a chosen cycle. Goals are in room coordinates; there is no landmark-relative goal code. |
| Multiple arenas / landmarks | No. There is one 32x32 grid arena with 36 random objects (3 types). Observations are egocentric field-of-view object cells plus wall distances, so landmarks drive the representation. A second arena means a second `Environment`; RatInABox supports this, but the code does not. |
| Transitions | Implicit. `h` is a deterministic rate vector stepped per grid move; transition statistics follow the input trajectory (random walk with heading bias in training, goal-directed in probes). |
| Matched-input comparison | Yes, and it is the most useful tool here. `collect_prediction_trajectory` plus `run_replay_probe` replay an identical (obs, action) sequence through pre-RL and post-RL frozen weights, so any change in `h` is due to weights, not behavior. |
| Replay-like sequences | No spontaneous generation. "Replay" means a frozen-weight rerun of a recorded trajectory. A generative rollout (feeding `sigmoid(W_out h)` back as the observation) is possible in principle but not implemented. |
| Missing | Spikes and noise, theta, sleep, a BCI readout or learner, latency, and sorting stages. Residual covariance, lag and coupling only exist after noise is added. |

## Scoring

The rubric is identical to v1: 1-5 each, equal weights. T = human translation, M = fit to the computational model, E = fit to experimental abilities (read side strong; closed loop and behavior sync less established), F = feasibility in one year. "Offline" means a retrospective or causal analysis of the existing ecephys data with no closed loop. "Sim" means testable in `spatial_predictive_RL` (with the extension named). "Exp" means the decisive test needs a new closed-loop experiment. Novelty risk is the chance that the specific prediction is already published. It comes from my own knowledge and is **provisional**; it needs a literature check.

### Current five, re-scored

Re-scored with the new facts above. The numbers are unchanged: the region and task constraints apply roughly equally to these five, with one exception. `goalshift` loses its offline arm, which matters for the selection but not for its E score, which rates abilities.

| Name | T | M | E | F | Total | Offline | Sim | Exp | Novelty risk |
|---|---|---|---|---|---|---|---|---|---|
| `prediction` (H8) | 4 | 4 | 5 | 5 | **18** | Full test | Yes (noise-added `h`, positive control) | No | High (methodological; dynamical vs static latent models are common) |
| `transitions` (H4) | 4 | 5 | 3 | 3 | **15** | Baseline asymmetry catalogue | Yes (frozen replay) | Learning-speed test | Med (Oby 2025 in motor cortex; new in the hippocampal formation) |
| `covariance` (H7) | 5 | 4 | 3 | 3 | **15** | Window and stability, LSS replay | Needs noise | Core test | Med-high (Engelhard 2013 operant synchrony and Athalye 2017 in cortex) |
| `coupling` (H6) | 3 | 3 | 4 | 4 | **14** | Coupling estimates, cell sets | Needs noise | Core test | Med (Moritz-Fetz; population coupling, Okun 2015) |
| `goalshift` (H2) | 3 | 5 | 3 | 3 | **14** | None (no reward in data) | Yes (relocation simulator) | Core test | Med (Golub 2018 reassociation; Sosa 2025 relocation remapping) |

### New ten

| # | Short | T | M | E | F | Total | Offline | Sim | Exp | Novelty risk |
|---|---|---|---|---|---|---|---|---|---|---|
| N1 | Context-specific manifold predicts learnability | 4 | 3 | 4 | 3 | **14** | Design arm: per-room manifolds, candidate targets | Two arenas plus a simple input learner | Learning test | Med (manifold-learning literature is large; the context-specific claim I don't know to be published) |
| N4 | Goal flips direction advantage | 4 | 5 | 3 | 2 | **14** | Baseline asymmetry only | Yes, decisive mechanism test | 2x2 closed loop | Low-med |
| N8 | Training changes next state at matched current state | 4 | 4 | 3 | 3 | **14** | Context analogue (A vs B vs A') | Yes (pre/post-RL frozen replay) | Closed loop | Low-med |
| N6 | Spillover follows residual coupling | 3 | 2 | 4 | 4 | **13** | Coupling and duplicate audit | Needs spikes | Same experiment as `coupling` | Med-high (Hira 2014 optical single-neuron conditioning reported correlated neighbor changes) |
| N3 | Interleaved beats blocked two-goal training | 4 | 2 | 3 | 3 | **12** | None | Learner-rule dependent, weak | Core test | Low-med (contextual interference is known in motor learning, not in hippocampal BCI) |
| N7 | Feedback shifts lead/lag at matched rates and zero-lag covariance | 4 | 3 | 3 | 2 | **12** | Baseline lag asymmetry, LSS jitter | Needs noise | Core test | Med |
| N2 | Landmark-relative neural-goal transfer across arenas | 3 | 3 | 2 | 2 | **10** | Representational analogue only (B aligned to A in door- vs room-frame) | Two arenas; controller goal is room-frame | Remote-place BCI in two arenas | Med (Lai 2023; compartment remapping, Carpenter 2015, Grieves 2016) |
| N5 | A-to-goal reward biases later sequences through A | 2 | 3 | 2 | 2 | **9** | None (no sleep, no LFP, no CA1) | Needs a generative rollout | Core test | Low-med |
| N9 | Rewarded alternation of routes aids switching | 3 | 2 | 2 | 2 | **9** | None (no LFP, no choice task) | No theta | Core test | Low |
| N10 | Approach-replay vs goal-replay interruption | 3 | 2 | 1 | 2 | **8** | None | No replay state | In-event closed loop | Med (Gridchyn 2020 extension) |

Nothing is near-impossible within a year. N10 is closest to that line (in-event content discrimination at measured latency), as H10 was.

## Head-to-head

- **Beats nothing on score:** N2, N3, N5, N6, N7, N9, N10. N6 and N7 are refinements that ride on `coupling`'s and `covariance`'s experiments at little extra cost, so they are merged as secondary readouts rather than dropped.
- **Ties `coupling` and `goalshift` (14):** N1, N4, N8.
  - N4 vs `goalshift`: N4 wins on overlap grounds. Both claim that a goal changes access to an existing representation. N4 states it as a falsifiable interaction on fixed states and reuses `transitions`' detector. As a separate agent, `goalshift` would duplicate the state detector and goal manipulation. N4 goes into `transitions`.
  - N1 vs `goalshift`: N1 wins. It has a real-data offline arm (`goalshift` has none), higher translation (context-dependent calibration is a real human iBCI problem), and its question and code path (per-context manifolds) collide with no other agent.
  - N8 vs `prediction`: N8 extends, not replaces. It gives `prediction` a scientific claim beyond engineering, testable offline (context) and in the model (pre/post-RL frozen replay). It cannot stand alone without `prediction`'s model.
  - N1 vs `coupling`: `coupling` stays. It is the smallest closed-loop step and settles latency, yoked controls and specificity for everything after it. N6 strengthens it.

## Discriminating tests and confounds for the final five

### 1. `prediction` (+N8)
- **Data:** causal LDS vs a static latent model (factor analysis plus a matched causal filter) on `spike_count_bin`, contiguous folds, per room. Score future-spike log-likelihood and position decoding separately, with causal behavioral covariates (position, speed, head direction).
- **N8 arm (data):** fit the transition operator in A. At matched current latent state, matched recent history and matched speed/heading bins, test whether its prediction error rises more in B than in A'. If B exceeds A', context changes the next-state map independently of the current state.
- **N8 arm (sim):** the replay probe already runs one trajectory through pre-RL and post-RL weights. Fit the LDS on pre-RL `h` (plus Poisson noise) and test next-state error on post-RL `h` at matched `h_t`. Raising `--rnn_rl_lr` gives a dose-response positive control, and `rnn_rl_lr=0` is the null.
- **Confounds:**
  - Causal leakage from centered bins.
  - Duplicate templates (one unit trivially predicts its duplicate). Audit zero-lag cross-correlogram peaks and waveform similarity on the same or adjacent channels.
  - Errors in variables: conditioning on a noisy latent state creates apparent next-state change through regression to the mean. Estimate the state from one unit split and score on the other, and use the A' control.
  - Drift between rooms.
  - Unequal behavior across rooms: match occupancy and speed.

### 2. `transitions` (+N4)
- **Data:** catalogue state pairs (clusters in a per-room latent space) with asymmetric spontaneous A-to-B vs B-to-A rates at matched occupancy and matched heading/speed. Require reproducibility in A'. This is the pre-training asymmetry N4 must account for.
- **N4 (sim), the decisive mechanism test:** use `ratinabox_relocation.py` with the goal at the A-side vs the B-side of a state pair.
  - (a) Free goal-conditioned probes: the asymmetry flips trivially because behavior changes. This is the behavioral confound made explicit.
  - (b) Identical frozen trajectory through post-goal-A vs post-goal-B weights: a flip here means the goal changed the dynamics of the representation.
  - (c) Repeat (b) with `rnn_rl_lr=0`, where the controller alone learns. This must show no flip.
  - Prediction: the flip appears in (b) in proportion to `rnn_rl_lr`, and never in (c).
- **Exp:** a 2x2 design (goal context x rewarded direction) with one fixed state detector, after the plain direction test.
- **Confounds:**
  - Movement direction: in an open field, state order is largely trajectory order, so condition on heading.
  - Occupancy imbalance between the two states.
  - The detector must be fixed across all conditions.
  - Pretraining transition frequency must be a covariate.
  - Goal context changes speed and arousal.

### 3. `covariance` (+N7)
- **Data:** the shortest window giving a stable residual covariance after rate models for position, speed and head direction plus shared population drive. Run it on Kilosort output, then on the same data replayed through LSS, and measure the loss under live sorting and timing jitter. N7 arm: baseline residual cross-covariance at positive vs negative lags, and whether the lag sign survives LSS jitter. If it does not, N7 stays a later experiment.
- **Sim:** add Poisson noise and a shared gain to `h`, define two ensembles, and confirm a readout can shift covariance (or lag) at fixed rates. This is a mechanism check only.
- **Confounds:**
  - Ensembles sharing channels or duplicate templates inflate zero-lag covariance. Require spatially separate channels.
  - Variance changes masquerade as covariance changes: match variances.
  - Shared drive from speed and theta.
  - For lag: phase-precession-like sequences in MEC/SUB make lead/lag follow running direction, so condition on heading.

### 4. `coupling` (+N6)
- **Data:** each unit's coupling to the population and its pairwise residual spike-timing coupling, from baseline spikes after position/speed models. Build matched sets on rate, waveform stability and spatial tuning, using per-room 2D rate maps; MEC grid cells need tuning similarity measured on maps, not peaks. Duplicate audit.
- **Exp:** a single bidirectional feedback session. The primary outcome is target-cell specificity (H6). The secondary outcome is the change in held-out neighbors matched for tuning but differing in residual coupling (N6), measured in feedback-free probes and confirmed by offline sorting.
- **Sim:** a coupling null on noise-added `h`.
- **Confounds:**
  - Duplicate templates produce fake spillover.
  - Non-specific reward and arousal modulation: use yoked controls.
  - Coupling and firing rate correlate: rate-match.
  - Report specificity separately from reward success.

### 5. `context` (N1, new)
- **Data (design arm, decisive for feasibility):**
  - Fit factor-analysis manifolds per room (A, B, A') on held-out baseline data after removing per-room mean rates (otherwise remapping dominates a pooled manifold).
  - Measure principal angles A vs B vs A'.
  - Find candidate target patterns whose alignment differs strongly between A and B, with matched spontaneous hit rate, and confirm that the alignment holds in A'.
  - Use the morph sessions (`A-mA`) as a graded-context check.
- **Sim:** train the RNN on two arenas (two object layouts in RatInABox, interleaved). Fit per-arena manifolds on noise-added `h`. Learner: optimize a small additive input through `W_in` to drive a fixed readout to criterion, and record steps or required input norm per arena. The context-specific alignment should predict difficulty better than the pooled manifold.
- **Exp:** the same target trained in both contexts, counterbalanced, with matched hit rates.
- **Confounds:**
  - Context matching: rooms differ in occupancy, speed and coverage, so match these.
  - Time drift: the A' control.
  - Circularity: alignment must be estimated on data not used to choose the target.
  - Unequal unit yield across rooms.
  - Spontaneous hit-rate matching.
  - A pooled manifold inflated by between-room mean differences.

## Independence across five parallel agents

| Agent | Owns | Must not do |
|---|---|---|
| `prediction` | Causal LDS and static-latent comparison; transition-operator change (context, pre/post-RL) | Closed-loop design; discrete state catalogue |
| `transitions` | Discrete state catalogue, direction asymmetry, goal x direction in the model and design | Fitting its own LDS comparison (use its own simple per-room clustering, swap in `prediction`'s latents later) |
| `covariance` | Two-ensemble residual covariance and lag, window and LSS stability | Single-unit coupling |
| `coupling` | Unit-level and pairwise coupling, duplicate audit, single-unit design | Ensemble covariance |
| `context` | Per-room manifolds, alignment, two-arena model training, input learner | Transition or covariance analyses |

Shared needs (causal binning, the duplicate-unit audit, noise-added `h`, the two-arena environment) belong in `core/` and are owned by the coordinator, not one agent. The duplicate audit is used by `prediction`, `covariance` and `coupling`, so it should be built once in `core/`. Alternates, in order: `goalshift` (H2), then N3.

## Open questions for the user

1. **Regions.** The data are MEC/SUB/LEC/PARA (plus VI, TEa), not CA1. Is "hippocampal" acceptable as hippocampal formation for the offline work, and will closed-loop recordings target CA1 or these regions? This decides whether N2/N5/N9/N10 ever get a real-data arm.
2. **Merges.** Accept N4 into `transitions`, N8 into `prediction`, N7 into `covariance` and N6 into `coupling` as secondary arms, rather than separate agents?
3. **Replacement.** Accept dropping `goalshift` (kept as first alternate) for N1 under the name `context`?
4. **Room metadata.** What do `rooms_orientation`, `rooms_split`, `symmetry` and `door` encode, and are rooms A and B cue-matched? This is needed for context matching (N1) and for any landmark-vs-room-frame analysis (N2). Possibly a question for Daniel or Shai.
5. **Other data.** Are there sessions with reward events, rest/sleep or LFP outside this folder? None of the 73 here have them.
