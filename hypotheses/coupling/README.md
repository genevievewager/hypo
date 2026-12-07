# coupling (H6): Weak population coupling → selective single-cell control

**LOCKED FOUR peer** (separate from `covariance`). Spec: `docs/specs/coupling.md`.

**Claim.** Among rate- and tuning-matched cells, weak population coupling predicts more selective single-cell control; spillover tracks residual spike-timing coupling (N6).

**Offline.** Coupling trait stability (A vs A′); matched high/low-coupling target sets.

**Sim write-in.** Contingent controller reward on target-hit; `--rnn_rl_lr` as DA-like update (VTA stim analogue). Optional frozen input optimisation is not VTA.

**Owner branch:** `hyp/coupling` (created by the coupling agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/coupling/<run-id>/` (use `core.start_run("coupling", seed=...)`).

Status: placeholder, no code yet.
