# coupling (H6): Single-cell hit success, then specificity and spillover by baseline coupling

**LOCKED FOUR peer** (separate from `covariance`). Spec: `docs/specs/coupling.md`.

**Claim.** Primary outcome is **hit success**: can the target cell be driven to criterion at all. Among successful hits, specificity (target change minus mean neighbor change) and spillover are evaluated against the target's baseline population coupling (weak coupling predicted to give higher specificity); N6 ties neighbor change to pairwise residual coupling.

**Differs from `covariance`.** Covariance reinforces a relationship between two groups; coupling reinforces one cell's firing and asks how the rest of the population moves as a function of that cell's baseline coupling. Reward is on the target cell, never on spillover.

**Offline.** Coupling trait stability (A vs A′); spontaneous hit feasibility; matched high/low-coupling target sets.

**Sim write-in.** Contingent controller reward on target-hit; `--rnn_rl_lr` as DA-like update (VTA stim analogue). Optional frozen input optimisation is not VTA.

**Owner branch:** `hyp/coupling` (created by the coupling agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/coupling/<run-id>/` (use `core.start_run("coupling", seed=...)`).

Status: placeholder, no code yet.
