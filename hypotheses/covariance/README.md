# covariance (was H7): Bidirectional two-ensemble covariance control

**Hypothesis.** Feedback contingent on positive versus negative residual covariance between two hippocampal ensembles produces opposite changes in coupling at matched mean rates. First step: shortest window giving a stable covariance estimate, and a simulation showing covariance can shift at fixed rates.

Secondary arm N7: lead/lag between the ensembles at matched rates and matched zero-lag covariance. Spec: `docs/specs/covariance.md`.

**Owner branch:** `hyp/covariance` (created by the covariance agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/covariance/<run-id>/` (use `core.start_run("covariance", seed=...)`).

Status: placeholder, no code yet.
