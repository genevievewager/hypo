# covariance (H7): Bidirectional residual covariance of place-field ensemble pairs

**LOCKED FOUR peer.** Spec: `docs/specs/covariance.md`. **First hypothesis to run in simulation.**

**Claim.** Residual correlation between two place-field ensembles with limited overlap, after position, speed, heading and shared drive are removed, can be conditioned in both directions at matched mean rates: pairs that start aligned are separated, pairs that start less aligned are merged. Ensembles are defined by categorical activity patterns (place-field pairs first), not by probe depth.

**Closed-loop score.** Residual correlation (covariance only secondary); mean rates of both groups matched.

**Offline.** Feasibility gate: can the criterion fire often enough, and is the residual signal repeatable above a shuffle null in short windows? Units: `units-v1` plus well-isolated units (F1 vs live-sorting-matched Kilosort; threshold is a placeholder to confirm).

**Sim write-in.** Contingent controller reward when residual correlation hits the direction's criterion; `--rnn_rl_lr` as DA-like map update (VTA stim analogue — not literal VTA). Optional frozen input push is not the VTA analogue.

**Owner branch:** `hyp/covariance` (created by the covariance agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/covariance/<run-id>/` (use `core.start_run("covariance", seed=...)`).

Status: placeholder, no code yet.
