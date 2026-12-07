# covariance (H7): Bidirectional residual ensemble covariance

**LOCKED FOUR peer.** Spec: `docs/specs/covariance.md`.

**Claim.** Residual correlation between two spatially separate ensembles, after behavior and shared drive are removed, can be conditioned up and down at matched mean rates.

**Offline.** Split-unit reliability of residual covariance at short windows; design numbers for a rate-matched BCI.

**Sim write-in.** Contingent controller reward when residual cov hits criterion; `--rnn_rl_lr` as DA-like map update (VTA stim analogue — not literal VTA). Optional frozen input push is not the VTA analogue.

**Owner branch:** `hyp/covariance` (created by the covariance agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/covariance/<run-id>/` (use `core.start_run("covariance", seed=...)`).

Status: placeholder, no code yet.
