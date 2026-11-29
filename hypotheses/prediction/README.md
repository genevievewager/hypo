# prediction (was H8): Causal dynamics model predicts future spikes

**Hypothesis.** A causal LDS predicts held-out near-future hippocampal spikes better than a static latent model given the same spike history through a matched causal filter. Score future-spike prediction and position decoding separately, on contiguous held-out data with matched behavioral covariates and latency. Data: the preprocessed sessions via `core.data`; use raw 0.05 s bins or spike times, not the centered `dataset.csv` counts.

Secondary arm N8: the next-state map changes at matched current state (slow vs running state within one arena, and pre- vs post-RL in the model). Spec: `docs/specs/prediction.md`.

**Owner branch:** `hyp/prediction` (created by the prediction agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/prediction/<run-id>/` (use `core.start_run("prediction", seed=...)`).

Status: placeholder, no code yet.
