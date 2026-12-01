# prediction (was H8): Causal dynamics model predicts future spikes

**Hypothesis.** A causal LDS predicts held-out near-future hippocampal spikes better than a static latent model given the same spike history through a matched causal filter. Score future-spike prediction and position decoding separately, on contiguous held-out data with matched behavioral covariates and latency. Data: the preprocessed sessions via `core.data`; use raw 0.05 s bins or spike times, not the centered `dataset.csv` counts.

**Novelty.** Degenhart et al. 2020 (*Nat Biomed Eng*, doi:10.1038/s41551-020-0542-9) and Gallego et al. 2020 (*Nat Neurosci*, doi:10.1038/s41593-019-0555-4) show, in macaque motor cortex, that aligned low-dimensional latents support stable decoding and that latent dynamics stay stable over days to years despite neuron turnover. H8 tests something else: whether a dynamical model's transition (`A`) predicts held-out next-bin spikes better than a static latent with matched causal filtering, in hippocampal formation during free foraging, with a behavior control. Within session, no cross-day claim. Details and an open design question: `docs/specs/prediction.md`, "Novelty and prior work".

Secondary arm N8: the next-state map changes at matched current state (slow vs running state within one arena, and pre- vs post-RL in the model). Spec: `docs/specs/prediction.md`.

**Owner branch:** `hyp/prediction` (created by the prediction agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/prediction/<run-id>/` (use `core.start_run("prediction", seed=...)`).

Status: placeholder, no code yet.
