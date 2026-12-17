# rarity (formerly `sparse`): Graded learnability by spontaneous occupancy

**LOCKED FOUR peer.** Spec: `docs/specs/rarity.md`. **Formerly called `sparse`**; renamed to `rarity` (folder, branch `hyp/rarity`, results id).

**Claim.** Learnability of a real spontaneous pattern is graded by how often it already occurs. Occupancy = fraction of 1 s windows above threshold, on held-out data. A target is a single unit or a group (any well-sorted unit class or behavior-representing group; grouping chosen in the analysis plan). Never-expressed synthetic targets are the hard fail (secondary `adapt_bound` only).

**Offline.** Occupancy of real targets; baseline recording block per animal to set occupancy baselines (length pending a separate literature check on long hippocampal recordings); matched synthetic never-expressed targets.

**Always logged.** Whole-population tracking across the timeline for all recorded neurons: rate, residual correlation, target-pattern occupancy, collateral change.

**BCI output.** Target-selection rule and a predictor of training cost from baseline occupancy.

**Sim write-in.** Contingent controller reward on target hit; `--rnn_rl_lr` as DA-like update (VTA stim analogue).

**Owner branch:** `hyp/rarity` (created by the rarity agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/rarity/<run-id>/` (use `core.start_run("rarity", seed=...)`).

Status: placeholder, no code yet.
