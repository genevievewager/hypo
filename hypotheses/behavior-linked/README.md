# behavior-linked: Speed control + folded context

**LOCKED FOUR peer.** Spec: `docs/specs/behavior-linked.md`. Folds former peer `context` (archived) with new `speed_control`.

**Claim.** Animals can control neural activity that already represents behavior: reward neural-slow → behavioral speed shifts (primary); the same behavior-representing target is easy only in the aligned behavioral state (folded context).

**Outcomes (separate, labeled, never merged).** Neural change (decoder hit-rate), behavioral change (speed; claim-level for `speed_control`), and occupancy of the rewarded representation (always recorded). They may depend on each other; reading rule in the spec. Reward is delivered on the behavior representation itself, never on spillover. Gating on confident decoder extremes (slow vs fast) is the documented general pattern for any behavioral representation.

**Sim write-in.** Contingent controller reward on slow-class / state-aligned pattern hit; `--rnn_rl_lr` as DA-like update (VTA stim analogue). Sim speed arm is neural-only by default; a speed proxy only if the environment allows (open item).

**Owner branch:** `hyp/behavior-linked` (created by the behavior-linked agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/behavior-linked/<run-id>/` (use `core.start_run("behavior-linked", seed=...)`).

Status: placeholder, no code yet.
