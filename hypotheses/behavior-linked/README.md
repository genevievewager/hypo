# behavior-linked: Speed control + folded context

**LOCKED FOUR peer.** Spec: `docs/specs/behavior-linked.md`. Folds former peer `context` (archived) with new `speed_control`.

**Claim.** Animals can control neural activity that already represents behavior: reward neural-slow → behavioral speed shifts (primary); the same behavior-representing target is easy only in the aligned behavioral state (folded context).

**Outcome hierarchy.** Primary = behavioral speed shift; secondary = decoder hit-rate; pre-registered divergence rule in the spec / `docs/phd-proposal-suggestions.md` §5.

**Sim write-in.** Contingent controller reward on slow-class / state-aligned pattern hit; `--rnn_rl_lr` as DA-like update (VTA stim analogue). Behavioral speed in sim is partial/proxy only.

**Owner branch:** `hyp/behavior-linked` (created by the behavior-linked agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/behavior-linked/<run-id>/` (use `core.start_run("behavior-linked", seed=...)`).

Status: placeholder, no code yet.
