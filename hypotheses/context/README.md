# context (was N1): Context-specific manifold predicts learnability

**Hypothesis.** How learnable a fixed target population pattern is depends on its alignment with the neural manifold of the current behavioral context (room), not with a pooled manifold. First step: per-room factor-analysis manifolds on A, B and A' (after removing per-room mean rates), principal angles, and candidate targets whose alignment differs between A and B but holds in A'. Spec: `docs/specs/context.md`.

Replaces `goalshift` (H2), which is now the first alternate (`docs/hypothesis-selection-v2.md`).

**Owner branch:** `hyp/context` (created by the context agent; not pushed from here).

Code goes here, not in `core/`. Import shared code with `from core import ...`; do not edit `core/`.
Outputs go to `runs/context/<run-id>/` (use `core.start_run("context", seed=...)`).

Status: placeholder, no code yet.
