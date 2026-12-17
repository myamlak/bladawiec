# Phase 2 gaps — the executable plan after Q-346

Status: ADOPTED 2026-11-01 with the corrections in
`.claude/lane-status/q346-plan-adjudication.md`. These are the three gaps identified in the
Phase 2 inventory; everything else is either landed or planned in its own stage record.

## Gap 1 — Stage 17's residual acceptance and validation

**Exact-condition acceptance.** The conditions are the repository's own, not a paraphrase:
`docs/phase2/designs-verification-protocol.md:20-34` (uniform-gas limit, uniform scaling,
one-electron self-interaction cancellation, small-gradient expansion, coupling-constant limits,
asymptotic behaviour, by functional family), each as a passing case and a deliberate broken case
built alongside so the check proves it is not blind. For the Hessian block specifically, the seven
pins of `.claude/lane-status/sigma-tau-hessian-derivation.md` §5 are the exact-condition suite and
already carry their broken cases.

**Files.** `grid/tests/xc_hessian_exactness_test.cpp` (extend; the Hessian fix lane owns it while
it repairs the spy and the sigma pins) and a validation test under `grid/tests/` for the reference
comparison. There is no `tests/validation/` directory; do not invent one.

**Validation leg.** Central finite difference of the analytic gradient at 1e-7 on the low-symmetry
fixture, translational invariance at 1e-10, against the assembled gradient surface; the reference
values are recorded in the test's `RecordProperty` output.

**Acceptance.** Every pin passes and its broken case fails outside the bar; the validation leg
meets 1e-7 and 1e-10; the LPDA and tau_x gates stay green.

## Gap 2 — Stage 20's reduced-grid reservation (open placement)

The owner ruled: reserve the reduced-grid fields now; the stage stays unstarted. The placement is
**open**, because the answer's `XcScreeningCounts` choice is unverified and conflicts with its own
zero-size acceptance. The candidates, to be decided against
`phase2-stage20-symmetry-adapted-grid-plan.md:203-254`:
- an orbit-multiplicity array in the grid's point/weight representation;
- a reduced-grid flag on the grid engine's options;
- a spare enum value in the point-input contract.

Acceptance for whichever is chosen: named for Stage 20 in its documentation, zero per-call cost,
no growth of any runtime object (the reservation uses space that already exists or a compile-time
only shape), and a size test that proves it.

## Gap 3 — Stage 16's two work items (from Q-344, corrected)

1. **Second-derivative integral increment** — S, T, V and the four-index ERI on the public
   surface, built by extending the existing derivative Hermite table and derivative-aware
   screening by one order (the cheap route; no second recurrence). Files:
   `one_electron.hpp`, `two_electron.hpp`, `integrals/src/internal/md_hermite_hessian.hpp` (new),
   `integrals/tests/hessian_test.cpp` (new). Acceptance: central finite difference of the first
   derivative at 1e-7 on the low-symmetry fixture; translational invariance at 1e-10.
2. **RI-K derivative lane** — the exchange contraction with the auxiliary-orbit accumulation from
   the RI strong-form design, reusing the landed RI-Coulomb derivative structure. Files:
   `ri_k_gradient.hpp/.cpp`, `ri_k_gradient_test.cpp` (all new). Acceptance: finite difference of
   the RI-K energy at 1e-7; exact-fit H2 at 1e-10.

Version sequencing: the in-flight sigma/tau Hessian block takes 0.7.0; Stage 16 is a later bump
under the one-bump-per-pull-request rule, and merging is the owner's decision.
