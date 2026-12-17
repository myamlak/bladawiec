# Stage 17 (added 2026-09-17) — DFT Derivative Layer: Grid and Functional Derivatives: Staging Record

**Status:** STAGING RECORD — **not** a coding-agent-executable plan. Same contract as Stage
16's file: the executing lane writes the detailed plan at kickoff. This is its input and the
phase's record of what the stage is for.
**Owner ruling:** 2026-09-17 (see Stage 16's file for the full ruling and the review's finding).
**Numbering:** added, no existing stage renumbered. Sequence: **16 → 17 → 18**, then Stage 15.
**Repo-state:** authored 2026-09-17, against local main as it stood that day. Note the path:
`excgrid/` was cut out of the monorepo root to **`external/excgrid`** by the change that landed
the pin and moved the in-tree tree out with it. Stage 9's plan text still says "at the monorepo
root". Claims below were read from the tree at this revision.
**Citation anchor:** every `file:line` below was read at **the revision named above**. Two of the files cited
(Phase 3's master plan, Phase 6's master plan) are edited in the same commit that adds this
one, so their line numbers have moved. The quoted text beside each citation
is the stable identifier. `external/excgrid/**` and `grid/**` are **not** edited by this
commit, so their line numbers hold.

---

## Why this stage exists

A DFT energy gradient is not an HF gradient with a different energy. The exchange-correlation
(XC) contribution depends on the nuclear coordinates through **three** channels, and the
project ships neither of the other two.

- **Through the density** — already computable. Stage 9/10's Vxc path gives ∂Exc/∂D.
- **Through the grid itself** — a Becke/atom-centred quadrature is defined relative to the
  nuclei, so every grid point and weight moves when a nucleus moves.
- **Through the functional's own derivatives** — the Z-vector term needs the kernel
  ∂²ε/∂ρ², ∂²ε/∂ρ∂σ, ∂²ε/∂σ², and the direct gradient term needs ∂Exc/∂R assembled per point.
  The Z-vector is the orbital-response form a gradient needs, and its Kohn-Sham version is
  CPKS, the coupled-perturbed Kohn-Sham equations.

The grid-moving channel is excgrid-internal (the block grid owns the partition and the
trimming). The functional-derivative channel
was half-shipped when this record was written, and the shipped half was named as a tier rather
than as code. `external/excgrid/docs/kernel-api.md` now says it in two places: "**Order-1 and
the second-derivative tier are shipped for every functional in** the registry" (`:118`), and
its signature list names `PointSecondDerivative` (`:109`). At `7e5bcce` the tier is 24 of 24.
The record's original quotation — "Kernel signatures (**order-1, the only shipped tier**)" — is
superseded. The D3 dispersion shipped **its own**
coordinate-gradient tier there too, "closed forms, hand-written — the one coordinate-gradient
tier shipped, because gradients are the unit any optimizer needs". The repo has already
made this call once, for a much simpler functional family, and won.

The qcx side is **not** the gap: `grid/include/qcx/grid/ao_evaluator.hpp:127-137` already
writes first *and* second AO derivatives per grid point (`EvaluateDerivatives`), and
`:98-111`'s gradient-only tier lets a density-gradient consumer skip the second tier. The
missing piece is the grid's coordinate dependence and the functional's second-derivative tier.

## Scope

**In scope (this stage, Phase 2):**
- **The contract growth before either side codes** — the frozen kernel-API contract (the
  seam-freeze box in Stage 9's exit checklist) is extended to carry per-point derivative
  quantities and the grid's own
  coordinate derivatives, *before* either side codes against it. Stage 9's own pattern: the
  contract is written before the implementations.
- **Grid coordinate derivatives** (`external/excgrid`, repo-side): ∂(grid point)/∂R and
  ∂(weight)/∂R through the Becke partition, the block trimming and the spatial re-batching.
- **The functional second-derivative tier** (`external/excgrid`, repo-side): the generator
  extension the API doc already names as mechanical, for the functional set Stage 9 ships.
- **The qcx-side derivation assembly**: the XC contribution to the nuclear gradient, wired
  into the `grid/` + `scf` consumer path Stage 9/10 established, following the add-a-functional
  procedure in `external/excgrid/docs/maintainer-guide.md`.

**Explicitly deferred (named, not silently dropped):**
- **Meta-GGA kernels' derivative tiers — no longer deferred** (amended 2026-09-20; see the
  amendment section below). A meta-GGA is a functional that also depends on the
  kinetic-energy density. It is the phase's first functional increment, so its
  derivative tier is in this stage's scope, with the τ-derivatives part of the kernel's
  derivative tier rather than beside it. **Range-separated kernels' derivative tiers stay
  deferred.** That family is still deferred, and it needs the integral side first.
- The GPU derivative path (an increment on Stage 11's landed evaluator).
- Excited-state XC gradients for TDDFT and its Tamm-Dancoff form (TDA) — Phase 4 Stage 4.4
  consumes this stage, so they do not belong here.
- Dispersion-derivative work: the D3 dispersion's coordinate gradients already ship. Only
  their assembly into a method gradient is a consumer's job.

## Amended 2026-09-20 — the derivative layer serves an anharmonic target

**The chain this stage feeds no longer stops at the Hessian**, the matrix of second derivatives
of the energy with respect to the nuclear positions. The phase's target is anharmonic
vibrational frequencies, by perturbation theory on a cubic and quartic force field first, with a
variational route arriving later as validation. Two things follow for this stage.

**Meta-GGA's derivative tier is in scope, not deferred.** Meta-GGA is the phase's first
functional increment, and maximal coverage is kept with a per-family verification gate. A
functional lands only if at least one exact condition checks it, not merely a point-value
comparison against a reference that may share the same error. For a meta-GGA the exact
conditions named are
the uniform-gas limit, the scaling relations and the consistency of the kinetic-energy
derivative, and the last of those is a statement about the τ-derivatives this stage supplies.

**The grid's own derivative terms matter at second order, not only at first.** For a
density-functional run the grid is defined relative to the nuclei, so it moves with them. A
Hessian assembled without the second-order grid motion through the partition, the trimming and
the re-batching is wrong in a way that looks plausible rather than failing loudly. This stage
scopes the grid's coordinate derivatives for the gradient. The same terms are needed one order
higher for the Hessian, and the finite-difference check on the grid-motion term — the analytic
term compared against energies at slightly displaced geometries — is what proves
the extension is sufficient at that order too.

**Displaced geometries are the normal case for this layer's consumers.** The anharmonic layer
asks for an energy, a gradient and a Hessian at geometries other than the equilibrium one, so
nothing built here may assume the geometry it was handed is the one whose density was converged.
That is a property of the consumer rather than of this stage, and it is recorded here because it
is the reason the interface above is asked for derivatives at arbitrary Cartesian geometries.

**This is an amendment to a staging record, not a promotion.** Nothing here makes this file
executable: the detailed plan is still written at kickoff by the executing lane, and the notes
above are that lane's input.

## What it unblocks

- **Phase 3 Stage 3.5's DFT half** — which Phase 3's own master plan already assigns to Phase
  2 (`docs/phase3/phase3-master-plan.md`) and its Stage 3.5 marks out of scope with the reason
  "requires XC kernel — Phase 2 delivers this".
- **Phase 6 Stage 6.2's `DftGradient`** and, through it, the whole Phase 6 early-start set
  (Stage 6.3/6.4/6.8 geometry optimisation on DFT) — the de-inversion the owner's ruling is
  chiefly about.
- **Phase 6 Stage 6.5's analytic DFT Hessian** and Stage 6.6's frequencies, on the DFT side.
- **Phase 4 Stage 4.2's CPKS extension** — it needs the kernel term this
  stage's second-derivative tier supplies, and Stage 4.4's excited-state gradients do too.
- **This phase's own Stage 14** — the DFT validation harness is the natural home for the
  derivative layer's validation, and Stage 14's grid-error budget line gains a derivative leg.

## Re-homed donors, marked not deleted

Work re-homed from elsewhere, with the donor's own words kept as the record of what was planned:

| Donor | What it said | Now |
|---|---|---|
| `docs/phase3/phase3-master-plan.md`, the gradients line | "DFT gradients (XC kernel — **Phase 2**)" | re-homed to this stage by name. The pointing was already Phase 2's |
| `docs/phase3/phase3-stage35-gradients-plan.md`, the DFT-gradients deferral | "DFT gradients (requires XC kernel — Phase 2 delivers this)" | re-homed to this stage. Stage 3.5 consumes it |
| `docs/phase6/phase6-master-plan.md` Stage 6.2 | `DftGradient: DFT gradients with XC functional derivatives` | **consumer**, not owner. The implementation stays in Phase 6 and calls this stage |
| `docs/phase4/phase4-stage42-cphf-cpks-plan.md`, its CPKS extension | "CPKS Extension for DFT … including XC kernel contributions" | **consumer** of this stage's second-derivative tier |

## Dependencies

- **Phase 2 Stage 9** (`partial`) owns the repo, the kernel API and the grid this stage
  extends. So Stage 9's repo-side machinery is this stage's real Phase-2-internal
  prerequisite, including its add-a-functional procedure as the path a kernel tier is
  added by. The open boxes on Stage 9's exit checklist are Stage 9's own and are not re-opened
  here. What this
  stage needs from that repo is the contract's **growth path**, which the seam-freeze
  established.
- **Phase 2 Stage 10** (`done`) supplies RKS/UKS, the DFT SCF (self-consistent field)
  calculation this stage's gradient consumes.
  It is already landed, and this is why Phase 2 is the right home.
- **Phase 2 Stage 16** gates this stage's *assembly* half (the non-XC derivative terms), not
  its *kernel* half. The grid and functional derivative tiers have no dependency on Stage 16
  and may be developed in parallel. Stated so a lane does not serialise two independent axes.
- Nothing else in Phase 2 gates it. It does not need Stage 11 (GPU), 12 (QFMM) or 13 (MPI).

## First action and order of magnitude

**First commit:** the contract growth — the kernel-API extension that carries the per-point
derivative quantities and the grid coordinate derivatives, landed in
`external/excgrid/docs/kernel-api.md` + the seam headers **before** either side codes, with a
finite-difference check on one molecule's grid-motion term as the proof the extension is
sufficient. The seam-freeze is Stage 9's own established order (it is a box on that stage's
exit checklist), so this is
the repo's pattern rather than a choice made here.

**Size:** order **3–5 weeks** — the largest of the three stages. It spans two repositories
(`external/excgrid` codegen + grid, and qcx's `grid`/`scf` assembly), and two derivative
orders (the grid's coordinate derivatives and the functional's second-derivative tier). The
generator half is mechanical by excgrid's own account. The grid-partition derivative and the
assembly are not.
