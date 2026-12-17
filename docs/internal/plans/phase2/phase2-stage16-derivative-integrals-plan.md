# Stage 16 (added 2026-09-17) — Derivative Integral Infrastructure: Staging Record

**Status:** STAGING RECORD — **not** a coding-agent-executable plan. Phase 2's Stages 9–14
set the pattern that an executing lane writes the detailed plan at kickoff. This file is that
lane's input and the phase's record of *why the stage exists and what it unblocks*. The
algorithm decisions (recurrence form, batch layout, public shapes) are NOT taken here.
**Owner ruling:** 2026-09-17 — the derivative/response infrastructure goes into Phase 2 as
stages, not into a new phase. Phase 2 is open, its Stage 13 (MPI-distributed Fock build) is
what the newly-ruled Phase 5 depends on, and Stages 11–15 have no work started.
**Origin:** an external architecture review's finding that Phase 3 carried RI-MP2 (MP2 with the
resolution-of-identity approximation),
Laplace-MP2, SOS, local correlation, HF/DFT/MP2 gradients, coupled cluster *and*
symmetry/sparsity-blocked tensors in one phase. Gradients alone need derivative integrals,
a derivative grid/functional layer, and orbital response. Its verdict — *"That is not a small
add-on to an RI-MP2 phase. It is a phase of its own"* — is answered by re-homing the
infrastructure into Phase 2 rather than by creating a phase.
**Numbering:** this stage is **added, no existing stage is renumbered** (owner rule for this
addition). The phase's execution sequence is stated in the master plan's sequencing notes:
Stages 9–14, then **16 → 17 → 18**, then Stage 15 (close). A later renumber that would make the
derivative and response stages into the numbers the close now holds, and move the close to the
end, is recorded there as an owner option, not taken here.
**Repo-state:** authored 2026-09-17, against local main as it stood that day. Scope claims below were
re-read from the tree, not inherited (each carries its own evidence).
**Citation anchor:** every `file:line` below was read at **that same revision**. Three of the files
cited are edited in the same commit that adds this one (Phase 3's master plan, Phase 3 Stage
3.5, Phase 4 Stage 4.2), so their line numbers have moved in the tree. The quoted text beside
each citation is the stable identifier.

---

## Why this stage exists

The machinery has no owner **and no surface**. Measured at this revision: `grep -rn
"derivative" integrals/include/qcx/integrals/*.hpp` returns **no match**. The public headers
of the `integrals` module expose no nuclear-coordinate derivative of any integral (scope: that
directory's headers, this revision; it is not a claim about `integrals/src/**`).

Three files already record the gap in their own words, which is why this is a fix and not a
discovery:

- `docs/phase3/phase3-stage35-gradients-plan.md` — Phase 3 Stage 3.5's upstream list
  names "`integrals` module: integral derivatives (**must be added**)" and, separately,
  "`linalg` module: CPHF solver infrastructure" — the coupled-perturbed
  Hartree-Fock solver a gradient needs. Neither has a stage.
- `docs/phase3/phase3-master-plan.md` — "DFT gradients (XC kernel — **Phase
  2**), CCSD gradients, excited-state gradients: Phase 4/6." XC is the exchange-correlation
  part of the functional. The DFT half was **already**
  Phase 2's by Phase 3's own record.
- `docs/phase4/phase4-master-plan.md`, under its "Deferred beyond Phase 4" heading —
  "Analytic 2e
  integral derivatives and solvent effects … prioritized for Phase 5 or later", while its own
  Stage 4.2's scope section (`docs/phase4/phase4-stage42-cphf-cpks-plan.md`) needs precisely those for
  the nuclear-displacement perturbation.

## Scope

**In scope (this stage, Phase 2):**
- Analytic nuclear-coordinate derivatives of the integral classes an energy gradient needs:
  overlap, kinetic and nuclear attraction; the 4-index electron-repulsion integral (ERI);
  and the 3-center integral the resolution-of-identity (RI) path uses, `(μν|P)`, so that
  path never materializes a 4-index derivative.
- A public `integrals` surface for them — **landed:** `ComputeOneElectronGradient`,
  `ComputeEriGradient`, their Fock-derivative entries and `ComputeRiCoulombDerivative` — and
  the finite-difference validation of each class, checked against displaced geometries.
- The batch/screening shape the derivative path needs: the derivative classes must reuse the
  existing shell-pair/class screening rather than introduce a second one.

**Explicitly deferred (named, not silently dropped):**
- **Second derivatives — no longer deferred** (amended 2026-09-20; see the amendment section
  below). They were a follow-on increment under this stage's own surface. They are now in the
  phase's scope, and the consequence for this stage is that the surface is designed for a
  derivative order from the start rather than extended to the second derivative later.
- Derivatives through QFMM (the fully linear-scaling derivative formalism, Lovett-style) —
  a future increment on Stage 12's tree, **not** a prerequisite of anything here.
- GPU execution of the derivative path — a future increment on Stage 11's landed tiered
  evaluator. The CPU path is the deliverable.
- Solvent effects (Phase 4's own deferred line pairs them; they are unrelated to this stage).

## Amended 2026-09-20 — the chain no longer stops at the Hessian

**Second derivatives are in scope for the phase, and the phase's target has moved past the
Hessian** — the matrix of second derivatives of the energy with respect to the nuclear
positions. Both facts land on this stage's surface, so they are recorded here before a lane
briefs its detailed plan.

**The recurrence takes a derivative order from the start.** The second derivative is not a
follow-on increment under this surface any more: the phase needs the analytic Hessian, so the
recurrence is written to take an order rather than gaining a second function beside the first.
That is what lets the second derivative be added without replacing the first. What this stage
still does **not** decide: the recurrence form, the batch layout and the public shapes, which
stay the executing lane's kickoff decisions.

**The goal past the Hessian is anharmonic vibrational frequencies**, computed by perturbation
theory on a **cubic and quartic** force field first. Quantitative fundamentals cannot be had
from cubic terms alone, because the quartic terms carry the diagonal anharmonicity. A
variational route arrives later as validation and fallback rather than as the starting point.
Two consequences:

- **The harmonic layer must expose energy, gradient and Hessian at geometries other than the
  equilibrium one**, and hand over a complete quadratic force field rather than frequencies and
  modes alone. That hand-over carries:
  - the Hessian in Cartesian coordinates,
  - the mass-weighted eigenvectors and the frequencies,
  - the transformation between Cartesian displacements and normal coordinates,
  - the equilibrium geometry and the nuclear masses,
  - the rotational and Coriolis constants.

  A layer
  storing only frequencies and modes forces the anharmonic layer to recompute the Hessian and
  the transformation, which is both wasteful and a source of inconsistency. **This is the
  expensive item to retrofit**, which is why it is recorded now rather than discovered at
  kickoff.
- **Whether the third and fourth derivatives are analytic, numerical or a hybrid is not
  decided here.** The numerical route is viable for the cubic constants well past a few atoms
  and its practical limit for the quartic ones is a few atoms. Analytic third and fourth
  derivatives arrive only if a measurement shows the numerical ones are the bottleneck.

**This is an amendment to a staging record, not a promotion.** Nothing here makes this file
executable: the detailed plan is still written at kickoff by the executing lane, and the notes
above are that lane's input.

## What it unblocks

- **Phase 3 Stage 3.5** — the integral-derivatives task that stage carried is exactly this
  work, re-homed (see the donors section below).
- **Phase 4 Stage 4.2** — the nuclear-displacement perturbation RHS it currently marks
  "requires integral derivatives — Stage 4", in its plan at that revision.
- **Phase 6 Stages 6.2, 6.5, 6.6, 6.7** — HF/DFT gradients, analytic Hessians, frequencies,
  reaction paths. This is the de-inverting stage (see the master plan's sequencing notes).
- **This phase's own Stage 15** — the close's sweep takes this stage's decision record and doc
  backlog.

## Re-homed donors, marked not deleted

Work re-homed from elsewhere, with the donor's own words kept as the record of what was planned:

| Donor | What it said | Now |
|---|---|---|
| `docs/phase3/phase3-stage35-gradients-plan.md`, its integral-derivatives task | the whole task, "Priority: Blocking", "Estimated 500-800 lines of new code in `integrals/`" | **re-homed** to this stage. Stage 3.5 consumes it |
| `docs/phase3/phase3-master-plan.md`, the gradients line | "DFT gradients (XC kernel — Phase 2)" | re-homed explicitly. The pointing was already correct, only unnamed as a stage |
| `docs/phase4/phase4-master-plan.md`, "Deferred beyond Phase 4" | "Analytic 2e integral derivatives … Phase 5 or later" | re-homed to this stage |

Both donor files carry their own RE-HOMED marks. The plan text is retained there as the
record of what was planned.

## Dependencies

- **Nothing in Phase 2 gates it.** It touches `integrals/`, which Stages 11/12 also touch,
  but neither is a prerequisite; it does not need Stages 9/10 at all (its validation set is
  HF-class).
- It **is** gated by nothing on the input side and gates everything downstream. It is the
  phase's own head of the derivative chain.
- Proven pattern to read before briefing a change here: `integrals/src/internal/md_engine.hpp`
  and its neighbours (`md_vrr.hpp`, `md_hermite.hpp`, `md_one_electron.hpp`, `md_vrr_3c.hpp`).
  The donor plan's own approach note proposes extending this McMurchie-Davidson
  recurrence machinery with a differentiated Hermite path. That remains the entry hypothesis,
  **not** a decision taken here.

## First action and order of magnitude

**First commit (current):** the second-derivative integral increment and the funded RI-K
derivative lane (PR4 §9:281-283). The first-derivative slice this record originally named —
analytic ∂S/∂R, ∂T/∂R, ∂V/∂R for one atom pair with the analytic-versus-finite-difference test
at 1e-8 — has landed. This is the repo's building-block rule (prove each block exactly before
combining), and the donor plan's thresholds, 1e-8 for S/T/V and 1e-7 for ERI and RI, still hold.

**Size:** order **2–4 weeks**. The inherited single-task estimate for the MD derivative path
is 500–800 lines. The stage is larger than that task because it adds the ERI and
3-center RI classes, the public surface, screening reuse and the per-class validation: low
thousands of lines, concentrated in `integrals/`.
