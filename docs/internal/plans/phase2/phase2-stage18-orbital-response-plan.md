# Stage 18 (added 2026-09-17) — CPHF/CPKS Orbital Response: Staging Record

**Status:** STAGING RECORD — **not** a coding-agent-executable plan. Same contract as Stages
16/17's files: the executing lane writes the detailed plan at kickoff. This is its input.
**Owner ruling:** 2026-09-17 (see Stage 16's file for the full ruling and the review's finding).
**Numbering:** added, no existing stage renumbered. **Ordering note:** the review names integral
derivatives **before** orbital response, and that is this stage's hard input — Stage 16 first.
**Repo-state:** authored 2026-09-17, against local main as it stood that day. Claims read from the tree.
**Citation anchor:** every `file:line` below was read at **that same revision**. Three of the files
cited (Phase 3's master plan, Phase 3 Stage 3.5, Phase 4 Stage 4.2) are edited in the same
commit that adds this one, and one more (Phase 4's master plan) is live with another lane.
Their line numbers have therefore moved or may move. The quoted text beside each
citation is the stable identifier.

---

## Why this stage exists

Every analytic gradient that is not a pure Hellmann-Feynman derivative needs the same object:
the **orbital response**. That is the coupled-perturbed equations solved for perturbed orbitals,
with the perturbation on the right-hand side. It is one piece of machinery with four names:

- **CPHF** — the coupled-perturbed Hartree-Fock equations (the HF case).
- **CPKS** — their Kohn-Sham form (the DFT case, which also adds the exchange-correlation
  (XC) kernel).
- **the Z-vector** — the Lagrangian form used by correlated gradients.
- **the orbital-Hessian operator** — the second-derivative matrix the response solve
  multiplies — behind TDA/TDDFT (time-dependent DFT and its Tamm-Dancoff form, TDA).

The project plans it in **three different files with no owner between them**:

- `docs/phase3/phase3-stage35-gradients-plan.md` — the CPHF solver task,
  "Priority: Blocking", "Owner: **Linalg developer**", 4–5 days.
- `docs/phase4/phase4-stage42-cphf-cpks-plan.md` — the whole stage is "CPHF/CPKS &
  Response Properties". Its scope assembles `(A + B) X = V` from "the singlet A and B matrices from
  **Stage 1**".
- `docs/phase6/phase6-master-plan.md` — the gradient driver's "ComputeTotalGradient() via
  **Z-vector** (Handy-Schaefer)" and `Mp2Gradient: RI-MP2 gradients (**Z-vector**)`.

And Phase 4 itself records the sharing rather than the duplication, in
`docs/phase4/phase4-stage42-cphf-cpks-plan.md`: "CPHF and TDA/TDDFT share the A/B matrices — TDA is
the eigenvalue problem on A while CPHF solves the (A+B) linear system".

**One inherited ambiguity is NOT resolved here, because it is a kickoff decision:** Phase 3's
donor puts the solver under a "**Linalg** developer" with `linalg`-module infrastructure, while
Phase 4's master plan produces a **`response` module** (`libqcx-response`, whose place in the
module dependency graph, the project's DAG of modules, is `scf → response → storage`) and
Phase 4's Stage 4.2 owns the class. Which module the orbital
response lives in — `linalg` as an operator/solver seam, `response` as the physics owner, or a
split — is a module-boundary decision with a decision record, owed at kickoff, not decided by this
staging record. What this record fixes is only that **the machinery has one owner: this stage.**

## Scope

**In scope (this stage, Phase 2):**
- The **orbital-Hessian operator** (the sigma/A·x matvec) in its HF and KS (XC-kernel) forms.
- The **coupled-perturbed solver**: the Z-vector/CPHF solve, with the `(ε_a − ε_i)`
  preconditioner, the cheap approximate inverse that speeds an iterative solve up. The
  solver-band ladder the response plans already name (Phase 4 master plan's solver-seams
  section, at that revision) has three bands: small dense; medium explicit-CSR (compressed
  sparse row, the sparse matrix format the vendored amgcl sparse-solver library takes); and large
  matrix-free CG (conjugate gradient, which needs matrix-vector products only).
- The **nuclear-displacement right-hand side** — the perturbation that makes a gradient, as
  distinct from the electric-field one that makes a polarizability, the response to an applied
  field. It consumes Stage 16.
- The **CPKS extension**: the kernel contribution, consuming Stage 17's second-derivative tier.
- The perturbed-density / `ResponseState` surface that gradient and response consumers both
  read.

**Explicitly deferred (named, not silently dropped):**
- Dynamic/frequency-dependent response, polarizabilities as user-facing properties, and the
  `[response]` input block — those stay Phase 4's (Stage 4.2), which now consumes this stage.
- Magnetic-field perturbations (GIAO — gauge-including atomic orbitals, the way a magnetic
  field is put into a finite basis) — deferred by Phase 4's own scope list.
- Excited-state (TDA/TDDFT) eigenvalues and vectors — Phase 4 Stage 4.1's, on this stage's
  operator.
- MPI distribution of the response solve — a future increment. It does not gate Phase 5's
  newly-ruled dependency on Stage 13.

## Amended 2026-09-20 — the solver is called many times, at displaced geometries

**The phase's target has moved past the Hessian**, the second-derivative matrix of the energy
with respect to the nuclear positions. The target is anharmonic vibrational frequencies, by
perturbation theory on a cubic and quartic force field first, with a variational route arriving
later as validation and fallback. That target reaches this stage in one place, and it is the
place that decides whether a displacement sweep is usable at all.

**A Hessian at a displaced geometry needs its own self-consistent wavefunction.** There is no
way around that. The question is only whether each displacement pays for a fresh start. So the
object implementing the interface above this stage **must own the equilibrium state**: the
orbitals and density, the Fock matrix and convergence history, **the response solver's previous
solution vectors**, and the integral screening structure. Each displaced geometry then
warm-starts from all of it. The previous solution vectors are this stage's to keep. The solver
is the piece that has them, and it sits above the derivative integrals and above SCF, the
self-consistent field calculation, knowing
nothing of vibrational coordinates.

**The test must prove the reuse actually happens.** An interface that is stateless in practice
triggers a fresh self-consistent run per displacement, and the sweep becomes unusable. A test
that only checks the returned number does not catch it. That test is the harmonic layer's to
write. The state it depends on is this stage's to keep.

**Nothing in this stage's own scope shrinks.** What the amendment adds is that a run calls the
solver many times against slowly changing operators, so the solver's public surface must not
assume a single solve per run, and the previous solution vectors must be reachable from it
rather than living only inside the caller.

**This is an amendment to a staging record, not a promotion.** Nothing here makes this file
executable: the detailed plan is still written at kickoff by the executing lane, and the notes
above are that lane's input.

## What it unblocks

- **Phase 3 Stage 3.5** — HF and RI-MP2 (resolution-of-identity MP2) gradients. The CPHF solver task that stage carried is
  exactly this, re-homed.
- **Phase 4 Stages 4.1, 4.2 and 4.4** — see the donors table below. Stage 4.2 is the direct overlap.
- **Phase 6 Stages 6.1, 6.2 and, on the analytic-Hessian path, 6.5/6.6** — the Lagrangian
  gradient driver's `AddResponseEquation`/Z-vector is this stage's solver, and HF/DFT
  geometry optimisation (6.3/6.4/6.8) starts once 6.2's HF/DFT gradients exist.
- **This phase's own Stage 15** — the close absorbs this stage's decision record and the module-placement
  decision this record defers.

## Re-homed donors, marked not deleted

Work re-homed from elsewhere, with the donor's own words kept as the record of what was planned:

| Donor | What it said | Now |
|---|---|---|
| `docs/phase3/phase3-stage35-gradients-plan.md`, the CPHF solver task | the solver, "Priority: Blocking", 4–5 days, "Owner: Linalg developer" | **re-homed** to this stage. Stage 3.5 consumes it |
| `docs/phase3/phase3-stage31-infrastructure-plan.md` | "Stage 3.5: Gradients — uses CPHF solver foundations" | same re-home, seen from the infrastructure stage |
| `docs/phase4/phase4-stage42-cphf-cpks-plan.md`, its linear-system assembly | CPHF linear-system assembly, solver strategy, preconditioner | **consumer**: Stage 4.2 keeps dynamic polarizability, the `[response]` block and property output. The solver core is this stage's |
| `docs/phase4/phase4-stage42-cphf-cpks-plan.md`, its CPKS extension | "CPKS Extension for DFT … including XC kernel contributions" | **consumer** of this stage's CPKS form (kernel tier from Stage 17) |
| `docs/phase4/phase4-master-plan.md` | "CPHF/CPKS for property response"; the solver-seams bands | the bands are re-homed with the solver. 4.1/4.2/4.4 keep their physics |
| `docs/phase4/phase4-stage44-excited-state-gradients-plan.md` | excited-state gradients on the response machinery | **consumer** of this stage's Z-vector solver |
| `docs/phase6/phase6-master-plan.md` | `GradientDriver` / `AddResponseEquation` / Z-vector (Handy-Schaefer) | **consumer** — the generic driver stays Phase 6's. The solver underneath is this stage's |

## Dependencies

- **Phase 2 Stage 16 is a hard input** (the review's named ordering): the nuclear-displacement
  RHS is a derivative-integral contraction. The CPHF *core* can be developed once Stage 16's
  one-electron derivative classes land. It does not need that stage's ERI derivative path.
- **Phase 2 Stage 17's second-derivative tier** gates the **CPKS** half only, because plain
  CPHF has no kernel term. So this stage's CPHF core and Stage 17 may proceed in parallel after
  Stage 16. Only this stage's CPKS
  extension waits on Stage 17.
- **Phase 2 Stage 10** (`done`) supplies the converged RHF/RKS wavefunctions (MO coefficients,
  orbital energies) the solve consumes. It is landed, which is why Phase 2 is the right home.
- **Phase 2 Stage 13** (MPI) is **not** a prerequisite. Its being newly-ruled as Phase 5's
  dependency does not reach into this stage. The large-system response band is matrix-free CG
  on one node, per the response plan's own bands.
- Cross-module seam to read before briefing: the vendored `linalg` seams (Spectra dense,
  amgcl explicit-CSR) that the medium and small bands ride, and `scf`'s converged-state
  surface.

## First action and order of magnitude

**First commit:** the smallest end-to-end slice that proves the solver — the orbital-Hessian
matvec for the **HF** case plus the `(ε_a − ε_i)` diagonal preconditioner, validated by
finite-field SCF on H2/STO-3G, that is the same quantity computed by running SCF in a small
applied electric field. That anchor is the donor's own unit test
(`docs/phase4/phase4-stage42-cphf-cpks-plan.md`, "H2 (STO-3G) CPHF with dipole perturbation vs
finite-field SCF"), so the acceptance evidence is pre-agreed. The electric-field
perturbation is used before the nuclear-displacement one only because it needs no Stage 16.
The nuclear-displacement RHS follows.

**Size:** order **2–4 weeks**. Both donors size the solver alone much smaller: Phase 3's
CPHF task is 4–5 days, and Phase 4's whole CPHF/CPKS stage is 3–4 days. That gap is exactly
the finding. Both estimates were written for a stage that *assumed the derivative
infrastructure already existed* — Phase 4's Stage 4.2 even routes the nuclear-displacement case off
to "Stage 4". This stage carries what they assumed: the band ladder, the CPKS kernel
form, the nuclear-displacement perturbation and the per-band validation.
