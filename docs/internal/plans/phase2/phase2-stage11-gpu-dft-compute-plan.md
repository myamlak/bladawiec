# Stage 11 — GPU DFT Compute Path: Coding-Agent Implementation Plan

*Terms used throughout: RKS and UKS are the restricted and unrestricted Kohn-Sham DFT methods,
the density-functional counterparts of restricted and unrestricted Hartree-Fock; the SCF loop is
the self-consistent-field iteration that solves for the density; XC is the exchange-correlation
functional, with Vxc its potential and Exc its energy; AO means atomic orbital, the basis
functions the density is expanded in; J and K are the Coulomb and exchange matrices that make up
the Fock matrix; a kernel is one function launched to run in parallel across the GPU's threads.*

**Repo:** `myamlak/bladawiec` (qcx). **Source doc:** this stage's own outline in the
Phase 2 master plan (Stage 11), revised below. **Audience:** a coding agent picking
this up after Stage 9 and Stage 10 have both landed. This stage has a hard dependency on
both, not just Stage 9. Stage 9 is `excgrid`, the standalone library, pinned at
`external/excgrid`
since 2026-09-17 — not a `dft-xc` module, which does not exist (the
excgrid re-shape decision record). Stage 10 is the RKS/UKS integration.

**Repo-state reconciliation (2026-08-30, plan placement):** authored against
origin/main as it stood then, and reconciled against local main 341 commits later. The
deltas:

- The SYCL/OpenCL removal has **landed locally** (the GPU-seam retirement,
  2026-08-29, the three commits that removed the SYCL stub, the OpenCL/VexCL layer and
  the WSL install it left behind, committed but not yet pushed per the standing
  push gate). The before-you-start caveat on the dropped second backend is resolved.
- The docs moved into `docs/phaseN/` folders.
- The tiered
  density(+derivative) evaluator **already landed** in `grid` (`AoEvaluator::
  EvaluateDerivatives`, 2026-08-29). Stage 9's density-assembly sub-stage
  was re-scoped by the scaling-audit re-scope record to build **no new evaluator tiers**,
  so the evaluator decision and the device-evaluator sub-stage below are corrected from
  "port what
  Stage 9 will build" to "port what `grid` already has".
- QFMM (the quantum fast multipole method) completion was renumbered
  Stage 13 → **Stage 12** (the pre-retirement non-CUDA backend is dropped).
- The GPU
  precision ladder (the device compute-profile and precision-ladder record, 2026-08-30)
  is the current codification of the
  certified-bound pattern the end-to-end validation sub-stage references.

**Status:** COMPLETE as a coding-agent-executable plan, with one significant scope
correction from the master plan's original outline: **GPU QFMM tree traversal is
removed from this stage entirely** (see the QFMM prerequisite below). It isn't ready to be
started yet, and folding it in here would mis-scope the stage. What remains is
GPU-resident XC grid
evaluation feeding the existing GPU J/K Fock builder, a real, well-precedented
piece of work on its own.

---

## Before you start

1. **Re-verify state as always** — `git log --oneline -5` before trusting anything
   below.
2. **OpenCL/SYCL removal — landed with the GPU-seam retirement** (2026-08-29,
   the three commits that removed the SYCL stub, the OpenCL/VexCL layer and the WSL
   install it left behind; committed locally; push state per the standing gate). **This stage
   targets CUDA (NVIDIA's GPU programming platform) only, so no parallel-backend design
   consideration is needed.** This
   actually simplifies Stage 11 relative to the master plan's original framing,
   which implicitly had to keep a second backend in mind (the dropped non-CUDA
   backend sat right next to it). One clean backend to design against.
3. **niedoida relevance: checked, genuinely nothing found.** A search for
   CUDA/GPU-related content across niedoida's entire tree returned zero hits —
   unsurprising for a 2018 snapshot, but worth confirming rather than assuming, per
   this plan family's own established discipline. **Not load-bearing for this stage**
   — unlike Stages 7/9/10, there's no niedoida precedent to weigh here at all.

---

## The load-bearing prerequisites

### What "no CPU round-trip" can actually mean, given the existing GPU Fock builder's real contract

The master plan's original Stage 11 outline said this stage delivers "GPU-resident
grid evaluation... so a full RKS/UKS SCF iteration can run without a CPU round-trip."
Checked `integrals/include/qcx/integrals/gpu_fock_build.hpp` (Stage 4's
`GpuJkFockBuilder`, the class that builds the J and K matrices on the GPU; the
GPU-effectiveness record) closely. **This framing needs sharpening, not because it's
wrong, but because "zero round-trips" was never actually true, even for the existing
GPU HF path, and stating the goal precisely matters for scoping this stage correctly.**

`GpuJkFockBuilder::BuildFock` already does real device-side work (Schwarz-screened
J/K contraction on the CUDA device, per its own doc comment), but its public contract
takes a **host** `Eigen::MatrixXd`-shaped density in and returns a **host**-shaped
Fock matrix out. That is because `scf`'s `FockBuilderFn` seam (Stage 10's own seam finding:
the seam this stage's Vxc contribution must also flow through) is a host-side
`std::function` contract. **There is already one host↔device round-trip per SCF
iteration in the existing GPU HF path.**

**The boundary has since been redrawn, and this stage's aim with it — this is the one
significant amendment to the framing above.** The earlier reading no longer holds: the
round-trip was said to
stay because removing it would mean changing `scf`'s own iteration contract, and that is
out of scope. The boundary between the host and the device is redrawn
deliberately: **the device owns the heavy kernels *and* the small matrix operations (the
eigen solve, the density formation and the convergence error), and the host keeps
*control***, deciding what runs, in what order, and when to stop. **The per-iteration
transfer of the matrix disappears with the redraw.** The vendor's dense symmetric solver
is kept on the device, the density is formed there, the convergence error is formed there,
and only the small matrices the host genuinely needs cross back. What is **not** withdrawn:
there is still no splitting of the build between the processors, and the device never waits
for a partial matrix from the host.

**What this stage can actually deliver, precisely, is therefore two things rather than
one.** The density arrives on the device once (as it already does for `GpuJkFockBuilder`).
This stage's job is to compute the
XC grid contribution (density → grid evaluation → Vxc, Exc) **using that same
device-resident density**, accumulating Vxc into the same Fock matrix `BuildFock`
already assembles on-device, rather than
a separate CPU-side grid quadrature pass that would need its own independent
density transfer and its own separate Vxc-matrix transfer back. And on the redrawn
boundary the matrix itself stops crossing every iteration, so the transfer the old framing
accepted as permanent is not permanent. Both are stated here so a lane does not build an
interface the redraw then invalidates. Note that the size regime where the redraw pays is
asserted
rather than measured, and that is worth knowing if the numbers are ever taken and disagree.

### QFMM is CPU-only, with no CUDA files at all — GPU QFMM traversal is not ready to be scoped here, so remove it from this stage

Checked `integrals/src/internal/qfmm_*.{cpp,hpp}` (tree, multipole, geometry) and
`integrals/src/qfmm_fock_build.cpp`: **every QFMM file is `.cpp`/`.hpp`, none are
`.cu`.** Contrast with the ERI/Fock-build machinery this stage *does* build on
(`integrals/src/eri_cuda.cu`, `eri_cuda_fock.cu`, `boys_cuda.cu` — real, existing CUDA
kernels). **There is no GPU-resident QFMM tree or traversal to extend. It doesn't
exist yet, on either side.**

The master plan's own sequencing notes already flagged this as a possible split
point ("Stage 11 depends on... Stage 13 producing a traversable tree — these two
halves of Stage 11 could split into separate sub-stages"). **Resolving that flag now,
decisively: split it.** GPU QFMM traversal is removed from this stage's scope
entirely and deferred until Stage 12 (QFMM completion, renumbered), and the split is
now applied to the landed master plan (2026-08-30). One reasoning correction comes from
Stage 12's own plan (its framing correction,
`docs/phase2/phase2-stage12-qfmm-validation-plan.md`):
the CPU tree/translation-operator data layout is *already* finalized and production
(the three Stage 3 QFMM records). The operative reason GPU traversal is deferred is simply
that no CUDA
port of QFMM exists at all (zero `.cu` files, confirmed in this plan's own QFMM check),
which makes the future port a lower-risk increment than "guessing at an
undesigned tree layout" implied. The deferral decision itself stands unchanged. The
premature-generalization discipline behind it (Track B1's Morton-ordering
Phase-0 NO-GO) is the same. **This stage is GPU DFT compute path only.**

---

## Decisions

### Scope — decided: GPU-resident XC grid evaluation feeding the existing GPU J/K builder, nothing else

Per the two prerequisites above: this stage extends `GpuJkFockBuilder` (or sits alongside it as a
composed device-side XC term — see the device-side XC placement decision below) with a CUDA analog of Stage 9's grid
quadrature and AO evaluation, so RKS/UKS SCF iterations already using the GPU J/K
path (Stage 10's driver-side composition) get their Vxc
contribution computed on-device too, on the same device-resident density, rather than
through a separate CPU-side grid pass. Per the redrawn host/device boundary, the
matrix also no longer crosses to the host every iteration. GPU QFMM
traversal is explicitly out (see the QFMM prerequisite).

### Where the device-side XC term lives — decided: mirrors `GpuJkFockBuilder`'s own module placement, composed the same way Stage 10 already composes CPU Vxc

Stage 10's own placement decision had `driver` compose `integrals`' J/K with `excgrid`'s
CPU-side Vxc into a single `FockBuilderFn`. The GPU analog is a new
`excgrid`-owned CUDA grid-evaluation component (mirroring how `integrals` owns
`GpuJkFockBuilder` alongside its CPU `DirectJkFockBuilder`), composed by `driver`
into a GPU-backed `FockBuilderFn` that calls `GpuJkFockBuilder::BuildFock` and the new
device-side XC term together. That is **not** a change to `GpuJkFockBuilder` itself, since
`integrals` has no reason to depend on `excgrid` (Stage 9's own DAG-position
decision holds: the library is outside the DAG entirely, per the excgrid re-shape, and `integrals` doesn't
depend on it either). The composition happens where Stage 10 already put it, in
`driver`.

### The device-side grid/AO evaluator — decided: a CUDA port of Stage 9's tiered evaluator, not a redesign

Stage 9's own decision put the tiered evaluator in `grid`, and it has **already
landed**: `AoEvaluator::EvaluateDerivatives` (values, gradients, and hessians), 2026-08-29.
Stage 9's density-assembly work was re-scoped by the scaling-audit
record (2026-08-30) to build **no new
evaluator tiers**. This stage needs the same tiered evaluation running on the CUDA
device: a genuine port of the landed evaluator (grid-point-parallel kernel, one
thread or block per grid point evaluating AO values/gradients at that point), not a
different design. **Real, substantial new kernel-authoring work** — this is the bulk
of this stage's actual implementation effort, not a small wrapper.

### Exc must reach Stage 10's `EnergyContributionFn` without a separate host round-trip for the energy alone

Stage 10's own energy-tracking finding established that Exc has to be tracked as its own quantity, fed
through the new `EnergyContributionFn` callback, never derived from a Vxc trace. On
GPU, Exc is naturally a single scalar reduction over all grid points (already the
kind of reduction CUDA kernels do cheaply). **Decided: the device-side XC kernel
reduces Exc on-device and returns it as a single scalar alongside the (already
device-resident, per the scope decision above) Vxc contribution.** This avoids the separate
wasteful
round-trip that would result from computing Exc as an afterthought on the host from
transferred grid data.

---

## Sub-stage breakdown

### Device-side tiered AO evaluator (the bulk of this stage)

**Delivers:** the CUDA port of the landed `grid` tiered evaluator (the evaluator
decision above,
`AoEvaluator::EvaluateDerivatives`): values and first-derivative (gradient) tiers,
matching the landed shape, which also has a `derivs2`/Laplacian (hessian) tier. That tier is
not
ported here because no Stage-9/10 functional needs it, not because the tier doesn't
exist. The scaling-audit record re-scoped Stage 9's density-assembly work to no new tiers, and meta-GGA support is out
for this stage as well.

**Gated by:** Stage 9 fully landed (needs the CPU-side design to port from — the
evaluator itself is already in `grid` and does not gate on Stage 9) and its own
Windows/MSVC-independent concern (CUDA kernels — no Yacas/Windows-Yacas
interaction here at all, a genuinely separate toolchain question).

### Device-side XC energy/potential kernel

**Delivers:** consuming the device-side evaluator's device-resident AO(+gradient) values and Stage 9's
generated functional code to produce Vxc (accumulated
into the Fock matrix) and Exc (reduced to a scalar, per the Exc decision above). The
generated code is the committed, Yacas-generated C++ that plan's own generated-code section
describes, and it needs to itself be CUDA-callable. Whether that requires any change to how the
generated code is emitted, e.g. `__device__` annotations, is a real open question for
whoever implements this sub-stage, not resolved here.

**Gated by:** the device-side evaluator, and a real check (not performed in this pass) on whether Stage
9's generated functional code needs any CUDA-specific emission changes.

### Composition into a GPU-backed `FockBuilderFn`/`EnergyContributionFn` pair

**Delivers:** the `driver`-side wiring (the placement decision above) — a GPU-path analog of Stage 10's
`driver`-side RKS/UKS composition (that plan's own driver-side composition), calling
`GpuJkFockBuilder::BuildFock` and this stage's XC energy/potential kernel together. It returns the
combined Fock matrix through the existing single host copy-back and the Exc scalar
through Stage 10's `EnergyContributionFn`.

**Gated by:** the XC energy/potential kernel, and Stage 10 fully landed (needs the
`EnergyContributionFn`/schema/`ValidateCombination` mechanism to already exist —
this stage adds a new builder option to that whitelist, doesn't design the mechanism
itself).

### End-to-end validation

**Delivers:** an RKS/UKS run on the GPU path cross-validated against Stage 10's own
CPU-path result (that plan's own cross-check) for the same molecule/functional. Bit-identical
isn't the right bar. GPU fp32/fp64 lane certification (single- and double-precision
floating point), per the existing
`GpuJkFockBuilder` two-pass pattern, is the established precedent for how much
numerical divergence is acceptable and how it's bounded. It is now codified as the automatic
precision ladder (the device compute-profile and precision-ladder record, 2026-08-30: budget
arithmetic, escalation
layer, periodic fp64 referee), and this stage's certified-bound bar should follow the
ladder. A certified-bound agreement is the right bar.

**Gated by:** the composition sub-stage.

### Explicitly out of Stage 11's scope

GPU QFMM traversal (the QFMM prerequisite — deferred; a future increment beyond Stage 12, a port of the
already-finalized CPU tree layout (the three Stage 3 QFMM records); no CUDA port exists yet. Reworded here
2026-09-13 to the decisions section's own pickup-time wording — this bullet said "deferred until Stage 13
lands a CPU tree to extend", the renumbering residue the draft's cleanup item below tracks);
SYCL/OpenCL (per the before-you-start caveat, out of scope for this project now); meta-GGA/double-hybrid/
range-separated GPU support (inherits Stage 9's own scope boundary — this stage
extends whatever Stage 9 actually delivered, LDA/GGA/plain hybrids, nothing more).

---

## Module bootstrap — concrete edits

```
# integrals/ already has the CUDA-file-naming convention this stage should follow
# for the functional library's own device-side files. The library is `excgrid/` (the
# in-tree standalone repo at the monorepo root, per the excgrid re-shape), NOT a
# `dft-xc` module — every
# path below said `dft-xc/...` until 2026-09-13 and named a tree that does not exist.
# Relabelled to the tree that does; WHERE inside `excgrid/` the CUDA files belong, and
# whether they belong there at all (the repo's 2-leg CI is MSVC + GCC with no CUDA leg),
# is a pickup-time design decision this plan does not settle. e.g.:
excgrid/
  src/
    xc_grid_cuda.cu          # new — the device-side AO+XC evaluation kernel
                             #   (the evaluator and the XC energy/potential kernel)
    xc_grid_cuda.cpp         # new — host-side launch/orchestration wrapper
  include/
    xc_grid_cuda.hpp         # new — public contract, CUDA-runtime-free header
                              #   (mirrors gpu_fock_build.hpp's own stated policy:
                              #   "this header is CUDA-runtime-free... no Eigen in
                              #   this header")
```

```
# driver/src/run_driver.cpp — a GPU-path composition function alongside the
# existing CPU-path RKS/UKS composition from Stage 10's own placement decision.
# The GPU-HF
# wiring precedent is confirmed in-tree: the GpuJkFockBuilder::Create call in the
# Fock-builder selection — cite it by text, not by line (this file's lines move under
# active lanes: `:1642` -> `:4584` -> `:4658` in a single day; `grep -n
# 'GpuJkFockBuilder::Create'` is the durable form), and gpu/gpu_split are first-class
# builder options —
# **explicit opt-ins only**: the 2026-08-30 ruling that flipped the default to
# direct retired the model auto-selection an earlier draft of this line credited to the
# builder-selection record, and it did so
# with explicit-override + divergence-warning semantics — the direct precedent to
# mirror rather than invent independently.
```

---

## Stage 11 exit checklist

- [ ] The device-side tiered AO evaluator lands, values/gradients confirmed correct
      against Stage 9's CPU-side evaluator on a shared test case (not just "compiles
      and runs" — actual numerical agreement, following the fp32/fp64 certified-bound
      pattern the end-to-end validation sub-stage references).
- [ ] The device-side Exc/Vxc kernel lands; the open question the XC energy/potential
      sub-stage raises (does
      Stage 9's generated functional code need CUDA-specific emission changes) is
      actually resolved, not left open at this stage's completion.
- [ ] `driver`-side GPU composition lands; a new `ValidateCombination`
      whitelist entry (Stage 10's own whitelist pattern) explicitly permits this specific
      method/builder/backend combination and rejects everything else.
- [ ] The GPU-path RKS/UKS energy agrees with Stage 10's CPU-path result within the
      certified-bound tolerance for at least one shared test case.
- [ ] The phase status summary updated (`docs/phase2/steps_summary.md`).
- [ ] Before this stage is picked up: confirm Stage 9 and Stage 10 are both actually
      landed (this stage has a hard dependency on both, not a soft one). The
      OpenCL/SYCL removal landed with the GPU-seam retirement and the master plan's old
      Stage 12 was formally
      dropped and renumbered at plan placement (2026-08-30). Nothing is left stale; the
      only remaining item is recording the push confirmation when the standing push
      gate opens.

---

## DRAFT — amendments from the linear-scaling DFT and sparse-SCF consults (2026-09-08, pending verification)

**Status: DRAFT, appended only — nothing here overrides the ratified sections above.** Sources:
the document-analysis pass's findings, the literature digest, and the linear-scaling DFT
architecture consult's GPU-relevant
notes. The verify-first pass applies before any of it becomes ratified plan text.

**Verify-first verdict integration (2026-09-10).** The verify-first pass over this draft section
is recorded in
`.claude/lane-status/archive/q058-integration-lane.md`. It CONFIRMed the derivative-tier wording
fix's corrected wording
verbatim against the tree: `ao_evaluator.hpp:127-138` does fill hessians (6 entries/AO), so the
tier exists and the port scope is unchanged. It also CONFIRMed the literature-digest notes' GEMM-layout
citation as
correctly hedged: a design input, not a claim about what the paper proves for this codebase. The
answer could not verify the paper's own GEMM-layout content from the checkout, which is exactly why the
hedge stands. No text change follows from either verdict: the corrected sentence is already in
the derivative-tier wording fix as written, and **the evaluator-decision and device-evaluator body reword the last clause used to wait for HAS LANDED**
(`2026-09-10`, the change titled "drop the wrong 'no derivs2/Laplacian tier' claim"). The evaluator
decision now reads
"(values, gradients, and hessians)", and the device-evaluator sub-stage's "Delivers" line now
carries the wording fix's text
verbatim, including the "not because the tier doesn't exist" clause. (Corrected 2026-09-13: this
paragraph said the two body lines "carry the wrong claim until the pickup-time reword lands",
which the log of that change refutes.)

### The derivative-tiers wording fix (the document-analysis pass's finding)

The evaluator decision and the device-evaluator sub-stage describe the landed evaluator as "(values + first derivatives)" and assert "no
`derivs2`/Laplacian tier". The document-analysis pass tree-verified the opposite: `AoEvaluator::EvaluateDerivatives`
(`grid`, landed 2026-08-29) carries values + gradients + **hessians**
(`ao_evaluator.hpp:127-138`, 6 entries/AO). **The tree HAS a derivs2 tier, and the plan must not
claim it doesn't.** The practical scope is unchanged: this stage ports only the values and
gradient tiers because LDA/GGA needs nothing more (meta-GGA's tau needs stay out of scope per
Stage 9's boundary). Corrected wording for the evaluator decision and the device-evaluator sub-stage at pickup: *"a port of the landed tiered
evaluator's values and gradient tiers (the landed evaluator also has a hessian/derivs2 tier —
not ported here because no Stage-9/10 functional needs it, not because the tier doesn't
exist)."* The scaling-audit note stays (that record re-scoped Stage 9 to no NEW tiers). The error is only the
claim about the landed tier set.

### The renumbering-residue cleanup (the document-analysis pass's finding)

The "Explicitly out" bullet used to say GPU QFMM is "deferred until **Stage 13** lands a CPU
tree to extend". This plan's own QFMM prerequisite already carried the correction (Stage 12,
renumbered). Per Stage 12's own framing correction the CPU tree/translation-operator data layout is ALREADY finalized and
production (the three Stage 3 QFMM records). **Reworded in place 2026-09-13** to the wording below, so the
exit checklist's
"nothing left stale" sentence and this bullet now agree:
*"GPU QFMM traversal (the QFMM prerequisite — deferred; a future increment beyond Stage 12, a port of the
already-finalized CPU tree layout (the three Stage 3 QFMM records); no CUDA port exists yet)."*

### The linear-scaling DFT consult's GPU-relevant notes — the literature digest as design input

- **The batch-of-shellsets GEMM layout (the digest's own GEMM item, the GEMM-layout section of 2506.12501) is a design input for
  the device-side evaluator**: integrals/evaluations consumed on the fly in SIMD-sized
  batches, batch-level screening under the block-sparse sorted shell-pair order, never
  materialized as 4-index arrays. The grid-point-parallel kernel is organized as GEMM-shaped
  batches, not scalar recurrences.
- Fold the rest of the literature digest in at pickup (the document-analysis pass's sequencing note):
  - The V0/V1/V2 variant ladder and the V[ij,ab,cd,kl] layout (2405.01834).
  - Arithmetic-intensity budgeting as the variant-selection tool (2307.03452).
  - The AOT-vs-JIT data (AOT and JIT are ahead-of-time and just-in-time compilation; 2507.09772 covers JIT compile costs
    and register ceilings; AOT constexpr metaprogramming is the stronger default for qcx's
    fixed-L kernels).
  - The XC energy/potential sub-stage's open question resolved on repo-scaffold day: emit plain-C++
    functional kernels free of stdlib calls so they compile host+device (cheap now, expensive
    later).
- **Sequencing (the document-analysis pass's recommendation): this stage defers wholesale.** Hard-depends on
  Stages 9+10 and on `GpuJkFockBuilder` territory inside lean-owned integrals/. Pick up when
  those are landed, with the digest folded in.
