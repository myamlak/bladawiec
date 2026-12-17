# Phase 5 Master Plan — Multireference + F12

**Status:** planned.
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Deliver production-ready multireference methods (CASSCF, CASPT2/NEVPT2) and explicitly correlated methods (R12/F12) with reduced-scaling THC/LSDF/QFMM infrastructure, building on the correlation engine from Phase 3.

Dependencies
Phase 3 correlation infrastructure (RI-MP2, CCSD, CCSD(T))

Phase 4 response theory (TDDFT/TDA, EOM-CC)

Symmetry-blocked tensor infrastructure (§10.5)

Distributed tensor contraction wrapper (CTF/TiledArray provisional from D31) —
**amended 2026-09-17: this was listed as a dependency the phase did not own.** The
work was in Phase 7 Stage 7.2; it is now **Stage 5.10** of this phase. The line stays
as the record of what the phase depended on and did not carry.

Block-sparse tensor layout (the §10.5 `SparsityPolicy` prototype) — **Stage 5.9**, added 2026-09-17

**Phase 2 Stage 13, the MPI-distributed Fock build** — the substrate every distributed
item in this phase rides. **Unlanded and deferred** (user ruling 2026-09-08; no
`find_package(MPI)`, no Boost.MPI, no `mpi.h` anywhere at HEAD `30ac4e05`). Stages
5.10 and 5.11 cannot start without it; the sequencing section below states what that
means for this phase's promise of distributed work.

Design Principles
Active-space abstractions are generic enough for CASSCF, CASPT2, NEVPT2, and selected-CI/DMRG hooks

Internally contracted formulation (Knowles-Handy/Werner-Meyer style) to minimize memory

F12 methods as decorators on existing correlation methods, not separate implementations

THC/LSDF integrated at the integral transformation level, not as post-hoc approximations

QFMM for reduced-scaling in the multireference regime

Unified solver interface behind which CASSCF, FCI, selected-CI, and DMRG can be swapped

Risk Mitigation
Highest risk: CASSCF orbital optimization convergence (Newton-Raphson vs. DIIS) — prototype on small systems first

Second risk: CASPT2 intruder states — include level-shifting from day one

Third risk: Distributed tensor contraction integration — commit to CTF vs. TiledArray before Phase 5 kickoff. **Re-homed 2026-09-17:** the risk moved with the work. The choice is **Stage 5.10's Step 2**, decided by measurement there, and the sequencing constraint is now the MPI gate (Phase 2 Stage 13) rather than the kickoff date.

Fourth risk: F12 geminal integrals — QFMM/R12 integration is non-trivial; phase in piecewise

Phase 5: Stage-by-Stage Plan
Stage 5.1: Active-Space Infrastructure
Goal: Core abstractions for active spaces, determinant/CSF representations, and the solver interface that CASSCF, FCI, selected-CI, and DMRG will implement.

Deliverables:

ActiveSpace class: {n_elec, n_orb, irreps, spin, symmetry-adapted subspace}

Determinant / CSF representations with symmetry labels

DeterminantSpace iterator (full CI in active space, or selected subspace)

SolverInterface<Derived> CRTP base:

ComputeEnergy(const Hamiltonian&)

ComputeEnergyGradient(ActiveSpace)

ComputeProperties()

Hamiltonian abstraction over active-space integrals:

One-electron + two-electron in MO basis

Direct CI Hamiltonian via σ = H * C (matrix-free)

SolverRegistry for FCI/selected-CI/DMRG dispatch

Tests:

Unit tests for active-space symmetry classification (H2O CAS(2,2), benzene CAS(6,6))

Determinant iterator correctness vs. manual enumeration for small spaces

Hamiltonian builder vs. pyscf reference for CAS(2,2) in STO-3G

Dependencies: Phase 3 integrals, Phase 4 response, symmetry module

Timeline estimate: 3-4 weeks

Stage 5.2: Full CI and Selected-CI Solvers
Goal: Working FCI (full configuration interaction) within active spaces, with selected-CI as the large-space fallback.

Deliverables:

FciSolver implementing SolverInterface:

Determinant-based full CI in active space

Symmetry-adapted Davidson diagonalization (matrix-free)

Spin-adapted CSF basis as an optional alternative

SelectedCiSolver (CIPSI-style):

Determinant selection by perturbation estimate

Variational + perturbative energy correction

Multi-reference Epstein-Nesbet (or CASPT2-like) PT2 correction

GroundStateSolver dispatch: FCI for small spaces, SelectedCI for large

Checkpoint/restart for selected-CI (HDF5 via storage module)

Tests:

FCI vs. pyscf for H2O/CAS(2,2), benzene/CAS(6,6)

Selected-CI convergence to FCI for small spaces (H2O CAS(2,2))

Scaling tests: LiH CAS(4,4) → CAS(8,8)

Dependencies: Stage 5.1

Timeline estimate: 4-5 weeks

Stage 5.3: CASSCF Orbital Optimization
Goal: Complete active space self-consistent field with stable orbital optimization.

Deliverables:

CasscfSolver implementing SolverInterface:

MCSCF energy: E = ⟨Ψ|H|Ψ⟩

Orbital optimization via Newton-Raphson (or Super-CI)

Active space definition (n_elec, n_orb, n_irrep, spin)

Two-step (optimize CI, then orbitals) with DIIS acceleration

Full one-step optimization (optional, for difficult cases)

StateAverageCasscf for excited states and state-specific

RestrictedActiveSpace (RAS) variant

CasscfGradient (analytic, via response equations)

Convergence: Trust-region, level-shifting, maximum overlap with previous orbitals

Tests:

CASSCF(2,2) for H2O → correct orbital rotations

CASSCF(6,6) for benzene → D6h symmetry preservation

CASSCF(4,4) for O2 → spin symmetry (triplet ground state)

Gradient tests: numerical vs. analytic for H2O CAS(2,2)

Dependencies: Stage 5.2, Phase 4 response (CPHF/CPKS for response terms)

Timeline estimate: 5-6 weeks

Stage 5.4: CASPT2 / NEVPT2
Goal: Internally contracted multireference perturbation theory.

Deliverables:

Caspt2Solver:

Internally contracted CASPT2 (Knowles-Handy/Werner)

Level-shifting for intruder states (imaginary shift, real shift)

Multi-state CASPT2 (MS-CASPT2)

RS2/RS2c variants

Nevpt2Solver:

NEVPT2 (n-electron valence state perturbation theory)

Strongly contracted (SC-NEVPT2) and partially contracted (PC-NEVPT2)

No intruder-state issues (by construction)

Common perturbation engine: PerturbationTheory base class with:

ComputeE1() (first-order correction)

ComputeE2() (second-order correction via response equations)

ComputeE3() (optional, for CASPT3)

PerturbationSolver dispatching to CASPT2/NEVPT2 based on input

Tests:

CASPT2 for H2O vs. pyscf (or Molpro reference)

NEVPT2 for H2O vs. reference

CASPT2 vs. NEVPT2 consistency for small systems

Conical intersection test (ethylene, H2CO) — gradient from CASPT2/NEVPT2

Dependencies: Stage 5.3, Phase 4 response

Timeline estimate: 6-7 weeks

Stage 5.5: F12 Explicit Correlation
Goal: F12 explicitly correlated methods (MP2-F12, CCSD-F12, CASPT2-F12).

Deliverables:

F12Decorator pattern (decorates any correlation method):

F12Hamiltonian: adds Slater-type geminal (STG) or linear r12 terms

F12Integrals: 3c/4c integrals with geminal basis (via QFMM or Rys)

F12Resolution: S† for commutator, ansatz 1/2/3

F12Energy: computes ΔE_F12 = E_F12 - E_conv

F12Mp2: MP2-F12 (most common)

F12Ccsd: CCSD-F12 (requires non-orthogonal orbital rotations)

F12Caspt2: CASPT2-F12 (state-specific and multi-state)

F12BasisSet: CABS (complementary auxiliary basis set) and auxiliary basis matching

CabsGenerator: automatic CABS generation from RI auxiliary basis

Tests:

MP2-F12 vs. reference for H2O/cc-pVDZ-F12

CCSD-F12 vs. reference for H2O/cc-pVDZ-F12

CASPT2-F12 vs. reference for H2O/cc-pVDZ-F12

Basis set convergence tests (cc-pVDZ → cc-pVTZ)

Dependencies: Stage 5.4, Phase 3 correlation, QFMM from Phase 2

Timeline estimate: 4-5 weeks

Stage 5.6: THC/LSDF and Reduced-Scaling QFMM
Goal: Tensor hypercontraction (THC) and least-squares density fitting (LSDF) for reduced-scaling multireference, plus QFMM for F12 integrals.

Deliverables:

ThcIntegrals: THC factorized integrals (pq|rs) ≈ Σ_μ X_pμ X_qμ X_rμ X_sμ

Interpolative separable density fitting (ISDF)

Randomized decomposition (randomized SVD)

Cholesky-THC hybrid

LsdfIntegrals: LSDF (least-squares density fitting)

New method (Lee, Head-Gordon) for auxiliary fitting

Potential for lower prefactor than RI

QFMMForF12: QFMM F12 integral evaluator (M2L for geminal kernels)

M2M/M2L/L2L for Slater-type geminal (STG)

Near-field exact/RI, far-field multipole expansion

ReducedScalingDecorator pattern:

Wrap CASPT2/NEVPT2 with THC/LSDF/RI fallback

Accuracy control via D31 preset

Tests:

THC vs. conventional integrals for H2O (small enough to verify)

LSDF vs. RI for H2O (error norms)

QFMM-F12 integrals vs. Rys quadrature (accuracy)

Scaling tests: benzene (THC/DFT) vs. conventional

Dependencies: Phase 2 QFMM, Stage 5.4, Phase 3 RI infrastructure

Timeline estimate: 5-6 weeks

Stage 5.7: DMRG Integration
Goal: Density matrix renormalization group (DMRG) for large active spaces.

Deliverables:

DmrgSolver implementing SolverInterface:

Quantum chemistry DMRG (White, Chan)

Sweeps + Davidson diagonalization for large active spaces

Symmetry-adapted DMRG (spin and spatial)

2-DMRG (for 2D systems)

DmrgHamiltonian:

MPO (matrix product operator) construction from active-space integrals

Compression via SVD

DmrgProperties: entanglement entropy, operator expectation values

DmrgCasscf: DMRG-CASSCF (orbital optimization with DMRG)

DmrgCaspt2: DMRG-CASPT2 (Perturbation with DMRG reference)

Tests:

DMRG vs. FCI for small spaces (H2O CAS(2,2), benzene CAS(6,6))

DMRG-CASSCF vs. CASSCF for small spaces

Scaling: trans-polyacetylene (C8H10) DMRG convergence

Entanglement entropy as diagnostic

Dependencies: Stage 5.3, Stage 5.4 (DMRG-CASPT2), potential external DMRG library if built-in too heavy

Timeline estimate: 6-7 weeks (could be shortened by wrapping external DMRG)

Stage 5.8: Phase 5 Integration and Validation
Goal: End-to-end multireference + F12 workflows, validation against benchmark set.

Deliverables:

Unified input schema for Phase 5 methods:

[method.casscf], [method.caspt2], [method.nevpt2], [method.f12]

Active space specification: active_electrons, active_orbitals, irreps

method = caspt2|nevpt2|dmrg-caspt2|mp2-f12|ccsd-f12|caspt2-f12

MultireferenceDriver: orchestrates CASSCF → CASPT2/NEVPT2 → F12

StateAverageDriver: SA-CASSCF → SA-CASPT2

ConicalIntersectionDriver: CASSCF/SA-CASPT2 gradients for MECI

Benchmark suite against benchmark set (small organic molecules, transition metal complexes)

Performance benchmarks: CASPT2 for C2H4 (10+ atoms), DMRG-CASPT2 for Fe-porphyrin

Tests:

Full workflow: CASSCF → CASPT2 → F12 for H2O

State-averaged CASSCF (H2O, ethylene)

DMRG-CASSCF vs. CASSCF for larger active spaces (benzene)

DMRG-CASPT2 vs. CASPT2 for benzene

Dependencies: All previous Phase 5 stages

Timeline estimate: 3-4 weeks

---

## Sequencing — the three added stages and the gate they wait on

**Added 2026-09-17 (owner ruling, on the external architecture review of
`.claude/agent-protocol/T2/Q-084.md`).** The review's finding: this phase promises
production multireference and explicitly correlated methods while **distributed tensor
contractions sit in Phase 7** — *too late if Phase 5 is meant to be production-ready*.
The owner ruled the review's first option: the enabling infrastructure moves **into
this phase**, ahead of the methods that need it. The three stages below are that move;
the rows are recorded at `docs/phase5/carried-forward-from-phase7.md`, and Phase 7's
Stage 7.2 plan stands, marked re-homed rather than deleted.

**Numbering is addition-order, not execution-order.** Stages 5.1-5.8 keep their
numbers — **nothing was renumbered**. 5.9-5.11 are numbered last because they were
added last, and their execution order is the dependency order below, which is not
5.1 → … → 5.11.

| Stage | Can start | Prerequisite of |
|---|---|---|
| 5.9 block-sparse tensor infrastructure | at kickoff — **needs no MPI** | 5.10 (structural), 5.6 |
| 5.10 distributed tensor contractions | **after Phase 2 Stage 13** | 5.4, 5.5, 5.7 production arms; 5.6 large-scale arms |
| 5.11 parallel QFMM | **after Phase 2 Stage 13** | 5.5 (F12 integrals), 5.6 (`QFMMForF12`) |

**The gate, stated so the promise is backed.** The review's own sequencing fact is
that Phase 2's **Stage 13 is the MPI-distributed Fock build**
(`docs/phase2/phase2-stage13-mpi-distributed-fock-plan.md`), and **it is not started**:
at HEAD `30ac4e05` there is no `find_package(MPI)`, no Boost.MPI and no `mpi.h` include
anywhere in the tree, and the stage is deferred by user ruling 2026-09-08 until the DFT
core (Stages 9-10) and the Q-056 measurement set land. If this phase now requires
distributed contractions, **it depends on MPI existing, which is Phase 2 Stage 13.**
A phase that promises distributed work carries the dependency that makes it possible;
if this phase reaches Stages 5.10/5.11 with Stage 13 still deferred, the promise is
unbacked and that is the moment to say so — not at Phase 5's close.

**Two known-serial facts the stages confront rather than inherit.** (1) **QFMM's
far-field tree-aggregation pass is serial**, by a reverse pre-order
children-before-parents traversal dependency — not by a density or a thread-count
choice, and not a configuration change. (2) **The disk-backed RI-J three-center path
has a symmetry ceiling of zero by construction** (D140) — an algorithmic property of
the zero-column criterion, not a fixture artifact, so it cannot be rescued by size. Both
are confronted in the stages below rather than inherited silently.

Stage 5.9: Block-Sparse Tensor Infrastructure
Goal: A block-sparse `SparsityPolicy` beside today's `Dense` on the landed `Tensor`
(D22) — the §10.5 prototype `docs/architecture.md:483-487` records as owed — so
contractions address blocks rather than elements.

Deliverables: `BlockSparsePolicy` on the §10.5 CSR-like index-array primitive; a
dense × block-sparse `contract(...)` specialization; the consumers — Stage 3.1.4's
block-backed storage variant (`docs/decisions.md:315`), Stage 5.6's THC factor tensors,
Stage 5.10's block index.

**Prerequisite of:** Stage 5.10 (a distributed tensor is addressed by block) and Stage
5.6's block-compressed factors. **Not** of Stages 5.1-5.3, whose active-space integrals
are dense and small.

Dependencies: `memory`'s `Tensor` (D22); **no MPI** — this stage can start at kickoff

First action and size: `BlockSparsePolicy` + the contraction specialization + the
block-absent ≡ dense conformance test — **~1 week** to that commit, **2-3 weeks** for
the stage

Timeline estimate: 2-3 weeks (see its own plan for the first-action sizing)

Stage 5.10: Distributed Tensor Contractions
Goal: A distributed contraction layer for the post-HF and multireference methods, and
the distributed driver arms over it — the CTF-vs-TiledArray choice (D31 provisional)
resolved by measurement, then CCSD, CASPT2 and NEVPT2 distributed.

Deliverables: `DistributedOptions` + the `DistributedTensor` contract with a **serial
reference implementation**; the library decision recorded with its measurement; the
distributed backend; distributed CCSD, CASPT2, NEVPT2; serial-vs-distributed equality
tests.

**Prerequisite of:** the **production arms** of Stages 5.4, 5.5 and 5.7, and Stage
5.6's large-scale arms. **Not** of Stages 5.1-5.3, which are single-node by design.

Dependencies: **Phase 2 Stage 13** (hard, unlanded); Stage 5.9; Stage 5.4 and Phase 3's
CCSD as the serial reference

First action and size: the interface header + the serial reference implementation + its
conformance test (executable with MPI absent) — **~2 weeks** to that commit, **6-8
weeks** to the acceptance criteria, and only after the gate opens

Timeline estimate: 6-8 weeks (re-scoped on re-homing; Phase 7's three-week shape
assumed MPI already existed)

Stage 5.11: Parallel QFMM
Goal: Distribution of QFMM's far-field passes across processes, so the reduced-scaling
Coulomb path serves this phase's F12 and reduced-scaling arms at scale.

Deliverables: the four-pass serial-share measurement; the `AggregateNodeMoments`
restructure it justifies; the distributed far-field passes; F12 geminal integrals
through the distributed path against the serial path; a bit-identity no-MPI
conformance leg.

**Prerequisite of:** Stage 5.5 (F12 geminal integrals at scale) and Stage 5.6
(`QFMMForF12`). Boundary against 5.6: 5.6 owns the geminal **kernel**, this stage owns
the **parallel traversal**.

Dependencies: **Phase 2 Stage 13** (hard, unlanded); the landed CPU QFMM (D54-D56)

First action and size: the four-pass serial-share measurement (a timed pass — quiet
window), which may legitimately close the stage early if the serial share is too small
to move — **~1 week** to that measurement, **3-5 weeks** to the acceptance criteria

Timeline estimate: 3-5 weeks (see its own plan for the first-action sizing)

**Total Phase 5 timeline: ~36-42 weeks (9-10 months).** *Amended 2026-09-17: the three
stages above add **~11-16 weeks**, so the phase's total is **~47-58 weeks** — but Stage
5.9 runs in parallel with the early stages and 5.10/5.11 are gated on Phase 2 Stage 13,
so the figure is a sum of stage sizes rather than a critical path. The original figure
is kept as the record of what the phase cost before the distributed work was moved into
it.*

---

## Detailed stage docs

- Stage 5.1: `docs/phase5/phase5-stage51-active-space-infrastructure-plan.md`
- Stage 5.2: `docs/phase5/phase5-stage52-full-ci-selected-ci-solvers-plan.md`
- Stage 5.3: `docs/phase5/phase5-stage53-casscf-orbital-optimization-plan.md`
- Stage 5.4: `docs/phase5/phase5-stage54-caspt2-nevpt2-plan.md`
- Stage 5.5: `docs/phase5/phase5-stage55-f12-explicit-correlation-plan.md`
- Stage 5.6: `docs/phase5/phase5-stage56-thc-lsdf-qfmm-plan.md`
- Stage 5.7: `docs/phase5/phase5-stage57-dmrg-integration-plan.md`
- Stage 5.8: `docs/phase5/phase5-stage58-integration-validation-plan.md`
- Stage 5.9 (added 2026-09-17): `docs/phase5/phase5-stage59-block-sparse-tensor-infrastructure-plan.md`
- Stage 5.10 (added 2026-09-17, re-homed from Phase 7 Stage 7.2): `docs/phase5/phase5-stage510-distributed-tensor-contractions-plan.md`
- Stage 5.11 (added 2026-09-17): `docs/phase5/phase5-stage511-parallel-qfmm-plan.md`

Re-homed rows: `docs/phase5/carried-forward-from-phase7.md`

---

## Consult findings

- `phase5-consult-findings.md` — the review corrections to apply to this phase's plans.
- `phase5-consult-findings-dmrg-active-space.md` — gap 3 of the phase-7 Q-190 ranking, split to this phase on 2026-09-24.
