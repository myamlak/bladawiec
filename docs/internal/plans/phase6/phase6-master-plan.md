# Phase 6 Master Plan — Geometry / TS / Vibrations

**Status:** planned.
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Deliver geometry optimizations (minimum and transition state), vibrational analyses, and reaction path following (IRC/NEB) for all methods available in Phases 1-5.

Dependencies (**CORRECTED 2026-09-17 — the previous list had this phase's dependency
inverted; see "Dependency correction" below**)

Phase 2 derivatives + orbital response (**NEW, 2026-09-17**: Stages 16, 17 and 18 — derivative
integral infrastructure, the DFT derivative layer, CPHF/CPKS orbital response. These are what
Stage 6.2's HF/DFT gradients consume, and they carry no Phase 3/4/5 prerequisite.)

Phase 5 multireference (for CASSCF gradients)

Phase 3 correlation (for **correlated** gradients — MP2/CC)

Phase 4 response (for TDDFT gradients)

molecule, symmetry, basisset, integrals, scf all functional

Dependency correction (2026-09-17, owner-ruled — READ THIS BEFORE SCHEDULING ANY STAGE)

**The inversion.** This phase's cheapest deliverable is an HF or DFT geometry optimisation. It
was, until today, gated behind the *most expensive* things in the plan: the list above pointed
at Phase 3 for gradients, and Phase 3's gradient stage (3.5) carried the derivative-integrals
and CPHF tasks; Phase 4 carried CPHF/CPKS as its own stage 4.2 and deferred "analytic 2e
integral derivatives" past itself. So HF/DFT geometry waited on RI-MP2 being frozen and on the
response stack, while the machinery it actually needs — **integral derivatives, the DFT
derivative layer, and the orbital-response solver** — had **no owning stage anywhere**. An
external architecture review found this; the owner ruled the infrastructure into **Phase 2 as
Stage 16 (derivative integrals), Stage 17 (the DFT derivative layer: grid + functional
derivatives) and Stage 18 (CPHF/CPKS orbital response)**, in that order, integral derivatives
before orbital response. **The inversion was in the dependency edges, not in the phase order.**

**What this phase consumes, per stage (marked, not deleted — the implementations stay here):**

| This phase's stage | Consumes | Note |
|---|---|---|
| 6.1 Function Evaluation Framework | Phase 2 **Stage 18** | its `AddResponseEquation` / `ComputeTotalGradient() via Z-vector (Handy-Schaefer)` **is** Stage 18's solver; the generic driver stays here |
| 6.2 Gradient Implementations — **`ScfGradient` (HF) and `DftGradient`** | Phase 2 **16 + 18**; DFT also **17** | the HF/DFT gradient *implementations* stay here; the machinery they call is Phase 2's |
| 6.2 — `Mp2Gradient`, `CcsdGradient`, `CcsdTGradient` | Phase 3 (3.5/3.6) | correlated gradients; unchanged |
| 6.2 — `CasscfGradient`, `Caspt2Gradient`, `Nevpt2Gradient`, `DmrgGradient` | Phase 5 | unchanged |
| 6.2 — `ResponseGradient` (TDDFT/TDA, EOM-CC) | Phase 4 (4.1/4.2/4.4) | unchanged |
| 6.3 Internal Coordinates, 6.4 Optimization Framework, 6.7 Reaction Path, 6.8 Constrained Optimization | 6.2's **HF/DFT** subset | **can start early — see below** |
| 6.5 Hessian Management, 6.6 Vibrational Analysis | 6.2 + Phase 2 **Stage 16** | the **analytic** path needs second integral derivatives (deferred under Stage 16), so these start on the numerical-Hessian fallback |
| 6.9 Integration | all of the above | unchanged |

**What can start early (the fixed inversion, stated as the review proposes it).** Once Phase 2
Stages **16 and 18** land and Stage 6.2's **HF/DFT gradient subset** exists — and only that
subset — **Stages 6.1, 6.3, 6.4, 6.7 and 6.8 can proceed**: i.e. **HF and DFT geometry
optimisation and transition-state search land immediately after the derivative work**, without
waiting for correlated gradients. Stages 6.5/6.6 can start early on the HF/DFT side too, on the
numerical-Hessian fallback, with the analytic path arriving when Stage 16's second-derivative
increment does. **Correlated geometry waits for correlated gradients** — no MP2/CC/CASSCF/TDDFT
optimisation is scheduled before Phase 3 Stage 3.5, Phase 4 Stage 4.4 or Phase 5 lands, exactly
as before. Phase 2's own new-stages block and sequencing notes carry the other side of this,
including what in Phase 2 is a prerequisite (its Stage 10 is landed; its Stage 9 owns the
`excgrid` repo Stage 17 extends).

Design Principles
Lagrangian-based gradient driver — one generic engine that methods provide energy pieces + required response equations

Internal coordinates as primary optimization space (redundant internal coordinates via Wilson B-matrix)

Separate optimizer from evaluator — Optimizer consumes FunctionEvaluator interface

Analytic Hessians where available, numerical fallback where not

Hessian updates (BFGS, SR1) to reduce Hessian recomputation cost

TRIM/Trust-region for TS searches, not just line searches

Risk Mitigation
Highest risk: CASSCF gradient convergence (orbital optimization + CI gradient) — prototype on H2O first

Second risk: Hessian indexing for large systems (in-core vs. out-of-core) — use HDF5-backed storage

Third risk: TS search convergence (P-RFO can oscillate) — include NEB as fallback

Fourth risk: Numerical Hessians for large systems — analytic implementation is mandatory

Phase 6: Stage-by-Stage Plan
Stage 6.1: Function Evaluation Framework
Goal: Core abstractions for energy, gradient, and Hessian evaluation across all methods.

Deliverables:

FunctionEvaluator<Derived> CRTP base:

ComputeEnergy(const Coordinates&) → Energy

ComputeGradient(const Coordinates&) → Vector

ComputeHessian(const Coordinates&) → Matrix (optional, method may defer)

ComputeEnergyGradientHessian() (combined, for efficiency)

GradientDriver: Lagrangian-based gradient driver

AddEnergyPiece(Energy, response_terms)

AddResponseEquation(ResponseEquation)

ComputeTotalGradient() via Z-vector (Handy-Schaefer)

MethodGradientRegistry: each method registers its gradient implementation

HessianCalculator: analytic Hessian (method-specific) or numerical fallback

Coordinates abstraction: internal coordinates vs. Cartesian coordinates

Tests:

Unit tests for FunctionEvaluator CRTP with toy methods

Gradient driver test: H2O with analytic vs. numerical gradient (via finite difference)

Hessian test: H2O with analytic vs. numerical Hessian

Dependencies: Phase 5 all methods, molecule for coordinate transformations

Timeline estimate: 3-4 weeks

Stage 6.2: Gradient Implementations for All Methods
Goal: Analytic gradients for all methods from Phases 1-5.

Deliverables:

ScfGradient: HF/DFT gradients (RHF, UHF, RKS, UKS) — **consumes Phase 2 Stages 16 + 18** (added 2026-09-17: integral derivatives, and the CPHF/Z-vector solver). The implementation stays here; the machinery it calls does not.

DftGradient: DFT gradients with XC functional derivatives — **consumes Phase 2 Stages 16 + 17 + 18** (the grid + functional derivative layer is Stage 17)

Mp2Gradient: RI-MP2 gradients (Z-vector)

CcsdGradient: CCSD gradients (one- and two-particle density matrices)

CcsdTGradient: CCSD(T) gradients (via density matrices)

CasscfGradient: CASSCF gradients (orbital + CI contributions)

Caspt2Gradient: CASPT2 gradients (Z-vector)

Nevpt2Gradient: NEVPT2 gradients (Z-vector)

ResponseGradient: TDDFT/TDA, EOM-CC gradients

DmrgGradient: DMRG-CASSCF gradients

Tests:

HF gradient for H2O: analytic vs. numerical (finite difference)

MP2 gradient for H2O vs. pyscf reference

CCSD gradient for H2O vs. reference

CASSCF gradient for H2O vs. reference

Dependencies: Stage 6.1; **Phase 2 Stages 16/17/18 for the HF and DFT gradients** (added 2026-09-17); Phase 1-5 method implementations for the correlated and multireference ones. **The HF/DFT subset alone unblocks Stages 6.3/6.4/6.7/6.8** — see "Dependency correction" at the top of this document.

Timeline estimate: 6-8 weeks (parallelizable across methods) — **worth re-scoping at kickoff**: the HF/DFT slice is the earliest, smallest and least dependent part, and should be its own first increment rather than held behind the correlated gradients. The stages that consume that subset are 6.3, 6.4, 6.7 and 6.8.

Stage 6.3: Internal Coordinates
Goal: Redundant internal coordinates (Z-matrix-like) for efficient optimization.

Deliverables:

InternalCoordinate class:

Stretches (bond distances)

Bends (angles)

Torsions (dihedral angles)

Out-of-plane coordinates (if needed)

WilsonBMatrix: B-matrix for Cartesian → internal coordinate transformation

CoordinatesConverter: Cartesian ↔ internal coordinate transformations

RedundantInternalCoordinates: automatic generation from connectivity

NaturalInternalCoordinates: improved coordinates for better convergence

CoordinateConstraints: fixed coordinates, frozen atoms, symmetry constraints

Tests:

B-matrix for H2O: Cartesian → internal → Cartesian round-trip

B-matrix for benzene: 30 atoms, 66 coordinates, test rank and inversion

Coordinate constraints: fixed bond length optimization (H2)

Dependencies: Stage 6.2, molecule connectivity — **the HF/DFT gradient subset of 6.2 is sufficient, so this stage can start early** (2026-09-17)

Timeline estimate: 3-4 weeks

Stage 6.4: Optimization Framework
Goal: Core optimization algorithms (minimum and transition state).

Deliverables:

Optimizer base class:

UpdateCoordinates(), ComputeConvergence()

ConvergenceCriteria: {energy, gradient, displacement, step size}

Minimizer: energy minimization algorithms:

SteepestDescent (fallback only)

ConjugateGradient (Fletcher-Reeves, Polak-Ribiere)

QuasiNewton (BFGS, L-BFGS for large systems)

RfoMinimizer (RFO step with Hessian eigen-following)

GdiisMinimizer (GDIIS, Pulay-style)

TsOptimizer: transition state search algorithms:

PRfoSolver (P-RFO: partitioned RFO)

EigenFollow (follow one mode downhill)

NebSolver (nudged elastic band) for initial TS guess

OptimizerFactory dispatches based on input

LineSearch: Wolfe conditions, Armijo, backtracking, or exact

Tests:

Minimizer convergence: H2O potential energy surface (minimum)

Minimizer convergence: benzene (large molecule, L-BFGS test)

TS optimizer: H2O → H + OH transition state (via P-RFO)

NEB: H + H2 → H2 + H (barrier)

Dependencies: Stage 6.3, Stage 6.2 — **the HF/DFT gradient subset alone satisfies the 6.2 half, so HF/DFT geometry optimisation and TS search can start early** (2026-09-17, the fixed inversion)

Timeline estimate: 4-5 weeks

Stage 6.5: Hessian Management
Goal: Efficient Hessian handling (analytical, numerical, updates).

Deliverables:

HessianManager:

Stores Hessian in HDF5 (via storage module) for large systems

ComputeAnalyticHessian() for available methods

ComputeNumericalHessian() (finite difference) fallback

HessianUpdate:

BFGS update (Davidon-Fletcher-Powell)

SR1 update (symmetric rank-one)

Bofill update (for TS searches)

TrustRegion:

Dogleg method (Powell)

TRON (Trust Region Newton)

HessianPreconditioner:

Diagonal scaling

Eigenvalue filtering (for TS searches)

Tests:

Analytic Hessian: HF/DFT for H2O vs. numerical

Hessian update: BFGS convergence for simple quadratic

Hessian update: SR1 for Rosenbrock function

Hessian storage: HDF5 round-trip for benzene

Dependencies: Stage 6.4, storage module — **the analytic path additionally needs second integral derivatives, which are an increment deferred under Phase 2 Stage 16; start on the numerical-Hessian fallback** (2026-09-17)

Timeline estimate: 3-4 weeks

Stage 6.6: Vibrational Analysis
Goal: Harmonic vibrational frequencies, IR intensities, thermochemistry.

Deliverables:

VibrationalAnalysis:

Hessian → vibrational frequencies

Mass-weighted Hessian (via atomic masses)

Project out rotations/translations (zero-frequency modes)

IR intensities: dipole derivatives (via finite difference)

Thermochemistry:

Translational, rotational, vibrational contributions

Enthalpy, Gibbs free energy, entropy

Partition functions (harmonic oscillator approximation)

FrequencyShift:

Scaling factors for frequency correction

Anharmonicity (via VPT2, optional)

Tests:

H2O frequencies vs. reference (pyscf or psi4)

H2O thermochemistry vs. reference

Benzene frequencies vs. reference

Dependencies: Stage 6.5, Phase 7 properties (dipole derivatives)

Timeline estimate: 3-4 weeks

Stage 6.7: Reaction Path Following
Goal: IRC and NEB for reaction path following.

Deliverables:

IrcSolver: intrinsic reaction coordinate (Fukui)

Following steepest descent from TS

Mass-weighted coordinates

Energy profile along IRC

NebSolver: nudged elastic band (Jónsson, Mills, Jacobsen)

Images along reaction path (springs + perpendicular forces)

Climbing image NEB (CI-NEB) for TS refinement

Energy profile along NEB path

ReactionPathAnalysis:

Energy barrier, reaction energy

Transition state identification

IRC path visualization (XYZ trajectory)

Tests:

IRC: H2O → H + OH (from TS to reactants/products)

NEB: H + H2 → H2 + H (barrier)

IRC vs. NEB for same reaction (compare energy profiles)

Dependencies: Stage 6.4 (TS optimizer), Stage 6.2

Timeline estimate: 3-4 weeks

Stage 6.8: Constrained Optimization
Goal: Optimization with constraints (fixed coordinates, frozen atoms, symmetry).

Deliverables:

ConstraintManager:

Fixed coordinates (cartesian or internal)

Frozen atoms

Symmetry constraints

Distance/angle constraints (Lagrange multipliers)

ConstrainedOptimizer:

Projected gradients (B-matrix projection)

Lagrange multipliers for constraints

Penalty methods for soft constraints

ModRedundantInternalCoordinates:

Automatic constraint handling in internal coordinates

Tests:

Fixed atoms: H2O optimization with frozen O (should optimize H only)

Distance constraint: H2 with fixed bond length

Symmetry constraint: D6h symmetry for benzene

Dependencies: Stage 6.3, Stage 6.4

Timeline estimate: 3-4 weeks

Stage 6.9: Phase 6 Integration
Goal: End-to-end geometry optimization, TS search, and vibrational analysis workflows.

Deliverables:

Unified input schema:

[optimization]: method, coordinates, constraints, convergence

[ts_search]: method, initial TS guess, P-RFO/NEB

[vibrations]: frequencies, thermochemistry, IR

[irc]: following TS to products

GeometryDriver: orchestrates optimization → frequencies → thermochemistry

TransitionStateDriver: TS search → IRC → product optimization

BenchmarkSuite: geometry optimization benchmark set (theoretical benchmark set)

ResultOutput: optimized geometry, frequencies, thermochemistry in JSON

Tests:

H2O minimum: geometry optimization → Hessian → frequencies → thermochemistry

H2O → H + OH TS search → IRC → H2 + O

Benzene optimization → D6h symmetry preservation

Full workflow from input to result JSON

Dependencies: All previous Phase 6 stages

Timeline estimate: 3-4 weeks

Total Phase 6 timeline: ~30-40 weeks (7.5-10 months)

---

## Detailed stage docs

- Stage 6.1: `docs/phase6/phase6-stage61-function-evaluation-framework-plan.md`
- Stage 6.2: `docs/phase6/phase6-stage62-gradient-implementations-plan.md`
- Stage 6.3: `docs/phase6/phase6-stage63-internal-coordinates-plan.md`
- Stage 6.4: `docs/phase6/phase6-stage64-optimization-framework-plan.md`
- Stage 6.5: `docs/phase6/phase6-stage65-hessian-management-plan.md`
- Stage 6.6: `docs/phase6/phase6-stage66-vibrational-analysis-plan.md`
- Stage 6.7: `docs/phase6/phase6-stage67-reaction-path-following-plan.md`
- Stage 6.8: `docs/phase6/phase6-stage68-constrained-optimization-plan.md`
- Stage 6.9: `docs/phase6/phase6-stage69-integration-plan.md`

---

## Consult findings

- `phase6-consult-findings.md` — the review corrections to apply to this phase's plans.
- `phase6-consult-findings-internal-coordinate-crossover.md` — gap 1 of the phase-7 Q-190 ranking, split to this phase on 2026-09-24.
