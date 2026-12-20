# Reading list, scaling, the planner, distribution, geometries

Five consult answers from 2026-09-20, recorded with what each changes.

---

## The reading list

**The working reference is Helgaker, Jorgensen and Olsen, *Molecular Electronic-Structure Theory***.
Its chapters on Gaussian basis sets and geometrical derivatives derive the translated-Hermite
recurrence in implementable form and treat derivative orders systematically. The 1984
Helgaker-Taylor paper has the variable transformation that reduces the derivative work, and the book
is clearer. Obara and Saika gives the undifferentiated recurrence. For three- and four-centre
derivatives the key is that a nuclear-coordinate derivative is a sum of derivatives with respect to
the Gaussian centres. The same machinery therefore applies after a shift.

**Response:** Pople and co-workers (1979) for the direct, non-iterative solution that made the method
practical. **Larsen and co-workers (2001) for the matrix-free formulation and the iterative
ladder.** That second one is explicitly about the ladder this design has.

**Grid derivatives:** Becke (1988) defines the fuzzy-cell partition and not its derivative.
**Franchini, Philipsen and Visscher (2013) gives the weight derivatives, in an appendix.** Johnson
and Frisch (1993) gives the kernel expressions for gradient-corrected functionals.

**Anharmonic:** **Barone (2005)** made perturbation theory black-box, including the force-field
construction from numerical differentiation of analytic Hessians and the resonance handling.

**Five to read first**, ordered by what changes a design if read early: the Helgaker derivative
chapters, the Larsen review, the Franchini grid-derivative paper, Barone, and Johnson and Frisch.

**Named traps:** deriving the derivative of a basis function with respect to its own centre and
forgetting that a nuclear displacement also moves the exponent origin. The ordering of orbital and
nuclear perturbations and the non-canonical contribution in the response equations. The partition
derivative, which the original paper does not give and the later one buries in an appendix. And the
near-singular terms perturbation theory produces when two modes are close, which need deperturbation.

**Attacked:** the assumption that the existing recurrence extends straightforwardly to arbitrary
derivative orders. That is credible **only if the recurrence uses a single derivative-order loop
rather than nested loops per order — and no reading list can tell me that. The code must be
inspected.**

**Missing:** whether derivative integrals are stored as an array over components or contracted
immediately into the derivative matrix. The standard reference assumes the latter. The device path
may require the former.

---

## Scaling

**The constant factor matters far more than the asymptotics at the sizes this code runs.** By
asymptotics I mean how the cost grows as the molecule gets bigger. Doubling
the system doubles the grid work and quadruples or cubes the integral work, so asymptotically the
integrals dominate. But at the sizes being measured the grid is already a large fraction, and the
excess points are pure waste.

**The pruning scheme to adopt** is radial-shell pruning with the smoothing modification that removes
the discontinuity at shell boundaries. Pruning means dropping grid points that contribute little to
the result. It is well tested and gives a large point reduction with negligible energy error for
gradient-corrected functionals. The error grows for meta-GGAs, which read the kinetic-energy density
as well as the density and its gradient. Their kinetic-energy density is more sensitive near the
nucleus.

**The levers, ranked.** Eliminate the excess grid points first: the largest single win and no new
algorithm. Then batch the grid evaluation, so points sharing an angular grid and a functional path
are done together. Then **screen points by density before evaluating the functional**, which is a
different thing from pruning the grid. Then the density-fitted Coulomb build, where the Coulomb part
of the Fock matrix is built from a fitted auxiliary density. Then the fast-multipole path, which only
matters well above these sizes. Then the device, which buys its
speedup only once the grid is already pruned, because an unpruned grid is bandwidth-bound rather than
compute-bound.

**The ranking changes when the functional gets expensive.** For meta-GGA the per-point cost rises
several-fold and grid reduction moves from marginal to compelling. The crossover is roughly where
functional evaluation exceeds the integral build.

**What to measure first, in ratios that survive a non-representative machine.** Grid time over build
time as a function of size and basis. The fraction of grid points where the density is below a
threshold. The points retained after pruning by radial shell. And the energy difference between
pruned and unpruned grids for a set with diffuse and non-diffuse bases.

**Attacked, and this is the finding to keep: the excess is a grid *construction* problem, not a
pruning problem.** Pruning a grid that is too large in the wrong place prunes the wrong thing.
**Measure where the excess points are — radial shells, angular points per shell, or the partition —
before pruning anything.**

**The failure to expect:** pruning is safe on neutral molecules with compact bases and wrong on
anions with diffuse ones. The diffuse functions extend into the region the pruning removes. The
error appears in the energy rather than in anything a casual user checks.

---

## The Fock-build planner

**The plan is two layers.** The planner is the component that decides how the Fock matrix is built for
a run. An observable layer a run record can carry: provider for each half,
accuracy, whether an intermediate was shared, the symmetry decision, the batching, the thread count,
the estimated memory. And an internal layer carrying the reasoning: the constraints checked, the
cost estimate that justified the choice, and any substitution with the equivalence class it was made
in. Every observable field must be derivable from the internal one.

**The constraint vocabulary**, which is what stops the planner becoming the matrix it replaced: a
shared shell-quartet pass; a shared threading team; shared memory bandwidth on the device; the
symmetry decision, since a shared intermediate cannot be used if the halves disagree; the memory cap;
and the device boundary, which forbids one half on each.

**No substitution across classes.** The classes are the direct screened, the density-fitted, the
combined, the fast-multipole (Coulomb only) and the device. Within a class the halves may be swapped
where the shared pass permits. Across classes a preference that cannot be honoured is a refusal.

**It absorbs the existing selector rather than sitting beside it.** It keeps the cost table as its
estimator and the measured crossover as a refinement of it. It wraps the
existing builders in a provider interface so each half can be called independently.

**The smallest useful version is two builders, not six** — the direct and the density-fitted — which
covers the owner's own example. The rest arrive gradually.

**Define the provider interface first.** The planner is only as honest as the interface it plans
over. If a provider does not expose its capabilities and constraints, the planner cannot state the
constraint it is supposed to expose. **The failure to expect is a planner that passes its tests while
planning something it cannot execute.** The test must therefore compare the plan against what
actually executed, not merely that the run completed.

---

## Distributed execution

**The old plan is not the right first step.** It distributes the shell-quartet loop of the direct
build. But if the device owns the kernels, that loop is host-side work that may be negligible
beside the kernel time. **What should be distributed first is the device kernel dispatch**, with the
host loop partitioned only if it is measured to be significant. That requires a measurement the old
plan never called for: the host-versus-device time breakdown in the current build.

**Ranks and devices are separate axes**, and the hazard is uneven device availability. A rank with
no device must contribute host-side work, or the plan must refuse. The simplest sound design requires
the same device availability on every rank.

**The derivative chain should not be distributed in this phase**, for a precise reason. A distributed
build has a fixed communication pattern, one reduction per iteration. A response solver is
iterative with an unknown iteration count, so its collectives are irregular and its performance
unpredictable at high rank counts.

**Boost.MPI is the wrong call for this code.** Its wrapper buys portability and a C++ interface at
the cost of a dependency that is not installed and does not build cleanly on Windows. **The
recommendation is the bare MPI interface with a thin wrapper of my own** — a few hundred lines, and
the Windows build stays under control.

**On Windows the genuinely hard parts** are the launcher, the build integration, and the threading
level the implementations support. The rest is tedious rather than hard. The reference
implementation's Windows exclusion is a symptom of the launcher, not a limitation.

**The failure to expect:** the reduction is not associative in floating-point arithmetic, so the
total energy differs between four ranks and thirty-two, possibly by more than the convergence
threshold. That can send the run to a slightly different solution. The test is a comparison across
rank counts against the single-process result, at a tolerance tighter than the convergence threshold.

---

## Geometry optimisation

**Redundant primitive internal coordinates, delocalised by the standard construction.** Generate
stretches, bends and torsions from the connectivity, which is easier automatically than a
non-redundant set. Then keep the eigenvectors with non-zero eigenvalues of the coordinate-derivative
matrix times its transpose. That gives a non-redundant set generated automatically for any topology.

**Maintaining it:** the fragile case is a torsion approaching linearity, where the derivative becomes
singular and the matrix ill-conditioned. The robust handling is to replace the coordinate rather than
freeze it.

**The conversion** is inverted through a singular-value decomposition with a threshold rather than
naively. The matrix can be nearly singular while formally full rank, and a naive inversion
produces **a plausible step in the wrong direction**. Monitoring the condition number and
regenerating the coordinate set above a threshold is the safeguard.

**The optimiser:** quasi-Newton with a trust region, updated as it proceeds, starting from a cheap
empirical approximate Hessian rather than a full analytic one — the analytic Hessian is for the
frequency check at the converged geometry, not for every step.

**Convergence** is judged on force and displacement together, which protects against declaring
convergence at a non-minimum. It does not protect against a saddle, and the only check for that is a
frequency calculation afterwards. **A geometry that has quietly changed connectivity** is the other
failure, and the test compares connectivity before and after.

**What it needs from the layers below:** energy and gradient **together**, since they come from the
same calculation. The gradient in Cartesian coordinates, which the optimiser converts. And a Hessian
at the initial and the converged geometry but not at every step.

**And the attack is a recommendation to take a dependency: do not hand-write this.** Mature,
open-source optimisers exist. Both are based on published algorithms, both are citable, and both
implement the coordinate machinery as well as the optimiser. Writing my own is justified only by
needing a feature they do not provide, and no such feature appears in the geometry-optimisation work
planned here. The owner's ruling that the coordinate system is part of the deliverable means
**exposing the coordinate choice and documenting it**, not writing the machinery from scratch.

---

## Owner rulings (2026-09-20)

**Geometry optimisation uses an existing library, conditional on its licence.** The owner's rule was
to use an external solution only if one exists with a fitting licence, and to write it in C++
otherwise. **geomeTRIC is BSD-3-Clause, the same licence as this project, so it fits.** The
alternative named by the reviewer, optking, could not be established as permissively licensed and
sits in an ecosystem that is copyleft. It is not the candidate unless its licence is verified.

The consequence to design for: **geometry optimisation becomes a Python-driven step calling the C++
code**, not a native capability inside the library. The project already has a Python side, so this is
an architectural choice rather than a new kind of component. But it is one. The interfaces the
optimiser needs from the gradient layer are now the interface a Python caller needs.

**Distributed execution uses the bare MPI interface with a thin wrapper of my own**, not the Boost.MPI
C++ wrapper. The reasons are the ones the reviewer gave: the wrapper buys a C++ interface at the cost
of a dependency that does not build cleanly on Windows, and the wrapper is a few hundred lines.
