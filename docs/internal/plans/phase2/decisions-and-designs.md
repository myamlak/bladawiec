# Phase 2 — what was decided, and what was designed

This document holds the decisions the owner took and the designs the external reviewer returned.
Both are dated 2026-09-20. It is the reference the stage plans are written against, so no plan has to
guess what was settled. It also means no lane re-opens a question that already has an answer.

Everything here is stated in words rather than reference numbers. Every entry says what it changes.
Where a decision contradicts a stage plan, this document wins and the plan needs the fix.

---

## Part one — the owner's decisions

### What Phase 2 must deliver

- Meta-GGA functionals: those that read the kinetic-energy density as well as the density and its
  gradient.
- A double-hybrid skeleton: the machinery wired and the seam defined, with the correlation maths
  left to a later phase that owns it.
- Dispersion in both common forms, the older one that already works and the newer one. Dispersion is
  the weak attraction between separated molecules.
- Good scaling for DFT (density functional theory), with grid pruning included.
- A CUDA path that does as much work on the device as possible, shaped by the transfers it avoids
  rather than by the kernels it ports.
- Gradients good enough for geometry optimisation.
- Analytic second derivatives, enough for harmonic vibrational frequencies.

### The order

**The functional tier goes first.** Of the seven, it is the first visible milestone. It is the
shortest step to a visibly wider code, because it lands inside the grid-and-functional library. That
library already exists, with its own tests and its own continuous integration. The other six do not
stop. This only sets what gets designed first.

### Choices taken

**A device key is added to the run input.** There is none today. The builder kind already implies
which device a run uses. The owner wants an explicit key anyway, so a run can state what it requires
instead of leaving it to be inferred.

**Disk-backed rungs stay opt-in only.** There is no automatic fallback to disk and there will not be
one. The documentation currently implies a fallback exists. That sentence gets corrected. The
selection order is: direct screened, then batched or blocked, then recompute, then disk last.

**The CUDA build tree is rebuilt**, at a cost of roughly 101 GB. This is what allows the freshness
check over that tree to be promoted from an advisory reporter to a real gate.

**The response machinery gets its own module.** The solver stays a general facility in the
linear-algebra module. A new module owns the physics: the orbital-Hessian operator, the right-hand
side, and the state surface. It sits above the integrals and self-consistent-field (SCF) modules.
This adds a module to the enforced dependency order, which is why it is recorded rather than assumed.

**Harmonic frequencies are analytic, with no numerical fallback.** Asked whether finite differences
of the analytic gradients were acceptable as an interim route, the owner ruled against it. The
analytic second derivative is the deliverable, not an optimisation of it. The consequence is that
the phase must carry the whole chain: first-derivative integrals, the coupled-perturbed solver (the
solver for how the orbitals respond to the perturbation), and the second-derivative integrals. The
integral-derivative layer is therefore designed for second derivatives from the start rather than
extended to them later.

**Meta-GGA functionals get the full maximal coverage**, on the same reasoning that made the
existing functional set maximal: a functional is cheap once the machinery exists and expensive to
add later. The reviewer warned that a large set means several cannot be verified properly, and
that an unverified functional is worse than an absent one. That warning is accepted as a risk and
answered by the verification channels. Anything that lands must be checkable against an external
reference or an exact condition. Anything that cannot be is not landed.

**Geometry optimisation belongs to this phase**, as a milestone after the gradients rather than a
capability left to a later phase. **The coordinate system is part of it**: internal coordinates
rather than Cartesian. A Cartesian step spends itself undoing rotations and translations that change
no energy. The steps it does take are not adapted to the shape of the surface. The machinery to
build and maintain that coordinate set is the body of the milestone, not a detail inside it.

**The carried-forward worklist is rewritten to stand alone.** Every one of its items named a
document that had been deleted as its home. Each item now has to carry its own substance, its
evidence from the code, and its closing condition.

**The private material stays where it is and stops being tracked.** The plans, the internal tooling,
the local benchmark corpus and the harness records remain on disk in their current paths. They are
excluded locally rather than by a tracked ignore file, so the list of private paths does not itself
become published. A fresh clone of the public repository therefore reproduces the public tree only.
The private material is not reproducible from a clone and lives in exactly one place by the owner's
choice.

**The public repository keeps one commit, with the release tag on it.** Once continuous integration
is green on the pushed revision, the tag moves onto that revision. The earlier commit then loses its
only reference and disappears.

---

## Part two — the designs the reviewer returned

### The device key

**It is a requirement, not a preference.** This project refuses rather than substitutes, so a
preference would silently run elsewhere when the named device was unavailable. That is the one thing
the house rule forbids.

**It is optional, and when omitted the device follows from the builder kind.** When present it is a
hard constraint.

**It can only narrow, never widen.** Each builder kind belongs to a device class. The direct
screened build, the density-fitted Coulomb with linked exchange, the combined density-fitted path
and the fast-multipole path are host builds. The two GPU paths are device builds. The key may name
a device only inside that class. Naming a device outside it is refused when the input is validated,
before any work starts. The refusal names both sides of the conflict: the builder kind and the
device requested.

**Its values** name a device class, and for a device build an index: the host, the device, or the
device with an index. There is deliberately no "auto" value, because auto is a preference in
disguise. It would be a hidden fallback. A caller who wants the engine to choose omits the key.

**Why narrowing is the right shape.** It is the only design in which the key can never contradict
the builder kind. A contradiction is not valid input, so it is rejected rather than resolved.
It also keeps faith with the project's principle that device, like symmetry and threading, is a
consequence of the work description rather than an independent axis. The builder kind describes the
work. The key narrows where it may run.

**What a refusal says.** The builder kind, the device requested, the implied device class, and the
missing capability. If the device is an index that is not present, the refusal names the missing
device. Nothing falls back, and no different builder is substituted.

**What the run record carries.**

- The builder kind.
- The device requirement as stated.
- The Coulomb half's algorithm, and the device it actually ran on.
- The exchange half's algorithm and device.
- The combined entry, where a builder does not separate the two halves.

If the key was omitted, the record carries the derived device. If it was present, the record carries
both the requirement and the resolved device. It also records whether the compatibility check passed
and which rule was applied. A refused run produces no record, but the refusal is logged with the same
fields.

**The compatibility table is the design.** Without it the key becomes the independent axis the
project's own principle forbids.

### The input contract for the functional library

**Meta-GGA needs a third quantity, and the contract grows to carry it.** The least disruptive shape
is a small structure holding pointers to separate contiguous arrays, plus the output arrays, a
version number, and a mask saying which inputs are present. The arrays are one for the density, one
for its three gradient components, and one for the kinetic-energy density.

**Why a structure of arrays and not a field on a flat signature.** Existing functionals read only
the density and its gradient and ignore the new quantity, so nothing becomes a special case. The
mask is what prevents silent zeros. If a functional requires the new quantity and the mask says it
is absent, the library refuses by name rather than reading an array that was never filled. The same
check is done by the caller before the call and by the library inside it. That is cheap, and it
matches the house rule. Separate contiguous arrays also keep the shape usable on a device. That
matters, because a device path is planned on top of this contract.

**The convention for the new quantity must be written down before any code.** The failure this
guards against is subtle. A factor-of-two difference between this library and a reference package
passes every local check, because the energy and its derivative share the wrong convention. It then
surfaces only later, against a different reference. The convention is to be fixed explicitly, and
checked against a reference that does not share it.

### Dispersion

**It does not belong in the functional generator.** The functional machinery evaluates pointwise on
a grid. Dispersion is a function of geometry, element types and parameters, evaluated over atoms.
Putting them in one generator would force the functional side to know about geometry, which is the
wrong boundary. Dispersion gets its own submodule and its own generated code. It may use the same
symbolic toolchain, with its own scripts.

**Both forms live in one submodule behind one input key**, which names the form explicitly. Two
independent keys are forbidden, because that would allow both to be requested at once. Requesting
both is refused by name. Giving one form's parameters while the other is selected is refused by
name, naming the unexpected parameter and the form that was selected. Parameters without a selected
form are refused. Default parameters are used when a form is selected and none are given. The record
states which parameter set was used. Each form has its own strict parameter set, with no aliases
between them.

### The double-hybrid skeleton

**The boundary is a provider interface.** The double-hybrid owns the exact-exchange fraction and the
density functional, computes both, and then calls a correlation provider. The interface is declared
now and not implemented now. When no provider is present the run is refused by name. That refusal is
the declared gap rather than a hole.

**The interface must be defined at the level of a reference wavefunction and a correlation energy**,
plus whatever the relaxed density or response needs later. It must never be defined at the level of
a specific correlation method. Defining it in terms of the obvious first implementation is the
failure mode. The skeleton looks finished, and the later phase has to reopen the seam to implement
something else.

**The test that the seam is real is a mock provider** that returns a constant. If a mock satisfies
the interface, the interface does not secretly depend on a method.

### The derivative and response chain

**The route to harmonic frequencies is the analytic one**, as the owner ruled. The alternative,
differentiating analytic gradients numerically, is correct but costs one full gradient per displaced
coordinate. It was rejected.

**The integral recurrence takes a derivative order parameter** rather than gaining separate
first-derivative and second-derivative functions. This is what lets the second derivative be added
without replacing the first.

**The solver is a ladder**: a dense direct solve for small systems, a sparse iterative solve for
larger ones, with the orbital Hessian applied matrix-free. The preconditioner is the diagonal of
that Hessian, which is approximately the difference between virtual and occupied orbital energies.

**A small-gap fallback is required.** When the gap between occupied and virtual orbital energies is
small — near-degenerate systems, some transition-metal cases — the diagonal preconditioner is poor.
The solver can converge slowly, or converge to the wrong answer, and a small residual will look like
success. The solver must detect a small gap and either switch to a denser method or better
preconditioner, or refuse. It must never silently return a wrong answer.

**The solver accepts multiple right-hand sides.** One right-hand side for a first-order property.
One per nuclear coordinate for the second derivative. Solving them together or in sequence is the
solver's decision, based on their number and the memory available. Building it for a single
right-hand side is the mistake that makes it unusable for the second derivative.

**Where it lives.** The solver and the matrix-free operator interface go in the linear-algebra
module, and know nothing about orbitals, integrals or SCF. The physics goes in the new response
module: the orbital-Hessian operator, the nuclear-displacement right-hand side, the state surface.
That module depends on linear algebra, integrals and SCF. Physics in the low-level module would
break the dependency order. The solver in the response module would be duplicated later.

**The existing screening must become derivative-aware, not be replaced.** A screen tests an integral
value. The derivative of a screened integral can still be significant. On a small molecule almost
nothing is screened and a finite-difference check passes. On a large one, contributions are lost.
This is the classic way a gradient implementation passes on a small system and fails on a large one.
There must remain exactly one screening mechanism, and it must bound the integral and its
derivative together. A tighter tolerance for derivatives is an acceptable alternative if measured.

**The grid cutoff derivative must not be dropped.** The partitioning is a fuzzy-cell scheme with a
cutoff, so the partition function is piecewise and its derivative is too. The derivative of the
cutoff is commonly omitted. Whether it can be omitted is a measurement, not a judgement: if the
error is above the accuracy target it stays in. For the second derivative the second derivative of
the switching function is needed as well. The functional library must expose derivatives of the
grid with respect to nuclear motion, including the cutoff term. Without that, the main code cannot
assemble an accurate gradient.

**The fitting coefficients respond to nuclear motion.** In a density-fitted gradient the fitting
coefficients are determined by a least-squares fit, so they move when the nuclei move. Treating them
as fixed gives a gradient that looks plausible and is wrong. The check is against a finite difference
of the *fitted* energy, never against an exact energy.

### The order of the phase-1 loose ends

The reviewer's ordering for the stage that comes first, with the reasons kept because the reasons
are the useful part:

1. **Design the device key and the record fields first**, on paper. It costs little and it prevents
   reading the input parser, the driver and the record writer twice.
2. **The input conformance gaps and the disk-backed store wiring together**, in one pass, because
   they touch the same three files and can share fixtures.
3. **The protocol records and dispositions**, before the timed acceptance run, because the dry-run
   walkthrough and the machine-state record set are part of that protocol.
4. **The two build defects, and the device-tree rebuild.** The size shortfall is measured before it
   is fixed. The rebuild leg is reproduced and fixed rather than marked flaky. The rebuild is
   scheduled as a window, and the freshness check is not promoted to a gate until it completes.
5. **The timed acceptance run last**, on a frozen and green revision, with the machine idle.

**Why this order and not another.** Fixing the build defects before the code changes risks
reintroducing them. Running the acceptance before the schema and the key are frozen writes a record
that cannot be compared with anything. Splitting the input work from the store wiring reads the same
files twice. Leaving the protocol records until after the acceptance means reconstructing what the
machine state was.

### Failure modes worth guarding against

Each of these is a way the work looks finished and is not.

- **The timed run measures a machine that was not quiet.** The run completes and the record looks
  green because the harness only checks that it finished. Record machine state continuously: load,
  free memory, commit charge, frequency governor. Also use a canary that measures interference.
- **A conformance field records the raw input rather than the resolved value**, or a demoted flag
  still reads as enforced. Test the semantic value, not the field's presence.
- **The store payload records a temporary path**, or the reader assumes a different schema version
  than the writer wrote. Use a stable path, an integrity hash, and one central accessor for the
  version that both sides read.
- **The size shortfall is "fixed" by disabling a feature or stripping symbols.** Require a cause
  before changing anything. A negative result means correcting the record rather than inventing a
  fix.
- **A unit conversion in the protocol records is wrong by a factor of a thousand** and every later
  comparison is silently off. Write the factor down and test it against a known count.
- **A convention mismatch that passes every local check.** This is the meta-GGA hazard above. It is
  the reason at least one reference must not be generated by this project's own toolchain.

---

## What this document changes

- The stage plans that describe the disk rung's fallback, the device input, the functional tiers or
  the derivative chain now contradict a decision recorded here and need updating.
- The plan for the stage that runs first needs the design step added ahead of its first commit.
- The module dependency order gains the response module.
- The failure-mode list above is the review checklist for anything built under it.

---

## Part three — the device path

The reviewer's answer on moving the exchange-correlation term — the part of the energy the density
functional supplies — onto the device. It is a design in its own right and it changes what the
contract must carry.

### What lives where

**Resident on the device across every SCF iteration:** the grid points and their weights, the
partition weights, and — where memory allows — the basis-function values and their derivatives at
the grid points. All of these are iteration-invariant: they depend on the geometry and the basis
set, not on the density. Recomputing them on the host every iteration is wasted work, and this is
the first thing to fix.

**Transferred once per iteration:** the density matrix down, and the Kohn-Sham matrix back. That is
the single round trip, and the exchange-correlation term has to be fused into it rather than adding
a second one.

**Never transferred:** the density and its gradient at the grid points. These are computed on the
device each iteration from the density matrix, because they change with it.

**Only the total exchange-correlation energy scalar is reduced and returned**, together with the
Kohn-Sham matrix. The potential matrix is assembled on the device and added there.

### Where the obvious design is wrong

The naive port moves the functional evaluation to the device and leaves the grid and basis values on
the host. It then sends the density and its gradient down and brings the potential's derivatives
back up each iteration.

**That worries about the wrong transfer.** For three thousand basis functions the density matrix is
about 72 MB, while a few hundred thousand grid points of density and gradient is about 10 MB. The
transfer is not the cost. The cost is that the expensive part, assembling the potential matrix,
stays on the host. That part scales as grid points times basis functions squared, and the device
sits idle while it happens. **Moving the evaluation without moving the assembly buys almost
nothing.**

### The memory constraint, and the blocking that answers it

The basis-function values at the grid points are the hard constraint. At three hundred thousand grid
points, three thousand basis functions and five components, that is roughly **36 GB in double
precision**. It does not fit, so it cannot simply be kept resident.

**What is resident:** the density and potential matrices (basis functions squared, so tens of MB
each), the grid arrays, the partition weights, and the basis-set parameters — exponents,
coefficients, centres and angular momenta — which are small.

**What is tiled:** the grid. Points are processed in blocks sized so the block's basis values fit
comfortably, and the potential is accumulated into a device-resident matrix across the blocks. This
bounds device memory and keeps the single round trip. **Where memory allows, the whole basis-value
array is computed once and kept**, which is the faster path and also the one that permits the matrix
multiplications described below. Where it does not, the values are recomputed per block, which
trades transfers for device compute.

### How the two paths stay honest

**They cannot be bit-identical**, and the design should not pretend otherwise. Parallel reductions
sum in a different order, contraction differs, and the transcendental functions differ between a
host library and a device one. What is achievable is a bound, and the right tests are three
separate ones rather than one loose energy comparison:

1. The functional evaluation alone, on a fixed density, host against device, with a tolerance
   derived from the expected rounding error.
2. The full potential matrix for a small system, against a high-precision reference.
3. The whole SCF, converging to the same energy and density within a tight tolerance.

A bit-identical mode is possible by forcing one summation order on both sides, but it costs
performance and is a debugging tool, not a production path.

### What the contract must carry, while it is being changed anyway

The structure of separate contiguous arrays is right for the device. **Two additions are expensive
to retrofit and must go in now:**

- A stream handle for asynchronous execution.
- Workspace management: a workspace pointer plus a query for the size needed, so the library never
  allocates internally.

Also worth adding now:

- An explicit memory-space flag, so the library knows whether its pointers are host or device.
- The number of points in the block.
- A mask saying which fields are present and which derivatives are wanted, so the library can skip
  work.
- An opaque handle to the functional's own parameters.
- A version.

A batched interface that takes several grid blocks in one call reduces launch overhead and is worth
having.

**Keep the functional's contract pure**: density and its derivatives in, energy density and its
derivatives out. It must not know about basis functions, and it must not assume the grid weights
have already been folded in. The device integrator that consumes it needs its own separate
contract. That contract is the piece whose design decides whether the single round trip is
preserved.

### Failure modes, beyond the obvious

- A missing factor of two in the gradient term gives a **correct energy for a nearly uniform
  density** and wrong forces, so an energy-only test never sees it.
- The device uses a pruned grid while the host does not; the difference is small on small molecules
  and large on big ones.
- Single precision is used silently, and small test molecules hide it.
- Some angular momenta are unhandled, and the tests only exercise the light ones.
- A race in the potential accumulation that only appears at particular grid or basis sizes.
- It looks fast in a benchmark and is slow in a real run, because the benchmark's basis values fit
  in memory and the real run's do not, or because the benchmark measures one iteration and the real
  run pays for transfers that are not overlapped.

### What the reviewer would attack, and what the owner is missing

The attack is on the assumption that **recomputing the basis functions on the device every iteration
is cheap enough**: Gaussian evaluation involves exponentials and recursion, and it can easily
dominate the exchange-correlation cost. Trading a large transfer for a large amount of device
compute may be a bad trade, and it is a measurement, not a judgement.

The more important omission is that **the potential assembly is a matrix multiplication.** If the
basis values are stored on the device, both the density evaluation and the potential assembly can go
through a tuned matrix-multiply library rather than element-wise kernels, which is much faster.
Recomputing the basis values forfeits that, which turns the memory question into a performance
question with a sharper answer than it first appears.

Also named:

- Fold the grid and partition weights into the functional derivatives before assembly, so a
  multiplication and a memory pass disappear.
- Exploit the symmetry of the density and potential matrices to halve the work.
- Handle hybrids by adding the exchange-correlation contribution into the same matrix the exact
  exchange is already going into.

### Still open

**The cooperation question is not answered here.** This is the answer to the device path as it was
originally put: what lives where, what the naive design gets wrong, and how the two paths stay
honest. Whether the host and the device should work *at the same time*, and what that costs, is a
separate question and is the subject of the follow-up consult.

---

## Part four — CPU and device working together

The owner asked for the host and the device to work together when a device is present. The
reviewer's answer is that the general form of that is not worth building, and it names what is
worth building instead.

### The answer, first, because it is a correction

**Do not build a general split of the Fock build or the exchange-correlation assembly between the
host and the device.** What is recommended instead is a **strict alternation**: the device owns the
density-independent heavy kernels, the host owns the serial spine, and there is one transfer per
iteration. Where overlap is wanted, it should be the overlap of density-independent integral
evaluation with the host's diagonalization — not a split of the assembly.

### Why the obvious cooperation does not pay

On a card with strong double precision the device dominates both the integral build and the
exchange-correlation assembly, and the host's share of that work would be small — of the order of
five to twenty percent. The join before the diagonalization sits on the critical path, and it costs
at least a matrix reduction and a barrier. **The arithmetic does not close:** a few percent is being
bought with a synchronisation that can cost as much or more, and the faster the device, the worse
the trade.

**The real serial spine is diagonalization, density formation and the convergence accelerator, and
all of it is host work.** The device cannot help with it unless the diagonalization itself moves to
the device. So the binding constraint is not the parallel part at all — it is the part that cannot
be parallelised, and adding a join to the parallel part makes the serial part wait longer.

**What the host should do:** diagonalise, accelerate convergence, form the density, handle input and
output, screen, and control. Keep the device's data resident and let it do the heavy kernels.

### The four splits, and why each fails on a fast device

- **By grid-point block.** Genuinely parallel, and the join is a sum of partial matrices. But the
  cost per grid point varies, so the balance is poor, and on a fast device the host's share is
  tiny while the join cost is not. It survives only when the device is *slower* than the host —
  which is not the target.
- **By integral batch.** The join is a sum of partial Coulomb and exchange matrices, and the
  balance is irregular because screening varies. On a fast device the host contributes little. It
  is better used as a pipeline than as a same-iteration split.
- **By matrix tile.** No reduction is needed because the tiles are disjoint, but every tile needs
  integrals over all shells, so the balance is uneven and the barrier before the diagonalization
  still hurts. Not worth it.
- **By task** — one processor on the grid, the other on the integrals. The join is one addition,
  but the split ratio is static and varies with the molecule, which makes it brittle.

### The split that was missed, and it is the useful one

**Two-electron integral evaluation does not depend on the density matrix.** So the device can
evaluate shell-quartet integrals while the host diagonalises, buffer them, and contract them against
the new density once the host produces it. That keeps both processors busy without putting the host
on the critical path of the current build.

**The cost is buffer memory.** Too small and the device stalls. Too large and memory is under
pressure. If the whole integral set fits, it is computed once and reused every iteration. The build
then becomes memory-bound, while the diagonalization dominates. If it does not fit, a bounded buffer
buys limited overlap.

**And if the buffering cannot be kept simple, do not overlap at all.** Strict alternation is an
acceptable answer, and it is the recommended default.

### How the owner would know a split is wrong

Measure the **host's serial fraction**: the share of the iteration spent in diagonalization, density
formation, convergence acceleration and communication. If that fraction is already above about a
fifth on a host-only run, no amount of splitting the parallel work can give more than about a
five-fold speedup, and the realistic gain is far less.

Then measure the **join cost**: reduce a dummy matrix of the same size from device to host. If the
join is more than a few percent of the host's build time, abandon the split. Measure **integral
evaluation as a fraction of the host build**. Below about a third, the pipeline is not worth
building. And on the real target, measure **how long the device sits idle during the host's
diagonalization**. Below about a tenth of the iteration, there is no room to overlap anything.

**These are ratios, and that is why they are worth taking here.** They are far less distorted by
this laptop's weak double precision than absolute times are.

### The decision that is right on a strong card and wrong here

**Strict alternation, with no host/device split of the build, is the correct design on a card where
double precision is strong. It looks wrong on this laptop**, where the processor's help can appear
to pay simply because the device is weak. The instruction is to make that decision on reasoning and
not on measurement here.

One more, in the same direction: **no single-precision arithmetic anywhere.** On a strong card there
is no need for it, and on a weak one the temptation to use it for the exchange-correlation term or
the integrals is bad for chemistry.

### The failure mode to expect

The cooperating design is *correct*: the mathematics is the same. It looks good in a benchmark
taken on a weak card, because there the host really does help a weak device. On a strong card the
device finishes its share quickly and then **waits at the join for the host**, whose partial matrix
is on the critical path. The total time is then worse than if the device had done all of it.
Correctness tests use small molecules, where the host's share is large. Production uses large ones,
where the device should dominate. A dynamic work queue does not fix it either: the tail latency
remains, with the device idle while the host finishes the last tile.

### The less clever version, which is the recommended one

One device stream, one host thread pool, strict alternation. The device does all the integral
evaluation and all the exchange-correlation work. The host diagonalises and accelerates convergence.
There is one transfer per iteration. **Avoid manual streams, events and unified-memory
arrangements**: they are what rots.

If overlap is wanted anyway, the only one worth having is the integral evaluation overlapped with
the host's diagonalization, behind a fixed-size buffer with simple double buffering. **If that
cannot be kept simple, it should not be built.**

**Owner's ruling (2026-09-20): accepted.** The cooperation requirement is amended to the strict
alternation above, with the integral overlap optional and conditional on it staying simple. What
the owner originally asked for — both processors working at once on the Fock assembly — is
withdrawn on the reviewer's reasoning rather than on a measurement. This machine cannot make that
measurement honestly.

---

## Part five — the vibrational target moves past harmonic

**Owner, 2026-09-20:** the goal is **anharmonic vibrational frequencies**, with **vibrational
configuration interaction** named as a possible route.

**Why this is a change and not a detail.** The plan reaches harmonic frequencies through an analytic
Hessian, and stops there. Anharmonic frequencies need the third and fourth derivatives of the energy,
a cubic and quartic force field. Nothing in the plan produces those, and they change what the
integral-derivative layer has to be built for. The harmonic work is unchanged and still first. What
changes is that the layer beneath it is designed knowing higher orders are coming, rather than being
extended to them later.

**What it does not change:** the ruling against finite differences for the second derivative stands.
Whether the higher orders should be analytic, numerical, or a hybrid of the two is a separate
question and is the subject of a consult rather than an assumption.

---

## Part six — the serial spine, and whether it should stay on the host

The previous part concluded that the host owns the serial spine and the device owns the heavy
kernels. The reviewer was asked whether the diagonalization should move to the device, and the
answer partly reopens that.

### Is it the bottleneck, and when

The dense symmetric diagonalization scales as the cube of the basis-set size with a heavy
constant, and much of it is memory-bandwidth bound rather than arithmetic. The integral build, with
screening, does not scale as badly and parallelises far more cleanly. **The crossover is somewhere
between five hundred and fifteen hundred basis functions, and lower once the integral build is on a
fast device.**

The practical reading for this project: **below five hundred basis functions the diagonalization is
not the problem** — the driver's own overhead is. Around a thousand the two are comparable. Above
two thousand, with a fast device doing the integrals, the diagonalization clearly dominates.

### If it dominates, use the vendor's solver

**Do not write a blocked eigensolver against the vendor's matrix primitives.** The supported dense
symmetric solver is tested, and uses the best available reduction and divide-and-conquer kernels for
the architecture. A hand-written equivalent would be slower at every size that fits on one device.
It would also be an algorithm to maintain, which the project's own rule forbids.

**And moving it can remove a transfer rather than add one.** In the alternation design the Fock
matrix crosses to the host every iteration, because the host diagonalises it. If the diagonalization
moves to the device, the matrix never has to come back. That holds **provided the density formation
and the convergence accelerator's error matrix also move**, because both are small-matrix operations
that the device does easily. If they stay on the host, the eigenvectors come back and the new matrix
goes down. That is two transfers instead of one, which is survivable but not free.

### It does not have to be a full diagonalization every iteration

An iterative solver that computes **only the occupied pairs**, warm-started from the previous
iteration's eigenvectors, is the most valuable restructuring available. Its gain is largest exactly
where the iteration count is largest, in the late iterations where the matrix barely changes. And
the convergence accelerator does not need the virtual orbitals at all, only the density.

**The robustness caveat is real**: iterative eigensolvers stagnate or pick the wrong pairs when the
gap between occupied and virtual states is small, which is the transition-metal and near-degenerate
case. And the gain must not be paid for in iterations. A loosely converged solve early in the SCF
can send the density the wrong way and cost more iterations than the cheaper solve saves. The safe
form tightens the eigensolver's tolerance as the SCF converges, or switches to it only once the
convergence error has fallen.

### The route that removes the wall entirely

Density-matrix purification and sparse projected-gradient methods iterate on the density directly
and never diagonalise. For gapped systems they scale linearly, and published implementations beat
both the vendor solver and the standard libraries above roughly a thousand basis functions. **This
is a different program, not a drop-in**: it needs sparse matrix infrastructure, different
convergence theory, and careful handling of occupation numbers. Below about two thousand basis
functions it is not worth the complexity. Aiming at thousands of atoms, it is the only thing that
removes the cubic wall, and it deserves to be its own phase with its own validation.

### What to measure here, and it is three ratios

1. **Diagonalization time over integral-build time**, on the host, for the largest system available.
   Below about a fifth, there is no problem yet. Above about a half, a fast device pushes it past
   parity.
2. **Diagonalization time over total iteration time**, on the host. Above roughly a third, moving it
   to the device is worth designing for.
3. **How the diagonalization time grows with size.** If it grows faster than size to the two and a
   half, the asymptotic behaviour is already showing and the crossover arrives sooner than an
   operation count suggests.

**The instruction is not to measure device speedup here** — this laptop's device is too weak for
that number to mean anything. The host ratios and the scaling exponent are the numbers that travel.

### The failure mode

The plausible failure is a port that looks excellent and ships. The benchmark runs well-behaved
closed-shell molecules with clean gaps, shows a large speedup per iteration, and passes. In
production someone runs a transition-metal complex or a stretched bond, the matrix has
near-degenerate eigenvalues, and the density becomes sensitive to **the order the near-degenerate
eigenvectors come back in**. The convergence accelerator then amplifies that sensitivity. The run
oscillates, or converges to a different solution. The benchmark never saw it, because its molecules
had clean gaps.

Two lesser ones: the backwards transfer cost grows as the square of the size, and can overtake the
savings if the density stays on the host. And the single-precision path is much faster on consumer
devices, which is tempting. It passes energy benchmarks because the energy is forgiving, and quietly
degrades the convergence in exactly the hard cases.

### What the reviewer would attack — and this is the part that reopens the architecture

The assumption that **the serial spine must stay on the host at all.** The right shape is not "the
device does the parallel work and the host does the serial work". It is **"the device does the
parallel work, and the serial work is small enough that where it lives is a latency question rather
than a throughput question."**

Density formation and the convergence accelerator's error matrix are not intrinsically serial. They
are small-matrix operations, and moving them to the device removes the transfer the alternation
design still pays every iteration. The eigensolver itself is not monolithic either: the reduction
and the back-transformation are separable. The back-transformation can be fused with the density
formation, which a vendor call will not expose but which is still faster than what exists now.

**The concrete rule offered:** measure the diagonalization's share of the iteration. Below a fifth,
do nothing. Above two fifths, call the vendor's solver, keep the matrix on the device, form the
density there, form the convergence error there, and bring back only the small matrices the host
genuinely needs.

### Still open for the owner

**Where the serial work lives is now a live architectural question, and it contradicts a decision
taken earlier the same day**: that the host owns the serial spine. The two are reconcilable: the
host still owns the *control*, while the small matrix operations move. But the boundary has to be
redrawn deliberately rather than left as it was.

**Owner's ruling (2026-09-20): the boundary is redrawn now.** The device owns the heavy kernels and
the small matrix operations: the eigen solve, the density formation, the convergence error. The host
keeps *control*: it decides what runs, in what order, and when to stop. The per-iteration transfer
of the matrix disappears with the redraw.

**What this changes.** The alternation decision taken earlier the same day is amended, not reversed.
There is still no splitting of the build between the processors, and the device still does not wait
for a partial matrix from the host. What is withdrawn is the narrower claim that the serial spine's
*matrix work* must sit on the host. The reason to move it is that the work is small and the crossing
is not.

**What it commits the design to.**

- The vendor's dense symmetric solver, kept on the device, with the matrix never returning.
- The density formed there.
- The convergence error formed there.
- Only the small matrices the host genuinely needs crossing back.

The measurement-first route was offered and declined, so the size regime where this pays is asserted
rather than measured. That is worth knowing if the numbers are ever taken and disagree.

**What remains genuinely open.** Whether the full dense solve is replaced by an occupied-pairs
iterative solve. That is a separate question with a real robustness cost on near-degenerate systems,
and nothing here settles it.


---

## Open items found while correcting the plans (2026-09-20)

Recorded here so they are not carried in a message and lost, and so the corrections already made
are not re-derived by the next reader.

### Decided, and the plans now say so

Seven stage plans were corrected on disk: the close plan, the DFT integration plan, the functional
foundation plan, the GPU plan, and the three derivative and response plans. The corrections were:

- The disk force surface that does not exist was replaced with what the tree does.
- The three owner calls were marked taken.
- The two findings reported unfixed were marked closed.
- Every functional-library path moved to the pinned submodule.
- Meta-GGA's deferral was lifted, and second derivatives with it.
- The GPU plan's aim now states the redrawn boundary.
- The library's freshness gate was corrected to where it actually runs.

These files are private and untracked by design, so the corrections live on disk.

### Open, and each needs a decision rather than a correction

**Which functional tier the device evaluator supports.** The GPU plan says meta-GGA's extra quantity
stays out of scope "per the functional foundation's boundary". That boundary has now been lifted,
meta-GGA being the phase's first increment. Correcting the sentence would decide which tier the
device path carries, and that is a scope decision rather than a repair. **Open.**

**The functional library's release tag.** The foundation plan's later-cut section names a `v1.0.0`
signed immutable tag, while the pin is at `v0.1.2`. This may be an intent for a future cut rather
than a claim about today, in which case it is correct as written. **Open until said which.**

### Cosmetic, and to be fixed when those documents are next touched

- The master plan still lists the stale label fix as an outstanding item. That label is gone.
- A shipped API guide describes a builder as "from the QFMM skeleton". QFMM is the fast-multipole
  method. That is a description of the builder rather than a phase-status claim, so it was left. It
  is worth checking whether the description is still accurate when that page is next revised.

### A correction to the record itself

The instruction that produced the seven corrections misattributed two owner calls to the close plan.
**A device selector and a CUDA-tree rebuild are not mentioned in the close plan at all.** They sit
in the phase-1 remainder record, which already carries its own decisions-taken section. Only the disk
force posture was where I said it was. A correction pass sent on a faulty fault list would have
edited text that does not exist, so the attribution is recorded here rather than left in a message.

**Owner rulings (2026-09-20), closing the two open items above.**

**The device evaluator carries meta-GGA from the start.** The functional contract's device shape is
designed once, so the device path takes whatever the contract carries rather than a subset, and it
does not need revisiting when meta-GGA lands.

**The library's `v1.0.0` tag is an intent for the next cut, not a claim about today.** The plan
describes the version that release will carry; the pin is at `v0.1.2` and nothing is stale. Recorded
so a later reader does not read the line as drift.
