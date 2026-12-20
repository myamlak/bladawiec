# Implementation plans: the functional tier, the derivative chain, the device path

The three high-level implementation plans received on 2026-09-20, recorded as the sequence each block
is built in and the checkpoints that prove the shape before the expensive part exists.

> **Standing, 2026-09-21.** The derivative chain recorded here orders work **inside** Stages 16, 17
> and 18 — it does not compete with the master plan's authoritative line
> (`Stage 19 → 9 → 10 → 11 → 12 → 13 → 14 → 16 → 17 → 18 → close`), which decides when those stages
> are taken up. **The two are consistent; read this one for the order within the chain and the
> master plan for the order between stages.**

> **One reading to refuse, added 2026-09-22.** The chain's own list runs *first-derivative integrals
> → the response solver's linear algebra → the density-functional derivative layer*, and read as
> **stages** that is 16 → 18 → 17, which is **not** the master plan's order and is not what this
> document says. It names **work items inside those stages**, and the master plan's own sequencing
> notes carry the same nuance from the other side: the grid-derivative and kernel half of Stage 17
> has no dependency on Stage 16, and Stage 18's CPHF core needs only Stage 16's one-electron path —
> so the three genuinely interleave at the work-item level while the **stages** land 16 → 17 → 18.
> Where the two documents seem to disagree about a stage, **the master plan wins.**

---

## The functional tier

### The sequence

**Commit A cannot be split, and it is the foundation.** It freezes the versioned contract: separate
contiguous arrays, the mask bits, the extra field meta-GGA needs, the spin channels, host and device
pointers, the stream handle, the workspace handle, alignment and stride rules. It adds a null kernel
for both host and device and a round-trip test. Existing functionals keep working through a temporary
adapter that converts the old input into the new contract.

**After A, three things run independently**, and with one person they are sequential only by choice:

- **The adapter** for the existing functionals, with tests showing identical energies and potentials.
- **A hand-written meta-GGA reference** — one simple functional with an exact condition — which proves
  the extra field, the mask handling and the device-shaped contract **without depending on the
  symbolic generator**. Shape-proving, not power-proving.
- **The dispersion submodule**, which is geometry-based rather than density-based, behind one key
  naming the form.

**Then the symbolic generator for meta-GGA**, which depends on the toolchain. **If the toolchain
cannot handle the extra field, the fallback is to keep the hand-written reference and stop expanding**
rather than to fight it. Each generated functional lands with its own condition test.

**Then the two dispersion forms**, each landing with reference-energy tests, and **the double-hybrid
provider seam** — declared, not implemented, refusing by name when no provider is present.

### The interface that is frozen

The input and output structures, and the load-bearing parts are specifically **the mask bit
allocation, the versioning policy, the memory layout, the device pointer type, the stream handle and
the workspace management.** Every functional, every derivative tier and the device path depend on
them.

**And the contract must anticipate the derivative tiers now**: it should allow requesting first and
second derivatives, or at least carry reserved fields and a version-bump rule, because the derivative
block will need them.

### The verification, scheduled

Condition checks run alongside each functional — the developer runs them before committing, and the
whole set runs in continuous integration. **Dispersion is the known hole**: there is no exact
condition, so its gate is a reference-energy set rather than a condition, and **if the external
reference tool fails, that form is abandoned rather than fought.** The double-hybrid seam is gated by
its refusal test, there being nothing to compute.

### What it unblocks, and the risks

**Commit A is the piece that unblocks three things** — the derivative layer, the device path and the
provider seam. The largest plan risk is the symbolic toolchain; the early signal is a generator
failure on the first meta-GGA. The second is that **the meta-GGA gate may be too weak** — many
functionals pass the uniform-gas limit and differ elsewhere — and the early signal there is
functionals passing the condition while failing reference tests.

**What the consult would attack:** the hand-written reference quietly becoming a permanent fork, and
the dispersion gate being a reference set rather than a condition.

**What is missing:** **spin-channel handling inside the mask**, and a derivative-request API that the
derivative block will need.

---

## The derivative chain

### The sequence

**The first commit is the inspection**, and what it finds decides everything after it. If the
existing recurrence takes a derivative order, the first commit is instead a small shape proof: a
first derivative of a simple integral compared against numerical differentiation. **If it is nested
per order, the first commit is a refactor** into a single recurrence taking an order parameter, with
no new functionality and every existing test passing — and nothing else starts until it passes.

**Then derivative-aware screening, and it must land early.** It changes every integral path, and if
it lands late the derivative work silently drops integrals whose value is small and whose derivative
is not.

**Then the first-derivative integrals**, and in parallel **the response solver's linear algebra**,
which can be built and tested on synthetic matrices without any of the integral work. **Then the
response physics** on top of it, which does need the derivative integrals. **Then the
density-functional derivative layer.** **Then the second-derivative integrals.** **Then harmonic
frequencies**, which join the response solver, the derivative layer and the second-derivative
integrals. **Then the force field**, and **then the anharmonic frequencies**.

**Which parts are sequential only out of caution:** the response solver's linear algebra can start
before the derivative integrals finish, and the density-functional derivative layer can start once
the functional contract exists. Those should not be treated as strictly sequential.

### The checkpoints

After the screening: a small-value, large-derivative integral is not screened out. After the solver's
linear algebra: a synthetic multiple-right-hand-side system with a small gap exercises the fallback.
After the derivative layer: a grid derivative compared against finite differences. After the
second-derivative integrals: a numerical second derivative of the energy. After harmonic frequencies:
known frequencies for a small molecule.

### The unknowns, resolved

- **The grid's thresholds are made independent of the orbital-response thresholds**, with a test
  comparing two grid sizes; if they do not converge to the same threshold, derivatives use the finer
  grid.
- **Derivatives default to an unpruned grid.** Pruning is an optimisation to be layered on later.
  This survives whichever way the pruning question is answered.
- **The second-derivative layer returns a Hessian at a given geometry**, and the anharmonic layer does
  the finite differences. If analytic cubic and quartic constants arrive later, they replace the
  finite-difference layer. **And the variational solver must not be started without a named target
  molecule and frequency.**

### The slices, and the risks

**Three slices:** the analytic gradient; the analytic Hessian and harmonic frequencies; the
anharmonic frequencies. Each is useful on its own, and the geometry-optimisation block waits only on
the first.

The largest risk is the recurrence refactor, and the inspection is the early signal. Others: the
small-gap fallback may not converge; the grid derivative may not converge with the response; and the
finite differences for the cubic and quartic constants may be noisy.

**What the consult would attack:** **the finite-difference route for the cubic and quartic constants,
on the grounds that it may not reach the accuracy wanted.**

**What is missing:** **spin and open-shell handling in the response solver**, and a decision about
**symmetry in the derivative integrals**.

---

## The device path

### The sequence

**Commit A cannot be split**: the device contract is frozen, a null kernel is added, the host
fallback is added, and a round-trip test proves the interface, the stream, the workspace and the
fallback — not performance.

**Then the resident data** — the grid and the basis values at the grid points, allocated once and
kept, with the checkpoint being that no per-iteration transfer of them happens. **Then the
exchange-correlation term on the device**, which needs the resident data and the functional contract.
**In parallel, the matrix operations move to the device** — the eigen solve, the density formation,
the convergence error. **Then tiling**, which extends the resident data for grids too large to hold.
**Then the occupied-only solver**, as an option with its small-gap fallback and its extra-eigenpair
check.

### The shape frozen, and the host path

**The stream handle and the workspace management are frozen now**, being the two expensive retrofits,
along with the device pointer layout, the array layout, alignment, the mask, the version and the host
fallback. The occupied-only solver's interface, the specific vendor calls and the tiling metadata can
all wait.

**The host path is kept honest by running the tests without the device on every commit**, and by
shared contract tests that run both paths on the same inputs and compare energies and potentials.
**Drift is stopped by comparing results, not by discipline.**

### The measurements, with stop conditions

After the resident data: the transfer per iteration, which should be near zero. After the
exchange-correlation term: the ratio of device compute to host assembly — **if it is low, the block
stops**. After the matrix operations: the device idle time during the diagonalization — **if it is
high, the block stops**. After the tiling: the memory for the resident values against recomputing
them.

### The risks, and what the consult would attack

**A developer with no device experience will underestimate memory management, synchronisation,
streams, error handling, vendor library linking and debugging.** The largest single piece is moving
the matrix operations and getting the vendor's eigen solve right. **The early signal is a null kernel
taking days.**

**What the consult would attack: the no-overlap decision, on the grounds that it may be wrong on
later hardware.**

**What is missing:** **multi-device handling**, and **a hard rule keeping the host fallback from
drifting** — which the shared contract tests partly answer but not entirely.

---

## Property audit, and one real defect

Measured across every property against all four methods, with the code run rather than read.

**The plumbing is correct for all four methods.** The driver passes the right densities — a
closed-shell run passes half the total density twice, an open-shell run passes the two spin
densities — and on a full-property deck every sum rule holds: the Mulliken total equals the electron
count exactly, the Hirshfeld, Voronoi and ESP sums equal the molecule's charge, and the bond-critical
point counts are sane.

**Two combinations are refused by name, and the refusals are good.** Fukui functions on a
Kohn-Sham run are refused because the three species would be run by the Hartree-Fock runner while the
parent is Kohn-Sham, and the refusal says exactly that: mixing two physics under one label. And the
orbital-interaction analysis is refused on an open-shell run.

### The defect: an orbital-interaction analysis on a restricted Kohn-Sham run

**The refusal tests only for an unrestricted wavefunction, so a restricted Kohn-Sham run falls
through to an analysis that is pure Hartree-Fock.** It takes no functional and no exchange-correlation
term anywhere, and every energy it computes is a Hartree-Fock density energy.

**Measured on water, one word of input apart:** the fragment energies, the electrostatic term and the
Pauli term come out **bit-identical between the Hartree-Fock and Kohn-Sham runs**, while the identity
the method promises is off by **0.9 Hartree**. The run exits successfully and emits a complete block
labelled as a Kohn-Sham run.

So a caller receives a Hartree-Fock decomposition of a Kohn-Sham density, and the only trace of the
difference is where the Kohn-Sham density moved the numbers — with no exchange-correlation anywhere.
**This is the class of defect the project's rule exists to prevent**: the answer should be refused by
name, not silently answered with different physics. The fix is small — the refusal predicate should
test for a Kohn-Sham run as well as an unrestricted one — but it is a correctness change and needs
its test.

### Also found

**No Kohn-Sham run in the repository requests any property at all.** Every property test uses a
Hartree-Fock deck. So the eight properties the documentation treats as available everywhere are
available and untested on two of the four methods — which is exactly the gap the coverage record is
meant to make visible.

**A second silent item, and it is structural.** The Fukui indices' charged species are always built
by the direct runner and never read the parent's chosen builder. On an approximate-exchange parent
the electrophilic and nucleophilic indices differ from those of a direct parent while the **radical
index is bit-identical** — and it must be, because that index is half the difference of the anion and
cation charges, in which the neutral term cancels. **The radical Fukui index therefore cannot carry
any information about the parent run at all**, which is worth knowing before it is used as if it did.

**And one convention stated nowhere.** The promolecular reference atoms inside two of the charge
analyses are always unrestricted Hartree-Fock atoms, on every method, beside a Kohn-Sham parent. That
is the conventional choice, and it is the same "two physics under one label" shape the Fukui refusal
exists to prevent — worth a deliberate ruling rather than an accident of implementation.

---

## What the device should and should not attempt, 2026-09-20

Two consults received and absorbed, on device streams and on splitting work between the processor and
the device. Together they **remove two designs from consideration** and replace them with a much
smaller one.

### The honest count of what streams buy a single molecule

Inside one self-consistent-field iteration the dependency chain is nearly strict. **There is exactly
one genuinely independent branch: the Coulomb and exchange build against the grid
exchange-correlation path**, both of which need only the previous iteration's density. Everything
after them must join before the diagonalisation, and the diagonalisation cannot overlap with the work
that produces its own input. Across iterations there is essentially no overlap either, because
iteration k+1 needs the density iteration k produced.

**So the parallelism worth designing for is not inside one molecule's iteration. It is across
independent molecules, or across independent points on a potential-energy surface.** That is a
different feature from the one the device plan was written around, and it is where the machinery
actually pays.

### Grid chunking across streams is not the optimisation it looks like

It helps only when the kernel **under-occupies** the device. If one launch already fills the
processing units and saturates memory bandwidth, more streams add launch overhead, event waits and
cache thrash and buy nothing. The trap is named in the consult: **multiple streams over grid chunks
work on a small test case precisely because the device is under-filled there, and stop helping on the
real workload.** Where chunking does help, it is two to four streams with large chunks. **The effort
belongs in kernel fusion and occupancy instead.**

### Splitting work between the processor and the device: no, for this workload

The computation is regular, predictable and point-parallel with nearly constant cost per point.
**Dynamic splitting exists to handle unpredictable load imbalance, and there is none here** — a static
ratio measured once is as good and much simpler.

The arithmetic that settles it: the critical path is *the larger of the two sides' times, plus the
synchronisation, plus the transfer*. **If the processor's work time is smaller than the barrier plus
the transfer, the split loses.** And if the device is several times faster, the answer is to **give it
everything** and let the processor do the diagonalisation, the launching, the input and output, and
the convergence checks.

**The numbers that would kill it, to be used rather than argued about:** abandon if the split's
speedup is under **five percent**; or if synchronisation plus transfer exceeds the processor work
saved; or if the processor does under **ten percent** of the work while overhead is over **two
percent** of the total. And if running split is more than **ten percent worse** than the slower side
running alone, contention is the cause.

### Four rules this settles

1. **One processor core is reserved for feeding the device.** The processor is both worker and device
   feeder; if every core is computing, kernel launches are delayed and the device starves.
2. **A tiled quantity gets a prefetch stream, not a compute stream** — double-buffered, and only when
   the data does not fit. **If it fits, it is not streamed at all.**
3. **The convergence check is the place overlap dies.** Compute the metric on the device, reduce it to
   one value, copy it asynchronously into pinned memory behind an event, and do not block on it. And
   the option worth taking seriously: **keep the whole loop on the device with a device-side
   convergence check and synchronise only at the end.**
4. **No atomic accumulator shared between the two sides.** Separate partial accumulators and one
   reduction, at a unit of ten thousand to a hundred thousand points rather than per point or per
   block.

### What stays resident, now stated as a rule rather than an aim

| Allocate once, never touched again | Rebuilt every iteration |
|---|---|
| Grid coordinates and quadrature weights | The density and its gradient invariants |
| Basis values and their first and second derivatives | The exchange-correlation outputs |
| Index maps, the active mask, the version word | The potential-matrix contributions |

### And the measurement discipline, which decides all of the above

Break the iteration down **by stage** — density assembly, exchange-correlation evaluation,
contraction, Coulomb and exchange, diagonalisation, the convergence reduction and its copy, and
synchronisation waits — and compare the total against the sum of the stages. **A total close to the
sum means no overlap; a total larger than the sum means overhead dominates.**

**Three thresholds to test against, not to assume:** stream overlap saving **under five percent** of
the iteration means the machinery is not earning its complexity; **synchronisation over five percent**
is a defect to fix; **chunking under three percent** means abandon it.

**And the standing rule this now sits under: a time measured while anything else heavy runs on the
machine is not a measurement.** These numbers are taken on a quiet machine or recorded as taken under
load — never quietly written down as results.
