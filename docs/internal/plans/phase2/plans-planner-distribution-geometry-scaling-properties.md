# Implementation plans: the planner, distribution, geometries, scaling, properties

The five remaining high-level implementation plans, received 2026-09-20.

---

## The Fock-build planner

**Five commits.** The provider interface with a dummy provider; the planner core with the constraint
vocabulary; the two-builder planner; the existing selector absorbed; then the remaining four providers
registered.

**The trap named: the third commit is the real planner and the fifth is mostly registration.** A
provider's own logic must not leak into the planner. **Two builders is about a week; six is a season**,
because each added provider needs its own cost model, equivalence class, resource constraints and
tests.

### The honesty mechanism, which is the whole design

The provider interface declares its identity, which half it builds, its equivalence class, its
capabilities, the resources it needs, a cost estimate, a refusal check and an execute call. The
capabilities cover supported accuracy, spin, basis restrictions, whether a device is required, and
whether it can share a shell-quartet pass, a thread team or device bandwidth.

**And the build result must carry what *actually* executed** — the provider that ran and the resources
it actually used.

**That is what makes the acceptance test unfakeable.** Without it, the planner can write the record
from the *plan* rather than from the execution, and the test passes while the run used different
threads, different memory or a different provider. **So the test compares the plan against the result
the provider returned, and compares resource fields and not just names** — a provider planned with
eight threads and executed with four is a failure the name check would miss.

**Reporting.** A refusal names the unsatisfied constraint, the half, and why no provider satisfies
both. A success names the provider per half, whether an intermediate was shared, the symmetry
decision, the batching, the thread count, the memory estimate and the device. **A substitution names
what was substituted, within which class, and why — never silently.**

### Interaction, and the risk

**The device boundary must land first**, because it is a hard constraint the planner enforces. The
distributed build does not block it — the planner can be written against a single-rank interface and
extended later. The cost table can be stubbed with rough constants and refined in parallel.

**The risk is over-abstracting the provider interface** — it may not express the device boundary, the
shared bandwidth or the equivalence class tightly enough. **And the residual question the consult left
open: how to verify a provider did not lie about its resources without running it.** The answer it
gave is the one above — execution must report actual resources and the test must compare them.

---

## Distributed execution

**Five commits.** The communication wrapper with a single-process stub; **the measurement**; the
device kernel dispatch distributed; the host loop distributed *only if the measurement says it
matters*; the agreement test.

**The wrapper holds** initialisation, the rank and size, send, receive, reduce, broadcast, barrier,
error checking and simple type helpers. **It deliberately does not hold** non-blocking collectives,
one-sided communication, topology, dynamic load balancing, work stealing or fault tolerance. **The
instruction is explicit: do not let the wrapper grow into a mini-MPI, and a static dispatcher over
batches is the whole of what should be built.**

### The measurement, which comes before anything is built

Time the host shell-quartet loop, the device kernel dispatch, the device compute and the reductions,
on small, medium and large molecules with the device path enabled. **If the host loop is under five
percent and the dispatch under ten, the block is not worth building at all.** Breaking the time down
by phase is the point — measuring only the total hides the case where the host work is negligible but
the dispatch overhead is large.

### The agreement test, and the failure it guards

**Floating-point reduction is not associative**, so the energy can differ between four ranks and
thirty-two by more than the convergence threshold. **The remedy is a deterministic reduction tree or
compensated summation**, and the test compares the energy at one, two and four ranks against the
single-process result at a tolerance tighter than the convergence threshold. In continuous
integration, which has few cores, two ranks oversubscribed and nightly.

**Windows surfaces** at the launcher, the build integration and the threading level. The threading
level can be avoided by declaring the funneled level; the build integration can be optional; the
launcher is the genuinely awkward part.

---

## Geometry optimisation

**Six commits.** A Python driver against a C++ stub that returns zeros; the real energy and gradient
call; the Hessian call; the connectivity and frequency checks; the run record and refusals; the
verification tests.

**The interface the optimiser needs is small**: a call returning the energy **and the Cartesian
gradient together**, so neither is computed twice; a Hessian call used at the start and the end but
not at every step; and a connectivity query.

**~~And the boundary stays Cartesian.~~ Withdrawn by the owner's ruling of 2026-09-20.** This
paragraph said that if the external optimiser works internally in its own coordinates, it does the
conversion, and that exposing internal coordinates is not needed and would couple this code to that
choice. **That is the opposite of the ruling**: the coordinate system is a **research object** for
this project, so the machinery is built here and exposed, and the optimiser drives in this project's
coordinates. The coupling and the maintenance burden the paragraph was avoiding are accepted
deliberately, as the price of being able to make a claim about the coordinate set at all. See
`designs-internal-coordinate-research.md` for what that puts on the table.

### What the external library does not give, and what has to be written around it

Not this project's record format, not its refusal vocabulary, not its convergence criteria, not the
connectivity check and not the frequency check. **So the wrapper is the deliverable**: it drives the
optimiser, intercepts convergence, checks the connectivity, runs the frequency calculation and writes
the record — which is what makes a geometry optimisation still a run of this code.

**The verification is built on the two failures that matter.** An optimisation that converges and is
wrong — to a saddle, or to a geometry whose connectivity quietly changed. **Both are checked by
running the frequency calculation at the end and comparing the connectivity before and after**, and
the consult's warning is that checking energy alone hides both.

**Handover:** the Python driver, the record and the connectivity check can all be built against a
stub. **Nothing can be verified until the gradient lands.**

---

## Scaling and grid pruning

**The first commit is a measurement, not code** — and the consult was explicit that this is the
honest answer. The measurement reports the grid point count broken down by radial shell, angular
points per shell, and the partition, against a reference at the same nominal label.

**Which branch the plan takes depends on what it finds**: excess in the radial grid, in the angular
grid, or in the partition. Each branch is different, and the shared machinery — the batching and the
density screening — is common to all of them.

**The acceptance bar, and the trap in it.** The test set must include **anions and diffuse basis
sets**, because pruning is safe on neutral molecules with compact bases and wrong on anions — the
diffuse functions extend into the region the pruning removes, and the error shows in the energy where
a casual user would not look. The tolerance is derived from the convergence threshold and the target
accuracy, and anions may need tighter settings or no pruning in the diffuse regions.

**Where it lands:** the grid lives in the functional library, so pruning belongs there. If that
library's release cycle blocks it, a pruning layer can be built on this side that adjusts the grid
before evaluation — **but the long-term home is the library.**

**And the collision with the derivative work, which the consult recommends resolving jointly.**
Pruning a grid introduces a discontinuity in the derivative. Since analytic gradients and Hessians are
coming in the same phase, **pruning should be designed with the smoothing and with derivative-aware
weights, not landed separately** — landing it first risks wrong gradients, and waiting costs the
scaling win.

---

## Property coverage

**Nine commits.** The view and its adapters, which make the current mixture visible; the capability
declarations and the dispatcher; the view's own closed-shell tests; the total-density properties
migrated; **the restricted open-shell kind**; the view's tests for the unrestricted and
restricted-open-shell spin densities; the spin-dependent properties migrated; the multi-wavefunction
properties migrated; the coverage manifest in continuous integration.

**Restricted open-shell lands fifth, before the spin-dependent migration**, because the properties
that need testing cannot be tested against a kind that does not exist.

**The view's own tests are scheduled in two waves**, and the second is the one the consult insisted
on: the electron count, the spin sum rule and zero spin for a closed shell early; then the
unrestricted spin density against known open-shell systems **before** any spin property is migrated;
then the restricted open-shell spin density against a high-spin reference **before** it is used.

**The migration order** runs from the total-density properties through the spin-dependent ones to the
multi-wavefunction ones, each following the same pattern: declare the capabilities, implement against
the view, test for every kind.

**The manifest's rule:** an entry per property with its required capabilities, its supported kinds,
its test cases and its tolerance; and a continuous-integration check that **fails a cell which is
neither a satisfied requirement nor a declared refusal** — with every declared refusal needing a test
that triggers it by name.

**The smallest test set that would have failed today**: one closed-shell molecule and one restricted
open-shell molecule with a spin-density check. **The gap the current suite hides is exactly that
second case.**

**What the consult would attack:** whether the view is sufficient for properties that need integrals
or a grid. **And what is missing: the multi-wavefunction interface.** The answer is to add it as its
own thing later rather than forcing the Fukui functions through a single-wavefunction view.
