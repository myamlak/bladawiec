# The two Hessian routes, and the phase acceptance

Two answers received 2026-09-20: one on a route to the second derivative that no earlier consult had
mentioned, and one on what acceptance for a phase actually is.

---

## The two routes to the analytic Hessian

### The comparison

**The coupled-perturbed route** solves for the orbital response to each nuclear displacement. It
needs first derivatives of the one-electron integrals and the density-functional potential and grid,
first derivatives of the two-electron integrals, the orbital-Hessian action built from those, and the
second derivatives of the integrals for the part that does not involve the response. **It is
matrix-free and iterative**, so it fits the solver already designed — dense for small systems, sparse
for large, one preconditioner, a small-gap fallback, several right-hand sides.

**The sum-over-states route** builds the second derivative from a sum over excited states. It needs
the *same* integrals and the same second-derivative tier, and then **a full diagonalisation of the
orbital Hessian**. Its cost and memory grow as the square of the number of occupied-virtual pairs, and
the diagonalisation as the cube of that — so for small systems it is cheap and gives every state at
once, and for large systems it is impossible.

**Build the coupled-perturbed route.** It reuses the solver, it scales, and it is the standard route.
**The sum-over-states route is a later addition**, for a regime or a capability the first does not
serve.

### Why a mature code carries both, and it is not redundancy

**They fail in different places.** The coupled-perturbed route fails where the occupied-virtual gap is
small — near-degenerate systems, transition metals, biradicals, near conical intersections — because
the orbital Hessian becomes ill-conditioned and the preconditioner stops working. The sum-over-states
route fails for large systems, because the diagonalisation is impossible. **Small-gap systems are
usually small or medium molecules, and large systems are large molecules**, so the two failure sets
barely overlap.

**And one of them gives something the other cannot:** the sum-over-states route produces **excited
states** directly, and the coupled-perturbed route does not. If the code ever wants excited states,
excited-state gradients, or any property built on them, it needs those states — and the Hessian then
comes almost for free as a byproduct.

### What the existing design does and does not provide

**The sum-over-states route needs an eigensolver, and no milestone in this phase contains one.** It
needs nothing else that the plan does not already have: the same first-derivative integrals, the same
kernel, the same second-derivative tier. **So the whole question turns on one thing that has never
been asked: whether excited states are in this phase at all.**

**And the option costs almost nothing to keep open** — the instruction is to keep the orbital-Hessian
action abstract and not hardwire the solver to linear equations only. Implementing the route is then
a separate code path when it is wanted.

### The real bottleneck, which is not the choice

**Both routes need the second-derivative integral tier.** So that tier, not the choice of response
route, is what actually gates the second derivative — and it is already the first item of the
derivative block's sequence.

### The failure to expect

A Hessian route passes every test and is still wrong for the cases that matter. **Agreement with a
reference proves little when the reference shares the functional, the basis and the grid.** Symmetry
is enforced by the algorithm, so it proves nothing. **Real frequencies only mean the curvature is
positive, not that it is accurate.** The tests use well-behaved molecules with large gaps, and the
method then fails quietly for near-degenerate systems, for grid-sensitive quantities, and for
anharmonic frequencies built on a Hessian that looked acceptable. **The defence is to put small-gap
and grid-sensitive cases in the test set, and to compare against a reference that does not share this
code's approximations.**

---

## The phase acceptance

### The shape

**A dated, machine-readable record of one end-to-end run on a small, well-chosen set of molecules.**
Not a bigger test suite — the milestones have their own tests. It exercises the new capabilities in a
realistic workflow, is short enough to be read, attaches numbers rather than volume, is tied to a
specific revision, and **states what it omitted and why.** The previous phase closed on a dated event
over a green revision, and that is the right shape.

### The criterion, in numbers that can fail

Illustrative and adjustable, but the shape is what matters: geometry optimisation on a few small
molecules with the gradient norm below a threshold; harmonic frequencies against reference values
within a stated error; anharmonic fundamentals within a wider one; **a one-rank against two-rank
energy difference below a threshold** for the distributed path; **host against device below the same**
where a device exists; and the planner's own bar — **the executed providers equal the planned ones**
in the run record. Where a tolerance cannot be derived, record the reference value and the difference
rather than choosing a round number for comfort.

### What it covers, and what it refuses to

**Three things carry the evidential weight**: the derivative chain end to end, which is geometry
optimisation through harmonic frequencies to anharmonic ones and exercises the integrals, the
response solver, the grid derivatives and the force field; the planner's run-record criterion, which
is the owner's own bar; and at least one multi-rank run. A meta-GGA and a dispersion correction
appear in the frequency calculation.

**Everything else is adequately evidenced by its own tests**, and trying to demonstrate fifteen
milestones in one run produces something nobody reads. The double-hybrid seam, the wavefunction view
and the grid pruning are in that category.

**And the device and multi-rank coverage depend on the acceptance machine.** If it has no device or
cannot run more than one rank, **that omission is recorded explicitly rather than pretended away.**

### How it is recorded, and how it avoids becoming a checked box

A machine-readable record per run: the date, the revision, the machine, the compiler and libraries,
the configuration, the molecule, the method, the basis, the grid, the planned and executed
algorithms, the results, the references, the differences, the tolerances, the pass or fail, **and the
omissions.**

**Four rules stop it degrading:** the record is immutable and dated; continuous integration fails if
it is missing or if the revision has moved without a new one; **a tolerance change requires a new
dated record with a written justification**; and **a person cannot flip a pass field without a new
run.** Those four are what distinguish an acceptance from a checkbox.

### What it cannot cover, stated rather than hidden

Long-term numerical stability, which is evidenced only by use over time. Performance on hardware the
acceptance machine does not have. **The absence of silent wrongness in rare cases** — near-degenerate
states, grid-sensitive quantities. And anharmonic frequencies for floppy modes, where the method
itself breaks down. **All of those go in the record as explicit omissions**, with a note saying they
are covered by continuing use and by separate tests rather than by this acceptance.

### The failure to expect, and the one thing missing

It passes while the phase is not done: a checklist that grew until nobody reads it; a test set that
only exercises easy paths — one molecule, one method, one rank, no device, no small-gap case; a
tolerance loosened once and never revisited; **a record not tied to a revision, so later changes
invalidate it while it still says pass**; and a person editing the pass field without rerunning.

**And the thing the consult named as missing: a plan for what happens when the acceptance fails, and
a schedule for re-running it after any change to the derivative chain.** Without those, the
acceptance becomes a dated artifact that no longer describes the code.

---

## Owner rulings (2026-09-20)

**Excited states are not in this phase.** The phase keeps the coupled-perturbed route to the second
derivative and does not build the sum-over-states one. The choice is recorded rather than left
implicit, and **the option is kept open at almost no cost**: the orbital-Hessian action stays abstract
and the solver is not hardwired to linear equations, so the second route is a separate code path to
add when excited states arrive rather than a design to reopen.

The consequence to state plainly: **the phase serves near-degenerate systems through the
coupled-perturbed solver's small-gap fallback and nothing else.** That is the case the second route
would have covered better, and its absence is a deliberate boundary rather than an oversight.

**And the thing the acceptance consult named as missing, decided here:** the acceptance record is
re-run after any change to the derivative chain, and **a failed acceptance re-opens the phase rather
than being noted and left.** Without that rule the record becomes a dated artifact that no longer
describes the code — which is the failure the consult described, and the reason it is worth writing
down before the thing exists.
