# Vibrational configuration interaction

---

## Vibrational configuration interaction

The answer from the external consult, in this note, on what it takes, given the owner wants it rather
than merely tolerating it.

### The gap that was left is the right shape

**Nothing VCI-specific should be added now.** VCI is vibrational configuration interaction: a
variational treatment that builds the vibrational states from a basis of configurations. It needs no
quantity from the harmonic layer that perturbation theory does not already need — the mass-weighted
Hessian, the normal modes, the transformations, the reduced masses. What it needs that is genuinely
expensive is the ability to evaluate the potential at arbitrary geometries **without recomputing the
reference electronic state**. The geometry interface already owns that state and warm-starts displaced
calculations.

**The one thing to check today**: that a Hessian returned at a displaced geometry is the full
Cartesian matrix, not a compressed or symmetry-adapted form that would make the projection onto
normal coordinates ambiguous later.

### The fork, and it is the whole question

**A variational treatment on the quartic force field already produced by the perturbation route
costs almost nothing extra — a few hundred lines above the existing layers.** The quartic force field
is the potential expanded in the vibrational coordinates up to fourth order, and the perturbation
route is VPT2, which computes the anharmonic corrections from those force constants. The force
constants are the same ones. The solver adds a basis, the matrix elements in that basis, and an
iterative diagonalisation.

**A fitted surface is a different proposition entirely.** It needs one to two orders of magnitude
more electronic-structure calls, plus fitting and validating the surface, and it is a separate
project. It is the only one of the two that describes large-amplitude motion.

**So the external reviewer's honest reading, in this note**: a quartic-force-field VCI buys almost
nothing over perturbation theory for fundamentals and low overtones **except where resonances are
strong**. If the motivation is resonance handling, the force field is sufficient. If the motivation
is large-amplitude motion — torsions, inversions, hydrogen bonds — then the force field is the wrong
potential, and the solver would be built on something that cannot describe the physics in question.

### Size, in the units that matter

For ten atoms and twenty-four modes, a basis truncated at six total quanta holds of the order of
six hundred thousand configurations, and at eight quanta some seven and a half million. With up to
four-mode coupling there are of the order of three hundred thousand potential terms. One
matrix-vector product is therefore roughly a hundred billion operations, and the solve needs tens of
them.

**In practice: hours for the smaller truncation, hours to days for the larger, on one node.** The
literature limit of "under ten atoms" is a resource wall, not a hard one. The owner should hear this
in hours, not in principle.

### The ordering does not change, and the reason is better than expected

Build perturbation theory first — **not because it is a stepping stone, but because it produces the
force constants the variational solver consumes.** It also teaches the numerical behaviour of those
constants and the size of the resonance denominators. Building the variational route first would mean
building the force-constant machinery anyway. The change is only in expectation: perturbation theory
becomes a force-constant generator and a benchmark rather than a final answer. Once the variational
solver exists the two are compared on the same force field, which shows exactly where perturbation
theory breaks.

### Resonances: yes, and it is testable

The variational route does not divide by near-zero denominators, so the mixings that break
perturbation theory are described rather than mishandled. For the common resonance types —
near-degeneracies between vibrational states — the potential already contains what is needed, and a
modest basis captures the strong mixing. **The falsifiable claim offered**: take a molecule with a
known resonance, and the variational treatment on the same force field should reduce the error in the
affected frequency by an order of magnitude against the perturbative one.

### The order to build, and the seam that matters

The harmonic layer first. Then the geometry interface and the numerical force constants. Then
perturbation theory on those constants, validated against experiment or high-level theory for a small
molecule. Then the variational solver reading the same constants. And only then, if large-amplitude
motion is required, a fitted surface **with the solver unchanged**.

**The seam that makes that possible**: the solver should take *a function returning the potential
energy for a set of normal coordinates*. The quartic force field is one such function. A fitted
surface is another. Designing the solver against that function is what keeps the later swap cheap.

### What the reviewer would attack

**The assumption that a force-field variational solver is worth building for its own sake.** If the
motivation is resonance handling alone, perturbative theory with polyad truncation — a polyad being a
group of nearly degenerate states treated together — may already be sufficient. That should be
measured before a solver is written. If the motivation is large-amplitude motion, the force field is
the wrong potential and the solver would be built for physics it cannot describe.

**And the concrete thing missing: a target molecule and a target observable.** Without them nobody
can say whether this is a small addition or a large detour. The measurement proposed: name one
molecule and one frequency that perturbation theory is believed to get wrong. Compute that frequency
on the force field. Then, only if the error is large, build the variational solver and see
whether it fixes it. If it does not, the problem is the potential and not the solver.
