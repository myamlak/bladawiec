# Phase 2 — anharmonic frequencies, functional coverage, and streams

Three consult answers from 2026-09-20, recorded in plain language. Each one names what it changes.

---

## Anharmonic frequencies: the route

**Build perturbation theory first; the variational route is not the starting point.** A full
variational treatment is a research project. It needs a fitted surface, a contracted basis,
resonance handling and large-amplitude motion. Perturbation theory (VPT2) on a quartic force field —
the potential expanded in the vibrational coordinates up to fourth order — is an engineering task by
comparison. It gives anharmonic corrections to fundamentals, overtones and combinations, which are
the one-quantum bands, the two-quanta bands of a single mode, and the bands excited in two modes at
once. It is the maintainable choice for one person. The variational route becomes necessary for
floppy molecules, for nearly degenerate modes and for strong resonances. It should arrive later, as a
validation and fallback tool.

**What it needs is the cubic *and* quartic force field.** Quantitative fundamentals cannot be had
from cubic terms alone. The quartic terms carry the diagonal anharmonicity.

**Numerical higher derivatives are viable only for small molecules, and the arithmetic matters.**
Ten atoms means twenty-four vibrational modes. Numerical quartic constants from finite differences
of the Hessian — the matrix of second derivatives of the energy with respect to the nuclear
positions — need of the order of two thousand Hessian evaluations. Numerical cubic needs of the
order of fifty. That is heavy, but possible. **The practical limit for numerical quartic is around
five atoms.** Beyond that, either analytic third and fourth derivatives, or the variational route
with a fitted potential.

**Accuracy, so the trade is visible.** With a good analytic Hessian and finite-difference steps of a
few thousandths of a bohr, numerical cubic and quartic constants give frequency errors under about
one wavenumber for stiff modes. **Floppy modes are tens of wavenumbers out**, because the expansion
converges slowly. The falsification test offered: halve the step and see whether the frequencies
move by more than a wavenumber.

**What the harmonic layer must retain — the actionable part.** Not just frequencies and modes. It
must retain the Hessian in Cartesian coordinates, the mass-weighted eigenvectors, the frequencies,
the transformation between Cartesian displacements and normal coordinates, the equilibrium geometry,
the nuclear masses, and the rotational and Coriolis constants. **And the interfaces must allow
energy, gradient and Hessian evaluation at geometries other than the equilibrium one.** That last
item is the expensive one to retrofit, and it is the main thing to design for now. A harmonic layer
storing only frequencies and modes forces the anharmonic layer to recompute the Hessian and the
transformation. That is both wasteful and a source of inconsistency.

**Build order.** The harmonic layer first. Then numerical cubic and quartic constants. Then
perturbation theory for fundamentals, overtones and combinations. Then the variational route for
small molecules. Then larger systems with a fitted potential and selected configurations. **And
analytic third and fourth derivatives only if a measurement shows the numerical ones are the
bottleneck.**

**The failure to expect.** Perturbation theory passes every test on small stiff molecules — water,
methane — and breaks on floppy or nearly degenerate ones. The perturbative denominators become small
exactly at a resonance, a near-degeneracy between two vibrational states. It is possible to get the
fundamentals right and the overtones, combination bands and temperature dependence wrong.

**Attacked, and missing.** The attack is on the assumption that numerical quartic derivatives suffice
for ten atoms. They do not. The floppy-mode failures are exactly where anharmonicity matters most.
Missing from the plan: **automatic resonance detection and treatment**, a plan for
large-amplitude motion, and a decision on whether the variational route is a validation tool or a
production method.

---

## Functional coverage, and an attack on the maximal policy

**The next missing family is range-separated hybrids** — functionals that treat the Coulomb
interaction differently at short and long range. They buy correct long-range exchange, which is
needed for charge transfer, Rydberg states and many response properties. **They are not a
functional-library change alone.** They need exchange evaluated with a range-separation kernel, so
the integral machinery must supply attenuated Coulomb operators and their derivatives. **The
integral side has to be built before the functionals can be.**

After those, functionals with dispersion built in. Dispersion is the weak long-range attraction
between closed-shell fragments. Here the correction is part of the functional rather than an add-on,
at the cost of a double integral over the density and careful long-range verification. Local hybrids
and RPA-like methods are less urgent. Adding a Hubbard correction is not a quantum-chemistry
priority.

**And then the attack.** Asked which functionals are actually used, the reviewer named a small set:
the standard hybrid, the two common gradient-corrected functionals and their hybrid, the common
meta-hybrid, a modern range-separated hybrid with dispersion, one double hybrid, two meta-GGAs, and
the dispersion correction. A meta-GGA is a functional that reads the kinetic-energy density as well
as the density and its gradient; a double hybrid adds a correlation term computed from the virtual
orbitals to a hybrid. **The reviewer said those cover more than ninety percent of real
calculations, with the remaining forty functionals being ornament. Its words: maximal coverage is
defensible only if the verification burden is small, and it is not.**

**The verification burden is the real constraint.** Point-value comparison is weak because the
reference may share the same bug or the same missing term. Finite differences check derivatives, not
the functional. **Exact conditions are the cheapest way to catch a wrong coefficient or a missing
term**, and per-family examples were given. For meta-GGA, the uniform-gas limit, scaling relations
and the consistency of the kinetic-energy derivative. For range-separated hybrids, that the range
parameter going to zero recovers the global hybrid and going to infinity recovers the pure
functional. For dispersion, the asymptotic behaviour and the gradients. For double hybrids, that the
correlation part is right and the scaling factors are applied to the right pieces. **A functional
that cannot be checked by at least one exact condition should not be landed.**

**Order of addition:** meta-GGA first, dispersion second, then range-separated hybrids, because they
need the integral side. Then the double-hybrid skeleton, then dispersion-in-built functionals, then
local hybrids. Each step reuses the infrastructure of the last.

**The failure to expect.** A functional can pass the point-value check, the finite-difference check
and the exact-condition check and still be wrong in a way that matters. It can have wrong
asymptotics, wrong self-interaction, wrong spin dependence, or be wrong in the core region. Or it
can be right for energies and wrong for a property computed months later. The only defence is
testing a wide range of properties, not just energies.

---

## Streams, and the overlap is not worth owning

**The simple version is one device stream, one synchronisation, and a preallocated buffer.** No
events, no unified memory, no multiple streams, no stream priorities, no callbacks, no graph capture.
Everything goes on the one stream, so the order is guaranteed and there is no race. The sequence is:
the integral kernels are launched, the host diagonalises, the density is copied down asynchronously,
the contraction is launched, the result is copied back, and one synchronisation joins it. **That is
readable after six months**, which is the test.

**The line past which it rots** is manual event management, multiple streams, priorities, unified
memory, and any attempt to overlap transfers with computation across streams. Those are where the
failures live that appear months later. A driver or compiler change can alter stream semantics. A
library can use its own internal stream and silently serialise the work. A race can appear only
under load. And performance can degrade silently when the buffer stops matching the molecule. The
one called out as invisible until it has already cost something is the library's own stream.

**The buffer decides whether to build the overlap at all.** It must hold *all* the integrals for the
molecule, or the overlap should not be built. A smaller buffer is a producer-consumer handshake, and
the handshake costs more than the overlap saves. The host stops production simply by not launching
more batches. That is not a handshake, it is a fixed launch.

**There is no alternative to streams that gives the overlap.** The only alternative is no overlap,
which is correct and simple.

**And the recommendation is no overlap.** Measure the diagonalization and the integral evaluation;
the ceiling on the gain is the two times summed over the larger of the two. On the planned hardware
the device is weak at double precision. The integral time is therefore large and the diagonalization
small, and hiding a large cost behind a small one buys almost nothing. The instruction: if it is
built and the saving is under ten percent, abandon it. In the reviewer's own words, **the overlap
is real but the concurrency is not worth owning on this hardware, and the device should do nothing
during the host diagonalization.**

**Attacked, and missing.** The attack is on the assumption that the overlap is worth building at
all. What is missing is a measurement plan, and a willingness to abandon it when the measurement
says no.

---

## What these three change

- **The functional side gains a prerequisite**: range-separated hybrids need attenuated Coulomb
  integrals, so the integral work sequences before them rather than after.
- **The maximal-coverage ruling is contradicted** and needs the owner's decision: the reviewer
  says a small set covers more than ninety percent and that the real constraint is verification, not
  coverage.
- **The optional overlap is now recommended against** for this hardware, which amends the earlier
  ruling that kept it as an option.
- **The harmonic layer's interfaces grow**: energy, gradient and Hessian at arbitrary geometries, not
  just at the equilibrium one, and a complete quadratic force field handed over rather than
  frequencies and modes alone.

**Owner ruling (2026-09-20): coverage stays maximal, and the gate is added.** A functional lands only
if at least one exact condition checks it. A point-value comparison against a reference is not
enough, because that reference may share the same error. The maximal set is therefore kept. What is
added is a per-family verification protocol that decides what may land. The reviewer is right that
the constraint is verification rather than coverage. The answer is to meet that constraint rather
than to shrink the set.


---

## The occupied-only eigensolver: an option, not a replacement

**Keep the dense solve as the default and the fallback.** The occupied-only route — solving for the
occupied eigenvectors alone rather than the whole set — is worth having only as an optional path,
and only for large, closed-shell, well-separated cases. On a modern device the dense solve stays
competitive to somewhere around one to two thousand basis functions. Above that, and especially where
the occupied fraction is small, the iterative route starts to pay. **But the win is only real when
the gap is healthy enough that it converges quickly, and in the hard chemistry it does not.** The
fallback to dense then erases the benefit exactly where the chemistry is difficult.

**The method is block Davidson with locking and subspace recycling** — an iterative eigensolver that
works on a block of vectors at once, freezes the converged pairs, and reuses its search subspace. It
suits matrices that change slowly, a good starting subspace from the previous iteration, a modest
number of wanted eigenpairs, and cheap preconditioning, meaning a cheap approximate solve that
speeds convergence. The alternatives were considered and set aside. The simpler one is slower
without a strong preconditioner and gives less control. The one popular in SCF is harder to make
robust for near-degenerate cases. And the filter-based ones need eigenvalue bounds and a gap
estimate that are not reliably available.

**Robustness is the body of the work, and the failure must be detectable rather than silent.**
Monitor three things: the residual per eigenpair, the estimated gap from the Rayleigh quotients —
the energy separation between the highest occupied and the lowest virtual orbital — and the angle
between the new occupied subspace and the previous one. The decisive check is to compute **one more
eigenpair than there are occupied orbitals** and confirm that its Rayleigh quotient sits above the
last occupied one. If it does not, an occupied state may have been missed or a level crossed. The
answer, on any ambiguity, is an automatic fallback to the dense solve. For open-shell systems the
check is done separately for each spin.

**The tolerance policy is adaptive, and no cheap policy avoids changing the trajectory.** A workable
one: scale the eigensolver tolerance to the convergence measure early on, tighten it as the run
converges, and require the residual to stay well below the gap. The reason is that the eigenvector
error scales as residual over gap, and the density inherits it. A policy that provably cannot change
the SCF trajectory is solving to machine precision every iteration. That costs exactly what the
exercise was meant to save.

**Warm-starting, concretely.** Use the previous eigenvectors directly — the basis does not change
during the run — and carry a handful of extra vectors beyond the occupied count to catch crossings.
Lock converged pairs only after the occupation pattern has settled. **When the occupations change —
open-shell, or near-degeneracy — warm-starting from the previous occupied set can be actively
wrong**, because an orbital that was occupied may no longer be. In that case do not lock, widen the
block, and fall back if necessary.

**And the answer on the vendored multigrid library: do not use it here.** The matrix is not an
elliptic operator. It is dense at small sizes and sparse at large ones, but it carries nonlocal
Coulomb and exchange terms and is generally indefinite. Multigrid relies on smooth error and local
connections. Worse, the shifted operator solved against becomes nearly singular near convergence,
which is multigrid's worst case. **The diagonal preconditioner is the right choice.** The rule is
that a preconditioner is worth having only if applying it costs little compared with the iterations
it saves.

**What to design now, even if it is never built.** The eigensolver should be a separate component
taking a matrix-vector operator rather than a formed dense matrix, an initial subspace, the number
of occupied orbitals, a tolerance, an iteration cap, and a fallback flag. Eigenvectors stay on the
device between iterations. **What would be expensive to retrofit is a density formation that assumes
every eigenvector is available, or a run loop with the dense solve hardcoded into it.** Multiple spin
channels should be designed for now, because open-shell handling is where warm-starting breaks.

**The failure to expect is a level crossing.** The solver warm-starts from the previous occupied
subspace. One orbital becomes virtual and another becomes occupied. The solver still converges, the
residual is small, and it reports success — on the wrong orbital for the density. **It looks like
slow convergence rather than a wrong answer**, which is why it needs the extra-eigenpair check rather
than a residual test.
