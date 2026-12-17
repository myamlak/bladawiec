# The harmonic layer's interfaces, designed for what comes after it

The answer from the external consult, in this note, on how the harmonic layer must be shaped so that
anharmonic work can sit on it. Recorded because the interface, not the implementation, is the part
that cannot be changed cheaply.

---

## The handover: one plain structure

The harmonic layer hands over **one plain structure with no virtual functions and no handles to the
electronic-structure machinery**. It is the whole contract between the harmonic work and everything
above it. Its fields fall into five groups:

- **Geometry** — the equilibrium coordinates, the atomic numbers, the atomic masses, the same masses
  expanded to one per Cartesian direction, and whether the molecule is linear.
- **Energy and gradient at that geometry** — the energy, and the gradient, which **should be close
  to zero**. Storing it anyway is the point. It is the check that the geometry really is a minimum.
  A gradient that is not near zero means every force constant above is built on a shifted minimum.
- **The Hessian in two forms** — in Cartesian coordinates, and mass-weighted (each second derivative
  divided by the square roots of the masses of the two atoms involved). Plus its eigenvalues, of
  which the vibrational ones come first and the rest should be near zero translations
  and rotations; and the frequencies themselves, **stored as signed values so an imaginary mode stays
  visibly imaginary** rather than becoming a magnitude plus a flag somebody forgets.
- **The normal modes and the two transformations** — the eigenvectors (the independent vibrational
  motions the mass-weighted Hessian defines), the matrix converting a normal-coordinate displacement
  into a Cartesian one, and its inverse converting back.
- **Reduced masses** — the effective mass of each normal mode — **and rotational data**, the latter
  only if it is cheap, since the anharmonic frequencies do not need it.

## The interface above it

**The anharmonic layer must not know about SCF, density functional theory, the response solver or
integrals.** It should know exactly one thing: it can ask for an energy, a gradient, and a Hessian
at a Cartesian geometry.

That is a small interface taking a geometry and a request — energy, gradient, Hessian, or any
combination — and returning whichever were asked for plus whether the run converged. The anharmonic
layer builds its own displaced geometries from the structure above and calls it. It never learns how
a geometry was built.

## The part that decides whether this is usable at all

**A Hessian at a displaced geometry needs its own self-consistent wavefunction.** There is no way
around that. The question is only whether each displacement pays for a fresh start.

**So the object implementing that interface must own the equilibrium state**: the orbitals and
density, the Fock matrix and convergence history, the response solver's previous solution vectors,
and the integral screening structure. Each displaced geometry then warm-starts from all of it.

**And the test must prove the reuse actually happens.** An interface that is stateless in practice
will trigger a fresh self-consistent run per displacement, and the sweep becomes unusable. The
reviewer named this as the single thing it would attack first. The remedy is to test that a
displaced Hessian reuses the orbitals, the density, the convergence history and the response vectors
rather than merely that it returns a number.

**The real cost is there, not in the normal-mode analysis**: second-derivative integrals and the
response solve at displaced geometries.

## Where each piece lives

| Piece | Sits |
| --- | --- |
| Derivative integrals | Lowest. Beside the integral engine, knowing nothing of SCF. |
| The response solver and Hessian assembly | Above it and above SCF. Owns the equilibrium state and the warm-starting. Knows nothing of vibrational coordinates. |
| The harmonic layer | Above that. Builds the structure, does the mass-weighting and the normal-mode analysis. Knows nothing of SCF. |
| The anharmonic layer | Above that. Force constants and perturbation theory. Knows neither SCF nor the response solver. |
| The interface itself | In a low-level module, so the response layer can implement it and the anharmonic layer can use it without breaking the dependency order. |

**The two expensive boundaries are the interface and the structure.** The interface dictates how SCF,
DFT and response are arranged. Discovering later that it needs to expose state means touching every
layer. The structure's every convention is silently wrong if changed, so its shapes, units and sign
conventions must be fixed before any anharmonic code exists.

## The first commit

**Prove the shape, not the power.** A header-only commit defining the geometry type, the structure,
the request flags and the interface — plus a stub implementation over a simple analytic potential
with known quadratic, cubic and quartic terms, and one test that:

- builds a known Hessian, mass-weights it, diagonalises it, and builds both transformations;
- checks the two transformations are inverses on the vibrational subspace;
- checks that at zero displacement the stub returns the equilibrium energy, a zero gradient and the
  same Hessian;
- displaces along one normal coordinate, converts to Cartesian, asks the stub for energy and
  Hessian, converts back, and verifies the finite-difference cubic and quartic constants match the
  analytic potential.

That proves the structure is sufficient, that the coordinate round trip is correct, and that the
request flags work — before anything expensive exists.

## The conventions that go wrong silently

These produce plausible numbers rather than errors, which is why they are the expensive ones:

- **Masses** — atomic units against electron masses or unified atomic mass units. A frequency off by
  the square root of two thousand is still a frequency.
- **The sign of the displacement** — one side adding, the other subtracting. Cubic constants flip
  sign.
- **Coordinate ordering** — grouped by atom against grouped by direction. The Hessian is a
  permutation away from correct. The frequencies can still look reasonable.
- **Mode normalisation** — columns normalised in the mass-weighted space against the Cartesian one.
  Force constants come out wrong by a factor that varies by mode.
- **The phase of each mode** — every column may be multiplied by minus one at will. The cubic,
  quartic and Coriolis constants depend on that sign.
- **Degenerate modes** — within a degenerate set the eigenvectors may be rotated arbitrarily. The
  anharmonic constants are therefore not unique until a convention is fixed.
- **Units throughout** — force constants, frequencies, rotational constants, geometries, and
  gradients each have two plausible units and a silent conversion between them.
- **Imaginary frequencies** — a signed value against a magnitude plus a flag that gets lost.
- **Linear molecules** — the wrong count of vibrational modes leaves an extra zero frequency.
- **Translations and rotations** — projecting them out or failing to, which mixes them into the
  modes.
- **The reduced mass** — implicit as one in the mass-weighted convention, and mode-dependent the
  moment dimensionless coordinates arrive.

## What was deliberately left undesigned

The reviewer listed what **not** to build now, and the list is as useful as the design. No
interface for the variational treatment (that becomes a separate module above, if it is ever built).
No curvilinear or internal coordinates. No symmetry adaptation. No analytic third and fourth
derivatives. No general tensor library. No plugin arrangement for multiple methods. No caching with
eviction. No restart or checkpointing. No parallel or distributed evaluation. No isotope interface
beyond re-diagonalising with different masses. And no coupling framework around the Coriolis terms.

**The gap to leave deliberately is the variational treatment.**

## What the consult would attack, beyond the interface

- **The step size and convergence noise.** Anharmonic force constants are sensitive to how tightly
  the electronic structure was converged and to integral accuracy. There must be a way to request
  tight thresholds. The constants must be shown stable as the step size changes.
- **The equilibrium geometry check** — the gradient at the equilibrium geometry must be near zero,
  or there is a linear term nobody accounted for.
- **Linear molecules and degenerate modes** — how the mode count and the mode phase are fixed has to
  be decided before the code exists, not discovered.
- **The grid's own derivative terms** in the Hessian for density-functional runs. The grid moves with
  the atoms, and without those terms the Hessian is wrong in a way that looks plausible.

---

## The diagonalisation consult, 2026-09-20

Received and absorbed. It answers the questions this document left open and overrules two choices
already implemented, so the interface is being reworked against it.

### The harmonic step wants a dense solver, and the vendored sparse library is the wrong tool

Three reasons, and the third is the one that decides it. **The harmonic layer needs the whole
spectrum**, not a few extreme eigenpairs — every non-zero mode is needed to build the complete
quadratic force field and the full coordinate transformation. **The Hessian is dense or nearly
dense** in Cartesian form, however matrix-free its construction. And **degeneracies and zero modes
are handled deterministically by a dense solver**: a Lanczos-type method may converge to arbitrary
mixtures inside a degenerate subspace, which is exactly what the convention below forbids.

The crossover it gives: dense is the right default up to a dimension of a few thousand, and the
sparse route only wins somewhere around **five to ten thousand** — and even then only when a small
subset of eigenpairs is wanted, which for a harmonic analysis usually means something unusual is
being done.

**On the engine — and this is a correction to the first reading of the consult, with measurements
behind it.** The reading was: a degenerate pair's eigenvectors are arbitrary, LAPACK's
divide-and-conquer driver is deterministic where the other is not, so the divide-and-conquer driver
should be used. **The first half of that is measured and true** — a degenerate pair's basis from the
solver is arbitrary, with a measured overlap of 1.13e-16 across a perturbation of 1e-10. **The
conclusion does not follow, because the canonical block rotation removes the arbitrariness from
everything this layer hands over** — measured at 1.0000000000000002 agreement after the rotation.
So the driver choice buys nothing here, and it is not free:

- reaching the vendor's LAPACK from the module that owns this interface costs a 64-bit interface
  header — the configured vendor library here is ILP64 — plus its runtime deployment and threading
  wiring that this module has never carried;
- and it would need a second path for the builds without a vendor BLAS.

**The right shape is a seam in the linear-algebra module, not a vendor call from the vibrational
module.** That also keeps the eigensolver choice in one place when the vibrational-CI layer needs a
different one — where it will, because that layer wants a preconditioned iterative method rather than
a dense solve.

### Project after mass-weighting, never before

The sequence is: form the mass-weighted Hessian, build the **mass-weighted** translation and rotation
vectors, orthonormalise them, form the projector, and take the vibrational Hessian as the projected
mass-weighted one. **Projecting the Cartesian Hessian and then mass-weighting is a different
calculation** — the two operations do not commute, and the wrongly ordered version leaves small
residual couplings to the removed modes that contaminate the low-frequency end.

**And the projection belongs at a stationary geometry.** Translations are exact zero modes anywhere;
rotations are not, so off a stationary point the rotational projector removes real components and
distorts the Hessian. The interface must carry the gradient so a layer above can judge.

### Degenerate sets need a convention, and this is the trap

Inside a degenerate set the eigenvectors are arbitrary up to a rotation, so **any quantity built from
individual modes — cubic and quartic constants, an anharmonic truncation — is not unique until a
convention is fixed.** Left arbitrary, the result changes with the compiler, the linear algebra
library, or the thread count, and it presents as numerical instability when it is an interface
failure.

The convention belongs **at the harmonic layer**, which is the layer that knows the degeneracy
structure; and the layer must also **carry the degeneracy blocks** so a higher layer can rotate
deliberately if it needs to. Where symmetry is available, symmetry-adapted modes are the physically
meaningful choice; where it is not, a deterministic rotation inside each block, documented and
reproducible.

### Imaginary frequencies carry three things, not one

**The signed eigenvalue, the magnitude, and an explicit flag** — not a signed frequency alone, which
is ambiguous and lets a layer above silently take an absolute value and treat it as real. The layers
above are entitled to assume that a flagged mode has a negative harmonic potential along it, that the
harmonic approximation is invalid there, and that perturbation theory may be unreliable.

### The mode count is carried, not computed

A non-linear molecule removes three translations and three rotations; a **linear** one removes three
and **two**. The interface must carry the number removed, **which** were removed as a mask, and the
linearity flag **with the threshold used to decide it** — never a hard-coded six.

### What the handover must contain

"The complete quadratic force field" is the right idea and, as usually implemented, too little. For
the anharmonic and vibrational-CI layers to be written later without reopening this interface, the
handover carries: the equilibrium geometry; the masses and their unit; the displacement unit; the
Cartesian Hessian; the mass-weighted Hessian; **the projector**; **the translation and rotation
vectors**; the linearity flag with its threshold; the signed eigenvalues with their imaginary flags;
the eigenvectors; **the Cartesian-to-normal transformation and its inverse**; the normalisation and
phase conventions; **the degeneracy blocks and the rotation applied within each**; and the **mask of
removed modes**.

**The inverse transformation is the one that is easy to omit and expensive to do without** — without
it the anharmonic layer cannot map a normal-coordinate displacement back to Cartesian, and therefore
cannot compute the cubic and quartic constants.

**And the truncation is deliberately not in the handover.** The harmonic layer provides the force
field and the coordinate system; the vibrational-CI layer decides its own basis and truncation.

### The vibrational-CI layer, sketched far enough to constrain the interface

Its matrix is the vibrational Hamiltonian in a basis of harmonic-oscillator products. For a ten-atom
non-linear molecule there are **24 modes**, and truncating by total quanta gives dimensions of 325,
2,925, 20,475, 118,755 and beyond for two, three, four and five quanta. **Dense is practical to about
ten to twenty thousand; above that the solver must be iterative.**

**And the right iterative method is a preconditioned Davidson, not the vendored sparse library.** The
matrix is diagonally dominated by the harmonic zero-order energies, so the diagonal preconditioner is
effective and the analogy with the response solver's preconditioning is exact. **A shift-and-invert
route is the wrong one here**, because factorising the matrix destroys the sparsity that makes it
tractable.

**The interface consequence:** the force constants must be available in a form that lets the
vibrational-CI layer form matrix-vector products **without storing the full matrix** — the cubic and
quartic tensors in normal coordinates, or a callable that produces them.
