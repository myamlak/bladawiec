# Making every property work for every kind of wavefunction

The consult answer on the owner's requirement that all properties be computable for all of
restricted and unrestricted, Hartree-Fock and Kohn-Sham.

---

## The shape that makes coverage structural

**A view of the wavefunction, plus a declared requirement per property.**

The view is read-only and exposes only what a property is allowed to depend on: the total density,
the spin density, the two spin densities, the basis, the geometry, the electron count, the
multiplicity, the kind of wavefunction, the orbitals and their energies and occupations.

Each property then **declares what it needs**, as capabilities rather than as a list of wavefunction
kinds. A property that needs a total density says so. One that also needs the spin density says that.
**The dispatcher checks the declaration against the view**: if the view supplies what was asked for,
the property runs; if it does not, the run is refused and the refusal names the capability that was
missing.

**What this buys.** A property written against the total density works for every wavefunction kind
that has a total density, automatically. The ten properties are not fixed one at a time — the view is
fixed once, and each property states its needs once.

### Three honest classes, and the third is the one that does not fit

1. **Properties of the total density.** They work everywhere a total density exists.
2. **Properties that need the two spins separately.** They work wherever the spin density is
   available, and are refused honestly where it is not.
3. **Properties that need more than one converged wavefunction, or more than a density.**

**Fukui functions are in the third class and must not be forced into the first.** They are not a
function of one wavefunction — they need the neutral, the cation and the anion, or at least the three
electron counts. That is a different kind of input, and it should declare that it needs several
wavefunctions and be computed by something that owns the runs. The density-functional analysis and
the electrostatic potential may also need a grid, and the orbital-interaction analyses need orbitals.
Those are expressible as requirements on a richer context, but not through a density-only view.

## The spin-resolved case, and the trap in it

**Expose both the total density and the spin density, and derive the two spins from them.** That is
the best interface because restricted-open-shell naturally provides a total and a spin, and
unrestricted naturally provides the two spins.

**The trap: a closed-shell wavefunction has exactly zero spin density, and a restricted one does
not.** Restricted open-shell is restricted in its spatial orbitals but open in spin, so its spin
density is real. **Any property that assumes "restricted means the spins are equal" is wrong for it,
and the assumption passes every test written on closed-shell molecules.**

So the property code should never ask what kind of wavefunction it has. It asks for the total and the
spin. **The wavefunction kind owns the meaning of those two objects**, and where the spin density is
genuinely unavailable the run is refused rather than guessed.

## What should be refused

Refuse when the mathematical object a property needs is not supplied, or is not uniquely defined by
that kind of wavefunction. The refusal names the property, the kind, the missing capability, and why
no fallback was used. Three examples of the right shape:

- A spin population cannot be computed without a spin density, and **no fallback is applied because
  halving the total would silently set the spin density to zero.**
- Fukui functions cannot be computed from one wavefunction; the refusal says how many were supplied.
- Separate alpha and beta orbital coefficients cannot be computed for restricted open-shell, because
  in that representation they are not independently defined.

**Three honest refusals are better than ten properties that quietly assume a closed shell**, and the
refusal belongs in the coverage record rather than being an afterthought.

## The hard case: restricted open-shell

It has a total density and a real spin density, and for the common high-spin case the spin density
is the sum of the open-shell orbital densities. General coupling can involve fractional occupations.
**The property layer should not know any of that.** It receives the two densities and asks nothing
about how they were produced. The difficulty is not in the property layer — it is in getting that
wavefunction's spin density right and testing it against a reference with a non-zero spin.

## How the coverage is recorded

**A machine-readable manifest per property**, listing the capabilities required and optional, the
conditions under which it refuses, and the names of the tests for both the working cases and the
refusal cases.

Continuous integration then reads the manifest and the registries and checks, for every property
against every kind, one of exactly two things: **either the requirements are a subset of what the
kind provides, and there is a test that computes the property and checks it against a reference — or
the requirements are not a subset, and there is a test expecting a refusal naming the missing
capability.**

It also checks that every property has an entry and every entry has an implementation. **The matrix
is generated from the manifest rather than hand-maintained**, so an omission is visible instead of
silent. Known holes are recorded explicitly rather than left as blank cells.

## What to build first, and it fixes nothing

**The first commit should not fix a single property.** It introduces the view, the property
interface and the capability list; adapts the existing properties only enough to *declare* what they
need and to read through the view, **without changing any algorithm**; and adds a test that
enumerates every property against every kind and prints the matrix.

That one commit makes the current mixture visible and stops new silent gaps appearing. Then the
migration: the total-density properties to the view, so they work everywhere; then the spin density
and the spin-resolved properties; then that wavefunction's spin density done properly and tested;
then restricted open-shell Kohn-Sham if it is wanted; then the multi-wavefunction driver for the
Fukui functions.

**If that is too large, there is a boring version**: one header holding the capability list and a
helper that returns the four densities for a wavefunction, with each property declaring which kinds
it supports. Less elegant, and it still makes the assumptions explicit and testable.

## The failure to expect

**A property passes every kind in the suite and is still wrong for one of them, because the suite
uses closed-shell molecules throughout.** For a closed-shell molecule the two spins are equal and the
spin density is zero; an unrestricted calculation on a closed-shell molecule often converges to the
same answer. **A property that hardcodes the spin density to zero therefore passes every test.**
Restricted open-shell on a genuinely open-shell molecule would catch it — unless that case is not in
the suite, or the suite's open-shell case is itself a closed-shell molecule.

**So the coverage record is not the fix on its own. The fix is tests with open-shell molecules that
have a real, non-zero spin density, and spin-resolved quantities checked against reference values.
Supported has to mean tested against a non-zero spin, not merely executed.**

## What the consult would attack

**The view's own promises.** A capability is only as good as the object behind it: if the spin
density is wrong for restricted open-shell or unrestricted Kohn-Sham, then **every property that
trusts it is uniformly wrong.** So the view needs its own tests — the electron count, the spin sum
rule, zero spin for a genuine closed shell, the unrestricted spin density against known open-shell
systems, and the restricted open-shell spin density against a high-spin reference.

**And the temptation to build one object that does everything.** Density, orbitals, grids and the
multi-wavefunction cases should be separate, and the distinction between the method and the kind of
wavefunction matters for properties that depend on orbitals rather than on the density.


---

## Owner rulings (2026-09-20)

**The view and the declarations are built**, not the smaller version. The wavefunction view, the
capability list and the per-property declarations are the shape; coverage becomes structural rather
than a property-by-property repair.

**Restricted open-shell Kohn-Sham comes into this phase.** It is the kind whose spin density the
closed-shell assumption gets wrong, so the property work is about it. Bringing the kind in means the
coverage matrix has no hole where a kind is simply absent, and it comes with its own verification —
the spin density checked against a high-spin reference, which the consult named as the view's own
necessary test.

**Both add work the phase plan does not yet carry.** Two milestones are owed: the wavefunction view
and the property coverage, and the restricted open-shell Kohn-Sham kind itself. The work plan is
being rewritten for readability as this is recorded, so the milestones are added once that pass is
clear rather than edited underneath it.
