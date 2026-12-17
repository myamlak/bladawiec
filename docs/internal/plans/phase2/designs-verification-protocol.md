# The exact-condition gate: how it is operated

The answer from the external consult, in this note, that turns the verification gate into a working
protocol. The gate — the rule a functional must satisfy before it may land — was the owner's
answer to the objection that maximal coverage is indefensible when the verification burden is small.
This is what operating it actually requires.

---

## The method

For every functional family, each plausible implementation error is paired with the condition that
catches it. The errors are the four that actually occur: a wrong coefficient, a missing term, a
wrong sign, a wrong power. The conditions are exact identities and limits rather than
comparisons.

**Representative pairings, to show the shape:**

| Family | Errors, and what catches them |
| --- | --- |
| Local-density | A wrong exchange coefficient or a missing correlation term fails the uniform-gas limit, which is exact for this family. A sign flip fails the requirement that correlation energy be negative. A wrong power of the density fails the uniform-scaling relation, which holds only if the power is exactly four thirds. |
| Gradient-corrected | A wrong coefficient fails the known small-gradient expansion of the enhancement factor, whose coefficient is exact. A wrong power of the reduced gradient fails the same expansion, because only even powers appear. A sign error fails the requirement that the enhancement factor stay positive. |
| Hybrids | A wrong fraction of exact exchange fails the requirement that the functional reduce to the right limits at both ends of the coupling constant. A missing exact-exchange term shows up as the functional behaving as if the fraction were zero. |
| Meta-GGA | A wrong derivative with respect to the kinetic-energy density fails the one-electron cancellation of self-interaction, which is what that quantity exists to detect. A missing dependence on it fails the uniform-gas limit for it. A wrong power fails the scaling relation. |
| Range-separated | A wrong range parameter, or a missing long-range term, fails one of the two limits: as the parameter goes to zero the functional must become the global hybrid, and as it goes to infinity it must become the pure functional. |
| Dispersion | A wrong coefficient or a wrong power fails the asymptotic behaviour, which must be minus the coefficient over the sixth power of the separation. A sign error fails the requirement that the correction be attractive. |
| Double hybrids | A wrong correlation scaling factor fails the way the correlation energy must scale under uniform coordinate scaling. A missing correlation term fails the reduction to a conventional hybrid when the factor is zero. |

## Every check comes with a deliberate failure

Each condition is specified as a **passing case and a broken case**, with the broken one built
alongside so the check is proved not to be blind. A check that has never been seen to fail is not
evidence. The tolerances are derived rather than chosen. The passing cases sit at roundoff, and the
broken cases fail by orders of magnitude above it.

## Where no exact condition exists — the honest half

**This is the part that decides whether the gate is honest.** Three gaps were named:

- **Empirical dispersion corrections.** Dispersion is the weak long-range attraction between
  closed-shell fragments. Its asymptotic behaviour is exact but the coefficient is
  empirical, so no condition fixes it. The available substitute — that the coefficient is positive
  and the energy attractive — **does not catch a wrong but positive coefficient**. The substitute
  offered is a cross-check against a trusted reference for a small set of systems. That is weaker,
  because the reference may share the same error.
- **Regularised double hybrids** — a double hybrid adds a correlation term computed from the virtual
  orbitals to a hybrid functional, and the regularised ones are those where the scaling relation does
  not hold in the same form. The substitute is reduction to the unregularised limit, which is
  numerically hard to reach.
- **Some meta-GGAs** — functionals that read the kinetic-energy density as well as the density and
  its gradient — satisfy their exact conditions only approximately because of
  regularisation. The tolerance then has to be set by the size of the regularisation error, of the
  order of a part in a thousand in the enhancement factor, which is weaker than exact.

**And the gate's author would refuse to land functional families in that position.** Empirical
dispersion without a cross-check against a trusted reference, marked as conditionally accepted.
Regularised double hybrids without a numerically reachable limit. And any functional whose free
parameter is not fixed by an exact condition, unless a sensitivity analysis shows the likely error is
caught.

**This directly touches work already planned.** The planned work includes both dispersion forms, and
the older one already exists in the tree. Under this protocol it lands as *conditionally
accepted*, with a reference cross-check rather than an exact condition.

## How what was checked gets recorded

**A machine-readable manifest per functional, sitting beside the generated source.** It lists the
family, each check with its condition, its status, its tolerance, the runnable script that
performs it, and the reference. Plus a flag saying whether any exact condition exists at all for that
family.

The gate reads the manifests in continuous integration. **A functional with no manifest, or with no
passing exact condition, does not land.** That makes the omission visible rather than silent, and
is the whole point of recording it this way rather than in a comment.

## What it costs

The exact-condition checks are cheap: fractions of a millisecond to tens of milliseconds per
functional. **The full protocol over a hundred functionals is of the order of ten seconds.** That
is affordable on every push, and too slow for every commit. The recommendation is a small subset
in the commit hook and the full set in continuous integration.

## What the protocol cannot catch, and this is the finding to keep

**Local conditions are necessary and not sufficient.** A functional can satisfy every pointwise
condition and still be wrong in its global behaviour. Two global checks were named as the missing
inventory. For meta-GGAs, the **integrated self-interaction error for a one-electron system**. And
for range-separated functionals — those that treat the Coulomb interaction differently at short and
long range — **the consistency between the highest occupied orbital energy and
the ionisation potential**, which must hold for the exact functional.

The reduction-to-limit checks carry a second hazard. They are exact only if the limit is taken
analytically, and numerically a very small or very large range parameter suffers cancellation. A
loose tolerance can then hide a real error behind arithmetic noise.

**The gate is honest only if, for each family, it says which errors it cannot catch.** That inventory
does not exist yet and is the next thing to write.
