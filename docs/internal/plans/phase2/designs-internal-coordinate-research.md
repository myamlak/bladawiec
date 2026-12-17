# Delocalized internal coordinates: where the open research actually is

One consult received 2026-09-20, on the coordinate set a geometry optimiser steps in. It resolves a
contradiction this phase's own documents contained, and it names a single objective as the thing
everything else is downstream of.

---

## First: the contradiction, and its resolution

One document in this phase says the coordinate system is part of the deliverable — that the body of
the work is building the internal-coordinate set and keeping it valid. Another says the boundary stays
Cartesian and the external optimiser does its own conversion.

**Both are right, because they answer different questions.** The resolution is conditional on what
this project intends to claim:

- **If the coordinate system is the research object** — if the project intends to publish a
  coordinate-set method, an objective function for coordinate sets, or a demonstration that a
  construction changes convergence — **then it must be built here, owned here and exposed**, because
  the optimiser's internal coordinates are not the result and cannot be characterised.
- **If the electronic structure is the research object** and the coordinates are infrastructure, the
  boundary stays Cartesian, because exposing internal coordinates couples this code to a choice the
  optimiser may change and which is not this project's contribution.

**And the sentence that decides the shape of the answer: "a coordinate machinery that is not used is a
liability."** Building it without a claim is the one option that is clearly wrong.

---

## The finding that matters most: there is no objective function

**There is no published objective function for a coordinate set** — no scalar functional of the
coordinate transformation whose minimisation over admissible sets is stated and solved with the claim
that the minimiser is the best set for optimisation.

What the literature has instead, and each is less than an objective:

| What is used | Why it falls short |
|---|---|
| **Minimise coupling** — the off-diagonal elements of the Hessian in that basis | A qualitative design principle. It does not say how to trade one coupling against another, nor what norm over the Hessian |
| **Conditioning** — the condition number of the Hessian in that basis | A property of the Hessian *in a basis*, not a functional of the coordinate set. And it cannot be minimised independently of the energy surface |
| **Iterations to convergence** | Not a function of the coordinate set alone: it depends on the Hessian update, the line search, the initial guess and the threshold. Fixing those measures a particular optimiser, not a coordinate set |

**And the consult's judgement on what that means for this project:**

> **"This is itself the most interesting open direction in your list, because if you can state an
> objective function and solve for its minimiser, you have a principled answer to the primitive-set
> choice, the locality-conditioning trade, and the adaptivity problem simultaneously."**

and

> **"My judgment is that this is the single most valuable thing you could work on in this area, because
> everything else in your list is downstream of it."**

**The shape it suggests:** something like the condition number of the mass-weighted Hessian in the
coordinate basis, or the norm of its off-diagonal part, or a combination — subject to constraints on
the locality of the coordinates and the cost of the transformation. **Whether that has a closed-form
minimiser or must be solved numerically at each geometry is open.**

---

## The trade that is currently decided by convention

**Local coordinates** — individual bond stretches, angle bends, torsions — are intuitive, sparse and
cheap to transform, and easy to constrain. **They are also strongly coupled**: changing one bond
changes the optimal values of its neighbours, so the Hessian in that basis is far from diagonal and
the optimiser takes many steps learning the coupling.

**Delocalized coordinates** — eigenvectors of the primitive overlap — are close to the normal modes,
so the Hessian is nearly diagonal and convergence is fast. **They are also global**: each spans the
whole molecule, so the transformation is dense, expensive, and a step in one coordinate moves
everything, which makes constraints and interpretation hard.

**And there is no principled criterion for where on that trade to sit.** What the consult identifies
as the criterion that *would* work: **a weighted least-squares problem** — minimise a weighted sum of
the off-diagonal Hessian elements and a locality measure, subject to the coordinates spanning the same
space as the primitives. **"This is a well-posed optimisation problem, but I have not found it solved
in the literature. My judgment is that this is a tractable problem and that a solution would be a
genuine contribution."**

---

## Where the gaps are, ranked

| Direction | Gap |
|---|---|
| **The objective function** | **Open, and everything else is downstream of it** |
| **The primitive-set choice** | Open. Heuristic, "complicated", fragile for rings and unusual coordination |
| **Adaptivity — surviving a change of bonding** | Open, and the **sharpest practical failure** |
| **The locality-conditioning trade** | Open, and the cleanest problem |
| **The large-molecule construction cost** | Open. Whether it is linear in the atom count is not settled |
| **Reaction-path and transition-state coordinate sets** | Partly open — reduces to the adaptivity problem |
| **Periodic systems** | Partly open, narrower |
| **Constrained and frozen coordinates** | **Largely settled.** Not a frontier |

**On the sharpest failure, the state of the art is fragmented:** rebuilding on a trigger when the
connectivity changes, at the cost of losing the optimiser's Hessian history, which can stall or jump
the optimisation.

**On connectivity-free formulations:** they exist — distance-based descriptors are smooth and
differentiable and need no connectivity list — but they are **redundant and global**, and removing the
redundancy is "essentially equivalent to choosing a connectivity". **The reason they are not standard
is that the connectivity list is a useful regularisation: it encodes chemical knowledge and reduces
the dimensionality.** Such a formulation would have to earn its place by being more robust where
connectivity is ambiguous — transition states, metal centres, floppy molecules.

---

## Machine learning: the bottleneck is the training signal

Not fashion, and not mature. **What is real:** surrogate potential-energy surfaces trained *in a fixed
coordinate set*, where internal coordinates have been shown to beat Cartesian ones for the same
surrogate. **What is fashion:** the claim that the coordinate set itself is learned — a mapping from
local atomic environment to coordinates, or a weighting of primitives, or a connectivity list.

**And the reason it is hard, stated sharply: the quantity you want to minimise — iterations to
convergence — is expensive and noisy, so it is a poor training signal.** The condition number is
cheaper but is not the same thing, and a set that minimises it may not minimise iterations.

**Where it is most likely to work, and this is a concrete direction: the primitive-set choice.** A
learned selector for *which* bonds, angles and dihedrals to include, trained against a conditioning
proxy, "could be a credible contribution". A learned coordinate transformation is harder and no result
is expected soon.

---

## What a result would have to look like

**The test set:** ten molecules including at least one floppy chain, one ring, one reaction path and
one metal complex.

**The baseline:** delocalized internal coordinates, with the **same** Hessian update, the **same**
initial Hessian guess and the **same** convergence threshold.

**The target:** **reduce the median number of optimisation cycles by at least 25 percent**, while
**keeping the coordinate construction cost under 10 percent of total time for a 100-atom molecule.**

> **"If you cannot achieve that, the method is not worth pursuing. If you achieve it on easy molecules
> but not on the failure cases, the result is not credible."**

**And the demonstration must include a case where the method does not work**, so the boundary of the
result is visible.

---

## The honest counter-argument, which should be read before anything is started

> **"Cartesians have recently returned to favor because of their generality, and because it has been
> clearly demonstrated that if reliable second derivative information is available (i.e., a good
> starting Hessian) and the initial geometry is reasonable, then Cartesians can be as efficient as any
> other coordinate set for small to medium-sized molecules."**

**So a good optimiser with a good Hessian guess erases the advantage.** And the failures may be in the
energy surface rather than the coordinates: **a coordinate set cannot create smoothness where there is
none.**

**The regime where it is worth doing, in its own words:** large molecules with floppy degrees of
freedom, reaction paths where the bonding changes, and systems where the primitive-set choice is
difficult. **For small, rigid, well-behaved molecules the advantage is small and the field is
crowded.**

---

## The traps

All of them share one structure: **the coordinate set is built for a local geometry and then used in a
non-local search.**

| Trap | What happens |
|---|---|
| **The floppy molecule** | Well conditioned at the minimum, but away from it the coupling between torsions and everything else changes, and the set that was good at the start becomes poor |
| **The reaction path** | A bond forming or breaking invalidates the primitive set outright |
| **The metal centre** | Variable coordination, multiple spin states, ambiguous connectivity |
| **The large system** | The construction of the delocalized set becomes the bottleneck |
| **Symmetry** | A set that breaks symmetry at the start biases the search toward or away from the symmetric structure |
| **The initial Hessian** | **The improvement measured may be an artifact of the Hessian guess rather than of the coordinate set** |

> **"Any method that claims to be robust must be tested on systems where the connectivity changes,
> where the coordination is ambiguous, and where the system is large. If it is only tested on small,
> rigid, organic molecules, it has not been tested."**

---

## The ruling (owner, 2026-09-20)

**The coordinate system is a research object for this project.** The owner's decision, and it settles
the contradiction above: **the machinery is built here and exposed, deliberately, as a claimed
contribution** rather than left to the external optimiser.

**What that changes, and it is more than a boundary:**

1. **The geometry-optimisation block is no longer "an optimiser plus internal coordinates as
   plumbing".** The coordinate construction is a deliverable with a claim attached, which means its
   tests are evidence for the claim and not just regression.
2. **The two things this phase's plan said about the boundary are now one thing.** The sentence that
   the boundary stays Cartesian and the optimiser does its own conversion is **withdrawn** for the
   coordinate half; the interface exposes the coordinate transformation and the step conversion, and
   the optimiser drives in the project's coordinates.
3. **The cost the consult named comes with it, and is accepted**: coupling to the optimiser's
   interface, and the maintenance burden of keeping the construction valid as the geometry changes.
4. **And the one thing that must not happen:** the machinery must be *used*. A coordinate construction
   that is built and not exercised is the liability the consult named, and the ruling removes the
   option of building it without a claim.

**What is therefore on the table as work, in the order the consult ranked it:**

- **The objective function** — the direction everything else is downstream of, and the one a season
  should go to.
- **The primitive-set choice** and **adaptivity under a change of bonding**, the two largest practical
  gaps.
- **The locality-conditioning trade**, the cleanest problem, with its weighted least-squares shape
  already identified and unsolved in the literature.
- **The large-molecule construction cost**, and **a learned primitive-set selector** — the one
  machine-learning direction the consult called credible, because the bottleneck there is the
  training signal and conditioning is a usable proxy.

**And the target is recorded with it**, because a research object needs a way to fail: ten molecules
including a floppy chain, a ring, a reaction path and a metal complex; the **same** Hessian update,
initial Hessian and threshold as the baseline; **a median reduction of at least a quarter in
optimisation cycles**; **construction under a tenth of the total time at a hundred atoms**; and at
least one case included where the method does not work.
