# Phase 2 — milestones, dependencies, and the pull requests to make

> **SUPERSEDED AS AN ORDERING, 2026-09-21.** This document's milestone and pull-request table is a
> **work breakdown**, not a schedule. **The order to schedule against is the master plan's
> authoritative line:** `Stage 19 → 9 → 10 → 11 → 12 → 13 → 14 → 16 → 17 → 18 → Stage 15 (close)`.
> Where the two disagree, the master plan wins. The tables below remain correct as a description
> of what travels together — which is the question this document is actually good at answering.
>
> **Two numbering traps, added 2026-09-22, because this file and `PR1_plan.md` both say "the first
> pull request" and mean different objects.**
>
> 1. **`PR1_plan.md`'s "first pull request" is not this table's row 1.** Row 1 here is the previous
>    phase's loose ends alone, and row 2 is the contract and meta-GGA. What actually landed was
>    **`217ecbd4`** on `origin/main` — a single squash commit carrying row 1's loose ends, row 2's
>    contract, row 4's derivatives and solver, row 6's functional derivative layer in part, row 9's
>    harmonic interface, row 11's measurements, and the library-side work of rows 2/3/6. It is the
>    phase's **second** change under this table's numbering, and it is **merged**.
> 2. **Milestones 0, 1, 2, 3, 8 (in part), 10 are advanced by it and Milestone 0 is not closed.**
>    For what each stage now holds, read `steps_summary.md`, whose per-stage entries carry the
>    landed and open rows; this table's "needs" and "can run alongside" columns are unaffected and
>    still describe the work breakdown.

This is the phase's working plan. It answers three questions: what order the work can go in, what
has to wait for what, and which changes travel together as one pull request.

## The rule this plan is built on

**A pull request is the unit of work.** Anything that can be resolved in parallel goes into one pull
request rather than several. A pull request is not "one task" and not "one module". It is a set of
changes that share a reason, land together, and can be reviewed as one thing.

**The test for whether two changes belong in the same pull request:** can each be finished and
reviewed without the other? If yes, they were never one change, however related they look. If no,
they are one pull request. That happens when one of the two is meaningless or untestable until the
other lands.

**The test for whether two changes can run in parallel:** does either change the contract the other
is written against? If neither does, they can proceed at the same time by different people and land
in either order. If one does, everything written against it has to wait. That is a dependency, not a
preference.

## The milestones

A milestone is a point where the code can do something it could not do before. Milestones are the
unit of reporting: progress is how many milestones are done, not how many tasks are.

**Milestone 0 — the phase-1 loose ends are closed.**
The five items the previous phase's close could not finish. Independent of everything else in this
phase. Runs first because the previous phase cannot be declared closed until it is done. It gates
nothing here.

**Milestone 1 — the functional library's input contract carries the new quantity, and meta-GGA
functionals work.**
A meta-GGA is a density-functional approximation that needs one more quantity than the simpler
rungs do. The contract has to carry that quantity before anything can use it. This is the first
visible widening, and it is deliberately first because it changes the contract
that three other streams are written against. Until it lands, everything that consumes the contract
is written against a contract that is about to change. The three consumers are the derivative
layer, the device path and the double hybrid.

**Milestone 2 — dispersion in both forms.**
Dispersion is the weak attraction between molecules that depends only on where the atoms are, not
on the electron density. This milestone is therefore independent of the contract change, because it
never reads the density the contract carries. It can proceed in parallel with Milestone 1 from day
one.

**Milestone 3 — first-derivative integrals, and the response solver.**
The derivative integrals: the nuclear-coordinate derivatives of the one-electron, two-centre and
three-centre integrals. The coupled-perturbed solver, which is the routine that works out how the
orbitals respond when the molecule is perturbed, and which the second derivative will sit on. The
solver's first case is an electric-field perturbation, which needs no derivative integrals, so the
two halves can be built at the same time.

**Milestone 4 — the double-hybrid skeleton.**
A double hybrid is a functional that mixes in a fraction of the correlation energy from an
excited-determinant calculation. This milestone builds the skeleton only: the provider seam,
declared and wired, with the correlation maths left to a later phase and the
refusal in place where it belongs. It needs the contract from Milestone 1. Otherwise it is
independent.

**Milestone 5 — the density-functional derivative layer.**
Exchange-correlation is the part of the energy that a density functional approximates rather than
computes exactly. This milestone differentiates it: the grid's derivatives through the atomic
partition and its cutoff, the functional's second-derivative tier, and the assembly of the
exchange-correlation gradient. It needs Milestone 1 for the contract and Milestone 3 for the
derivative integrals.

**Milestone 6 — second-derivative integrals.**
The analytic second derivatives of the same integral families. It needs the first-derivative layer
from Milestone 3. That layer's recurrence is written to take a derivative order, so the second
derivative is an extension rather than a second implementation.

**Milestone 7 — the device path, shaped around transfers.**
As much work on the device as possible, with the exchange-correlation term already on it. Needs
Milestone 1's contract, because the device evaluator has to carry whatever fields the contract
gains. Independent of the derivative work.

**Milestone 8 — harmonic vibrational frequencies.**
The analytic second derivative assembled from the response solver, the density-functional
derivative layer and the second-derivative integrals. This is the end of the derivative chain and
nothing else in the phase depends on it.

**Milestone 9 — geometry optimisation.**
A driver that moves the nuclei until the forces vanish, consuming the analytic gradients.

**The coordinate system is part of the deliverable, not an implementation detail.** Cartesian
coordinates are the obvious choice and usually the wrong one. They describe a rotation and a
translation as changes in many coordinates at once, so the optimiser spends its steps undoing
motion that changes no energy. The steps it does take are not adapted to the shape of the surface
either. A set of internal coordinates removes the rigid motions and takes far fewer steps on the
same molecule. Internal coordinates are bond lengths, angles and the like, in a redundant set that
is allowed to be over-complete.

The consequence for planning is that this milestone is larger than "add an optimiser". The body of
the work is building the internal-coordinate set, keeping it valid as the geometry changes, and
converting steps between the two representations. That work belongs here rather than being
discovered during the milestone.

**Needs the analytic gradient before anything can be verified, but not before it can be built.**
The optimiser wrapper, the run record and the connectivity check are all written against a stub that
returns zeros, and the plan is explicit that this half is buildable and testable on its own with
nothing else landed. So it can start on the first day and cannot *finish* until the gradient lands —
which is what the table below means when it lists it alongside the milestones that need nothing.

**Milestone 10 — the scaling measurements.**
The crossover constant that is still an unmeasured placeholder, the grid-pruning decision, and the
protocol records. It is independent of all of the above, with one exception: it measures code that
the earlier milestones change, so the measurement wants a frozen revision.

## What can run at the same time

Reading the table by row: a milestone can start once everything in its "needs" column has landed.

| Milestone | Needs | Can run alongside |
| --- | --- | --- |
| 0 — the loose ends | nothing | everything |
| 1 — contract and meta-GGA | nothing | 2, 3, 9 |
| 2 — dispersion, both forms | nothing | 1, 3, 9 |
| 3 — derivative integrals and the solver | nothing | 1, 2, 9 |
| 4 — the double-hybrid skeleton | 1 | 5, 6, 7 |
| 5 — the functional derivative layer | 1, 3 | 4, 6, 7 |
| 6 — second-derivative integrals | 3 | 4, 5, 7 |
| 7 — the device path | 1, **and the functional library's own remaining boxes** (see the correction below) | 4, 5, 6 |
| 8 — harmonic frequencies | 5, 6, and the solver from 3 | nothing |
| 9 — geometry optimisation | the gradient milestones | 10 |
| 10 — the scaling measurements | a frozen revision | 0, 1, 2, 3 |

**The shape of it.** Milestones 1, 2, 3 and 9 can all begin on the first day, by four different
hands, and none of them touches another's files. That is the widest the phase ever gets. The second
band, milestones 4, 5, 6 and 7, opens as the first band lands and is almost as wide. Milestone 8 is
a single narrow join at the end. It is the one place where a delay anywhere upstream becomes a
delay everywhere.

**The one dependency worth staring at** is Milestone 1 being a precondition for three others. It is
the contract change, so everything that consumes the contract is blocked behind it. None of those
three depends on meta-GGA functionals as such. This is why it is first: if it slipped to the end,
the derivative layer, the device path and the double hybrid would each be written twice.

**Correction to the device path's row, found by reading its own plan.** This table lists only the
contract as its input. The device path's own plan says it has "a hard dependency on both" the
functional library being fully landed and the RKS/UKS integration being landed — "not a soft one" —
and the functional library is still **partial**: it carries two open exit-checklist boxes (the D3
reference-value box and the Libxc-verification box) and `pw91_c` as the one named variant. So the
device path is blocked behind those boxes closing as well as behind the contract. *(Corrected
2026-10-19: this sentence said five open exit-checklist boxes and one open red; §A.11 has nine
boxes, seven ticked and two open, and `p86` was fixed 2026-09-17.)*
The row above is corrected; the milestone's own text is corrected with it. **This is a correction
the earlier table should have carried**: a dependency on a stage that is already partly landed does
not disappear because the plan's row was written about the part that is not.

## The pull requests to make

Each row is one pull request. The "content" column names what travels together and why they cannot
be split.

| Pull request | Content | Why these travel together |
| --- | --- | --- |
| 1 | Milestone 0 in full | The five items share the input parser, the driver and the record writer. Splitting them means reading the same three files twice. |
| 2 | The contract change and meta-GGA | A contract with no consumer cannot be tested, and a consumer with no contract cannot be written. |
| 3 | Dispersion, both forms, in its own submodule | Both forms share a caller surface, and the key that selects between them has to exist once. |
| 4 | The first-derivative integrals **and** the response solver | The solver's first case is an electric-field perturbation, which needs no derivative integrals, so the two can be built concurrently. The solver's interface is also cleaner when its author is not waiting on the other half. |
| 5 | The double-hybrid skeleton | Small, and its seam is defined against the contract. Nothing else in flight touches its files. |
| 6 | The functional derivative layer | It changes the grid and functional library alongside the main code that consumes it, and those two halves only make sense reviewed together. |
| 7 | The second-derivative integrals | Extends the recurrence driver from pull request 4 rather than replacing it. |
| 8 | The device path | Its own module and its own files. It can be developed and reviewed without any of the above. |
| 9 | Harmonic frequencies | The join, and only meaningful once its three inputs are in. |
| 10 | Geometry optimisation, including the internal-coordinate machinery | The optimiser and the coordinates are one change: an optimiser in Cartesian coordinates would have to be rewritten, not extended, when the coordinates arrive. |
| 11 | The scaling measurements and the protocol records | Measurements and records only. No code under test changes, so it can be taken at any point on a frozen revision. |

**Two of these are worth splitting further if they grow.** I would rather say so now than discover
it late. Pull request 4 carries both the integral derivatives and the response solver. If the
solver turns out to need a different interface as the second derivative comes into view, the
integral half should land on its own and the solver follow. Pull request 8 covers the whole device
path. If the evaluator and the composition turn out to be separable, the evaluator is the half
worth landing first, because it is the half the energies depend on.

**Pull requests that must not be merged independently**, even though each is reviewable alone:

- Pull requests 2 and 5: the contract and the double-hybrid seam. The seam is written against the
  contract. A seam merged before the contract describes a shape that does not exist.
- Pull requests 4, 6 and 7: the derivative integrals, the functional derivative layer and the
  second-derivative integrals. Each is reviewable on its own, but frequencies need all three. A
  partial merge leaves a gradient that looks finished and cannot be differentiated again.
- Pull request 1 and anything else. It is the previous phase's close. Merging it alongside new work
  makes the close's evidence ambiguous about what revision it was taken on.

## How to read progress

Progress is milestones, not pull requests: **how many of the fifteen milestones are done, out of
fifteen** — the eleven in the first table plus the four added after the rulings.
A pull request that is open is not progress; a milestone that can do something new is.


---

## Added after the rulings of 2026-09-20

Four blocks were created by decisions taken during the planning, and one defect was found by an
audit. They belong in the milestone list and were not in it.

**Milestone 11 — the Fock-build planner.** The caller names the algorithm and the accuracy for each
half of the build, and the engine returns a plan or refuses by naming the constraint it cannot
satisfy. It has no dependencies and three of the other blocks touch it: the device boundary is a
constraint it enforces, the cost table is its estimator, and a distributed build has to appear in the
plan. **The smallest useful version is two builders, not six**, beginning with the provider
interface — because the planner is only as honest as what it plans over. Nothing else waits on it.

**Milestone 12 — distributed execution.** The owner brought this into the phase after it had been
deferred. **What is distributed first is the device kernel dispatch, not the host loop** — the old
plan distributed the shell-quartet loop, and with the device owning the kernels that loop may be
negligible. It needs a measurement the old plan never asked for: the split between host and device
time in the current build. **The derivative chain is not distributed in this phase**, because a
response solver's collectives are irregular where a build's are one reduction per iteration.

**Milestone 13 — property coverage, and the wavefunction view.** Every property that can be computed
should be computable for every kind of wavefunction. The shape is a read-only view of a converged
wavefunction plus a declaration per property of what it needs, so that coverage becomes structural
rather than a property-by-property repair. **The trap is that a wavefunction restricted in space may
still be open in spin**, so a property that treats "restricted" as "the spins are equal" is wrong for
it and passes every closed-shell test. **The first commit fixes nothing** — it introduces the view and
makes the current mixture visible, which is what stops new silent gaps appearing.

**Milestone 14 — restricted open-shell Kohn-Sham.** The owner brought this in because it is the kind
whose spin density the closed-shell assumption gets wrong, so the property work is about it. It is
separate solver work and carries its own verification: the spin density checked against a high-spin
reference.

*(Owner decision owed, recorded 2026-10-19: this paragraph contradicts `steps_summary.md:305-310`
("ROKS alone is unlanded ... out of the deliverable by the plan's own §2.5"), which records ROKS
as OUT of the phase by Stage 10's own §2.5 decision, with the `done` token ruled 2026-09-13
because ROKS is not in the deliverable. The contradiction is listed as PR4 plan decision
4 (`PR4_plan.md:187-189`). No side is chosen here; an owner ruling decides which reading stands.)*

### Dependencies

**Correction to the planner's row, found by reading its own plan.** This table said it "needs
nothing", and that is true of its first half only. Its own plan says the device boundary must land
first, "because it is a hard constraint the planner enforces" — a provider declares whether it needs
a device, and the planner refuses a plan that cannot honour that. The device boundary is the device
path's, which needs the contract. **So the planner's first half starts on the first day and its
device-aware half waits for the device path**, and the two must not be scheduled as one block. Its
own plan says the same thing from the other side: the planner "can be written against a single-rank
interface and extended later", and the cost table "can be stubbed with rough constants and refined
in parallel".

| Milestone | Needs | Can run alongside |
| --- | --- | --- |
| 11 — the planner | nothing to start; **the device boundary to finish** (see the correction above) | everything |
| 12 — distributed execution | the device path's dispatch, and the host/device measurement | 13, 14 |
| 13 — property coverage | nothing to start; the view is first and fixes nothing | 11, 12, 14 |
| 14 — restricted open-shell | the property view, to be tested against | 11, 12 |

### A defect found by audit, to fix

**An orbital-interaction analysis on a restricted Kohn-Sham run silently returns a Hartree-Fock
decomposition labelled as Kohn-Sham.** The refusal tests only for an unrestricted wavefunction, so a
restricted Kohn-Sham run falls through into an analysis that takes no functional and no
exchange-correlation term at all. Measured on water, the fragment, electrostatic and Pauli terms are
bit-identical between the two methods while the identity the method promises is off by 0.9 Hartree,
and the run exits successfully. **The fix is to test for a Kohn-Sham run in the same predicate**, and
it needs its test. This is a correctness defect and belongs before the property work, not inside it.

**And the same audit found that Kohn-Sham property coverage is thin.** A Kohn-Sham run does request
properties — `driver/tests/ks_input_file_test.cpp:281-313` runs an RKS input asking for
`xc_gradient` and `density_at_nuclei` — so the eight properties the documentation treats as
available everywhere are only partly covered on the Kohn-Sham side, which is exactly the gap the
coverage record exists to make visible, and the reason the record is the first commit rather than the
last.


### Scope boundaries settled, and one addition (owner, 2026-09-20)

**Property derivatives are out of this phase.** The property block computes and reports; nothing in
it is differentiated with respect to nuclear motion. The phase's derivatives are derivatives of the
*energy*, which is a different quantity. The boundary is deliberate rather than an omission, and it is
recorded so a later reader does not read the absence as a gap.

**Restart is in, for the sweeps.** The force-field and variational sweeps are the longest runs the
phase creates — hours to days for a ten-atom molecule at the larger truncations — and a run that dies
at hour nine currently starts again from zero. **Checkpointing those sweeps is cheap once the geometry
interface exists**, because that interface already produces energies and Hessians at displaced
geometries one at a time, so the checkpoint is a record of which displacements are done and what they
returned. It is a new milestone and it depends only on the geometry interface.

**A fifth milestone is owed, and it is small:** sweep checkpointing, above the geometry interface and
below the force field and the variational solver.

### A route to the Hessian that was never examined

The reference implementation I was told to look at for structure carries **two** routes to the
analytic second derivative: the coupled-perturbed one every consult so far has assumed, and a
**sum-over-states** one. The second has never been mentioned in this corpus. Since a second route is a
thing to maintain, its presence in a mature implementation is evidence of a case one handles badly —
and the question of which case that is has been put to a consult rather than decided by assumption.


### The large category: what is known, 2026-09-20

**The release is cut and the tag moved.** The public repository now holds one commit carrying both
`main` and the release tag, and the working tree here is on it — the same revision, with the pinned
libraries at their tops and the private material untracked beside it.

**The routine matrix is green on that revision**: eleven legs, both ARM ones included, and the two
Windows legs and clang-tidy job that the previous tag failed on.

**The large category has not completed a run.** It is dispatched separately — it does not run on a
push to main, only on a release tag or by hand — and on this revision both its legs are still inside
their test step. Its previous outing was on the withdrawn tag, where it died compiling before a
single test executed.

**So the honest statement is: this category has no completed result at any revision.** The first
thing to record here is therefore not a list of issues but the fact that there is no list yet, and
that the category's entire history is one attempt that failed to build.

**What the plan should carry from this.** The category is the only evidence the long tests have, so a
revision cannot be called fully verified until it has run there — and the phase's acceptance question
should account for that rather than treating the routine matrix as sufficient.

### The category's first completed run, and what it found (2026-09-20)

**It ran to completion for the first time, and both legs failed.** Run `35523118014`, dispatched by
hand on the `v0.1.0` revision. Thirty-two tests executed; thirty passed, one failed, and one timed
out. The section above said this category had no completed result at any revision; that sentence is
now replaced by this one.

**The two failures are different in kind, and only one of them is a defect.**

**One — a timeout, and it is a test too slow for the harness rather than a wrong answer.**
`DriverErrorTest.LeanWordAdmitsTheLeanMemberAboveTheCeiling` hit the per-test limit at
**2400.02 seconds** — forty minutes, and the limit exactly, so it was cut off rather than finished.
Its neighbours in the same suite run in **0.08 to 16 seconds**, and what it checks is that a word is
admitted above a ceiling: a guard, not a computation. **Forty minutes for that is not a long test; it
is a test doing work it should not be doing**, and the fix is to find what it actually runs and bound
it, or move the expensive part into a fixture small enough to finish. **This is the failure the
category's absence was hiding** — it cannot fail in a routine run, because the routine run does not
contain it.

**Two — an assertion about the run record, with the physics around it inside budget.**
`DriverPinTest.C24ChainQfmmRhfMatchesDirectInsideThePresetBudgets`, at
`driver/tests/run_driver_test.cpp:5710`, expects the loose-preset composed run's record to contain
`"geometric_far_pair_count": 73785,` and **the string is absent**. The energies in the same output
are well inside their gates — `9.732094e-05` on the loose preset, `8.404550e-08` on the normal one —
so the calculation agrees with its reference and **the record is what disagrees with the test**.

**The first thing to check, named because the plan already carries the number:** this phase's own
Stage 12 notes record the post-flip far-pair extent as **65803**, while the test asserts **73785**.
Two numbers for one quantity, in two documents, is exactly the shape this project treats as a finding
rather than a detail. **The fix is to determine which moved** — the fixture's extent, the emitted
count, or the assertion — and to make the test read the quantity from the run rather than pin a
number that a legitimate change can move.

**What this changes for the phase.**

- **The category is dispatched by hand or by a release tag, so neither failure can be caught before
  a tag.** Both fixes belong before the phase's acceptance record, and the timeout belongs before
  anything else is added to that category, because a 40-minute wall limits how much can live there.
- **Neither failure is in this pull request's blocks**, so neither blocks the first block. They are
  recorded here as work the phase carries, with the timeout first: it costs a slot in the category
  for every run.
- **The revision `v0.1.0` is not fully verified**, and the phrase "green on the routine matrix" is
  accurate about the routine matrix only. Anywhere this plan says a revision is verified, this
  section is the qualification.


---

## The working regime this plan runs under (owner rulings, 2026-09-20)

The plan was written for direct pushes to `main`. Three rulings change how it is
carried out, and they are recorded here because they change what "one pull
request" means.

**The pull request replaces the self-review marker.** The marker and the
delivered self-review report exist to guard the push that publishes. On a pull
request the review *is* the pull request — the diff, the checks it runs and the
owner's reading of it — so a push that updates a branch is unguarded and the
review happens once rather than twice. The guard enforces the boundary by
reading the push's own refspec: a branch push passes, and `main` is still
blocked without the marker. The protocol itself is unchanged for the push that
updates `main`.

**The branch unit is decided per case.** There is no standing rule that one
branch is one milestone or one block. Whether a pull request carries one
milestone or four is a call taken when that block of work starts, against what
the work plan says can run at the same time.

**A pull request carries the milestones it closes, with measurements.** Not a
diff and a note: what was measured, against what, and what the checks showed —
numbers rather than a claim. This matters most where a milestone's whole claim
*is* a measurement, which is most of this phase.

**Which lanes run on a pull request.** Only the routine matrix fires —
`ci.yml` (the Linux and Windows legs, both ARM legs, the sanitizer leg, macOS,
the Doxygen gate, the release legs and clang-tidy) plus CodeQL. **Two workflows
deliberately do not run**: the large category, which is dispatched by hand or by
a release tag, and the documentation workflow. So a green pull request says
nothing about the long tests, and the large category still has no completed run
at any revision (see the section above).

---

## The first block (owner ruling, 2026-09-20)

**The grouping rule that governs: parallel work goes in one pull request.** The
other rule in this document — that two changes each reviewable alone are two
pull requests — is a rule about what belongs *inside* one pull request, not a
rule that splits it. It was read as governing by the first draft of the first
block, and the owner ruled otherwise.

**The second milestone and the density-functional derivative layer are one pull
request's worth of contract work, not two freezes.** Both extend the same frozen
kernel-API contract and its seam headers. Stage 9's own rule is that the contract
is written before either side codes. So **the contract change reserves the
derivative fields and carries a version-bump rule**, and the derivative layer's
own contract growth is a small additive edit against that reservation rather
than a second freeze. The alternative — folding the derivative contract work
into the first milestone — was considered and refused, because it stops the
first milestone's opening commit from being small.

**The first pull request carries four blocks and one small piece.** They can all
begin on the first day, and the evidence for each is in the milestone text above:

| Block | Why it can begin now |
| --- | --- |
| The contract change, with the derivative fields reserved | It is the root. Three blocks are written against it. |
| The density-functional derivative layer | The grid and functional derivative tiers are `external/excgrid`-internal and have no dependency on the first-derivative integrals. It is the longest block in the phase. |
| The first-derivative integrals, then the response solver | The solver needs only the one-electron derivative classes, and the first-derivative stage's opening commit *is* those classes. |
| D4 dispersion | Geometry-only. No dependency on the contract, the grid or the integrals. D3 already landed. |
| The harmonic interface's shape proof (header, stub, one test) | It needs nothing. It fixes the conventions before anything expensive exists. |

**The previous phase's loose ends split.** Its three code items (the seam
wiring, the four knob-conformance items, and the integral-test compile failure)
merge **first, as their own small pull request**, so nothing else waits on them.
Its two timed items — the profiler-candidate acceptance and the timing-protocol
records — book windows on the close's clean machine and are not in any pull
request. A pull request carrying them could not merge until that window
happened, which would hold the contract change behind a clean machine.

---

