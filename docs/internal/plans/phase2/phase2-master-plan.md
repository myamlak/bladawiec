# Phase 2 Master Plan — DFT + GPU Integrals + QFMM Completion

> **Status 2026-11-01.** The owner widened the phase's scope after a three-axis capability audit.
> `phase2-funded-program.md` is the executable programme for those decisions: open-shell
> derivatives, ROHF/ROKS, range-separated hybrids, a production meta-GGA set, Stage 13
> un-deferred, the complete GPU path, the matrix-free response operator, the total Hessian
> assembly, Stage 20, the property view, and the runtime-effectiveness instrument. Where this
> plan and that programme differ on the funded items, the programme wins.
>
> **Amended 2026-11-29.** `phase2-plan-2026-11-29.md` is the plan of record for the remainder: it
> re-derives the list against the tree, re-specifies B1 and D4, adds N5–N11 and R6, and assigns
> every debt entry a named phase. Where this plan, the 2026-11-01 programme and that document
> differ, the 2026-11-29 document wins.

## What Phase 2 must deliver (owner, 2026-09-20)

This is the phase's destination, stated as what the code must be able to do when the phase ends.
It is not a stage list. The stages below are how it is reached.

- **Meta-GGA functionals** (the tier above GGA, which also uses the kinetic-energy density),
  alongside the LDA, GGA and plain-hybrid tiers already covered.
- **A double-hybrid skeleton** — the machinery present and wired, so the correlation half can be
  filled in behind it later rather than needing the plumbing built first.
- **D3 and D4 dispersion** (the standard corrections that add the van der Waals attraction a
  functional misses).
- **Good scaling for DFT, with grid pruning included.**
- **A CUDA path that does as much work on the device as possible** — chosen for the transfers it
  avoids rather than for the kernels it ports.
- **Gradients good enough for geometry optimization.**
- **Second derivatives, enough to compute harmonic vibrational frequencies.**

**Where the phase stands against it.** Two of the seven are already the phase's own text. D3 is
Stage 9's, and grid pruning is Stage 14's, routed there because that stage owns the grid-error
budget. The other five are a widening. Four of them contradict a deferral written in a
current plan:

- **Meta-GGA** is deferred by Stage 9's functional-family boundary, which stops at LDA, GGA and
  plain hybrids.
- **Second derivatives** were deferred twice over — Stage 9 shipped order-1 kernels only, and
  Stage 16 named second and higher derivatives among the things it explicitly did not do.
  **Corrected 2026-10-19: both halves are superseded.** Stage 16's 2026-09-20 amendment
  (`phase2-stage16-derivative-integrals-plan.md:68-120`) puts second derivatives in the phase's
  scope and designs the surface for a derivative order from the start. The committed
  `external/excgrid` revision `7e5bcce` carries second-derivative tiers for all twenty-four
  functionals (PR #3), so its kernels are no longer order-1 only.
- **D4** is landed as a two-body energy in the `dispersion/` module (`D4TwoBodyEnergy`); its
  coordinate gradient is refused by name, the ATM three-body term is absent, and no dispersion
  Hessian exists or is planned.
- **The double-hybrid** exists as a *seam* only. Stage 10 defines the interface into the
  correlation module and leaves the math behind it to a later phase.
- **Geometry optimization** is named across the plans as a consumer of gradients, but no stage in
  any phase owns the optimisation loop itself.
- **The GPU requirement is the sharpest widening.** Stage 11's stated aim is no *additional* CPU
  round-trip beyond the one the host seam already pays. What is required is stronger: the device
  work is to be shaped by how much transfer it avoids.

None of this re-plans a stage. It is the destination those stages are measured against, recorded
now so that a plan written later can be written against it. The derivative and response stages
are staging records today, and this is what they will be planned toward.

**Close criteria are deliberately left open** (owner, 2026-09-20). What marks the phase finished is
not fixed yet.

**Order, and two shape decisions (owner, 2026-09-20).** Asked which of the seven is the first
visible milestone, the owner named **the functional tier** — meta-GGA, the double-hybrid skeleton,
and dispersion. The others do not stop. This sets what is designed first, and it is the shortest
step to a visibly wider code because it lands inside the grid-and-functional library, which already
exists with its own tests and its own CI.

- **The derivative and response chain is designed in one piece, with the second derivative already
  in view.** The orbital-response solver beneath the Hessian does not exist yet, so it is designed
  knowing a Hessian will sit on top of it rather than being reopened when the second derivative
  arrives.
- **D3 and D4 dispersion are taken together**, in one pass, since they share the geometry-only
  closed-form structure and the same caller surface. D3 already works. D4 is a different functional
  form and appears nowhere in this corpus today.
- **The response machinery gets its own module.** The solver stays a general facility in the
  linear-algebra module. The new module owns the physics — the orbital-Hessian operator, the
  right-hand side, the state surface — and sits above integrals and scf. Adding a module changes the
  enforced dependency order, which is why it is recorded here rather than assumed.
- **Harmonic frequencies are analytic, with no numerical fallback.** Asked whether finite
  differences of the analytic gradients were an acceptable interim route, the owner ruled against it:
  the analytic second derivative is the deliverable, not an optimisation of it. The consequence is
  that the phase must carry the whole chain — first-derivative integrals, the coupled-perturbed
  solver, and the second-derivative integrals. A second consequence is that the integral-derivative
  layer is designed for second derivatives from the start rather than extended to them.

**PARKED AT THE HEAD OF PHASE 2 (owner, 2026-09-18): configure what IS configurable,
where it IS possible.** The owner's words: *"I want algorithms for J and K to be fully
configurable when possible, so I could use for example direct(lean) for J and link for
K or any other combination that makes sense"* — refined immediately after: *"we should
not aim into full package (J, K, xc) but instead to allow user to configure things
where it is possible."*

So the goal is **not** a full three-axis matrix over Coulomb, exchange and functional.
A direct/lean J against a linked density-fitted K is the named example, not the target
shape. Today a run selects ONE `BuilderKind` — `direct`, `ri_j_link`, `ri_jk`,
`qfmm`, `gpu`, `gpu_split` — and takes both halves from it.

**What the quote resolves to (added 2026-09-19 — with no deliverable it read as a slogan).**
It resolves to the **Fock build plan** below, and to nothing wider. A caller states J's
algorithm and accuracy, K's algorithm and accuracy, a memory cap, a symmetry setting and a
threading budget. The engine returns a **plan**, or refuses by naming the unsatisfied
constraint. It does **not** resolve to a switch per builder family, and it is not
`BuilderKind` widened into a matrix. The independent choices are J's half and K's half.
The couplings between them become the planner's explicit constraints. Symmetry, memory and
threading are consequences the planner derives rather than axes a user sets (the
engine-capability answer below).

**Acceptance criterion.** The owner's own example is the criterion's subject. A request
naming a **direct/lean J against a linked density-fitted K** runs, and the run record names
the providers actually used, the sharing taken, the symmetry decision, the thread count and
the estimated memory. A request no combination satisfies is REFUSED by naming the
unsatisfied constraint, never silently downgraded. Any substitution happens only inside
a declared equivalence class and is always reported (the same answered record's acceptance
passage). **Stage:** the one named in the engine-capability answer below — one fact, one
home.

**ANSWERED — the engine-capability answer is the record of authority, and it changes the
shape of this item.** Build **a Fock build plan — "a small compiler for one"** — not a set of
switches. The caller states a target
(J algorithm and accuracy, K algorithm and accuracy, a memory cap, a symmetry setting, a
threading budget). The engine returns a **plan** — which provider supplies each half,
whether they share an intermediate, how symmetry is used, how the work is batched, how
many threads, estimated memory — **or refuses by naming the unsatisfied constraint.**
A preference may be expressed. **The contract is a plan, not a bag of switches.**

**Symmetry, memory and threading are NOT peer axes to J and K** — they are
*"consequences of the work description and the resources"*, and exposing them as
independent switches *"will build a matrix over things that are not independent"*. The
planner decides symmetry. The user does not choose it per half.

**The rule that keeps the planner from becoming the matrix it replaced:** expose only
the independent choices, and make every coupling **an explicit constraint in the
planner**. *"If you cannot state the constraint, do not expose the choice."* The named
couplings are in the answered record. The strongest is a **shared shell-quartet pass**,
and the answer names two the analysis had missed — a shared threading team and shared
memory bandwidth.

**Stage.** No stage in this phase owns provider selection, so the planner needs its own:
Stage 10's schema selects a *method*, Stage 12's plan selects `kQfmm` through the
auto-selection cost table, and Stage 13 distributes one existing builder's shell-quartet
batches. None of the three returns a plan. Under this plan's no-renumber rule a stage
added now carries a number above the close, as Stages 16–18 do (the 2026-09-17 addition
block above). The number is claimed at kickoff. Its **threading-budget half shares a
prerequisite with Stage 13**: the resource seam Stage 13's plan found missing at HEAD
(forward references only, in `architecture.md`'s parallelization-strategy notes and
`cpu_topology.hpp`).

**Acceptance criterion.** The named example is the bar, and it is a run-record bar rather
than a capability claim. A run requesting a **direct/lean J against a linked density-fitted
K** completes, and the record states the plan the engine chose — provider per half, whether
an intermediate is shared, how symmetry was used, how the work was batched, the thread
count, the estimated memory — with the executed providers equal to the planned ones. A
request no combination can satisfy is REFUSED by naming the unsatisfied constraint, and no
substitution is silent: *"Do not silently substitute across classes. Do not replace exact J
with RI-J because it fits. That is not a fallback; it is a different calculation"* (the
same answered record's acceptance passage). The planner's own guard is part of the
criterion, not a note on it: every exposed choice carries its coupling as an explicit
constraint — *"if you cannot state the constraint, do not expose the choice"* (the same
record, on stating the constraint).

**Fixture.** The assertions run on **water/STO-3G**, the fixture the integrals module's
class-path pins and `scf/tests/dense_rhf_test.cpp` already use, so both halves are cheap.
There is one run per combination of the two halves the planner accepts, plus one refusal per
constraint it cannot satisfy (a memory cap below every provider's estimate, and a fitted half
requested with no auxiliary basis). The **memory estimate** is checked where the estimate is
the point —
against an observed peak rather than a second model, on the runs the 5000+ basis-function
HF memory audit consumes, whose `--estimates` producer does not exist today
(`docs/phase2/carried-forward-from-post-phase-1.md`).

**Parked ahead of the stage list deliberately** — it changes how later algorithm
comparisons are *expressible*, which is the lean-direct ruling's own point: per half,
not per family.

**PARKED AT THE HEAD OF PHASE 2 (owner, 2026-09-18): symmetry where it is absent, and
threading where it is thin — both on disk as well as in memory.** The owner's reading,
put to the consult as a claim to test, was *"my feeling is that you reject nice symmetry
support on disk and RI too preemptively."* **The answer splits it three ways:**

- **Density-fitted Coulomb and exchange — a REAL GAP.** Density fitting (RI-J for the
  Coulomb half, RI-K for the exchange half) builds the integrals from a fitted auxiliary
  basis instead of computing them exactly. Abelian symmetry reduction is
  *"standard enough in mature codes"* for the fitted three-index tensor, and it pays most
  for high symmetry, large basis sets and large systems. *"It may have been dismissed
  preemptively."*
- **The QFMM far field — dismissing it was REASONABLE.** QFMM is the quantum fast multipole
  method, which builds the far-field Coulomb contribution by grouping distant charge
  distributions into boxes instead of evaluating every pair. Symmetry reduction is not
  standard for it: the far field is
  organised spatially by boxes, not by irreps, and the dominant cost is traversal and
  translations. Reduction applies in principle in a different form, but this was a
  state-of-the-art judgement rather than a refusal to try.
- **The disk-backed rung — NO structural reason it is harder.** The same reduction with
  a different storage layout, and it *reduces* the data stored and read. The difficulty
  is making the I/O pattern efficient. The answer prescribes a symmetry-aware layout:
  unique μν blocks per irrep pair plus auxiliary P blocks.
- **Threading: the disk rungs need a producer-consumer pipeline** — asynchronous I/O with
  double buffering, a bounded queue that respects the commit cap, large sequential
  batches, and sharding across files so parallel reads do not serialise. The naive
  version is *"much worse than serial"* because of seek thrash. **The biggest untouched
  parallelism is ACROSS BATCHES**, then across SCF iterations (pipeline
  density-independent work, overlap J and K when the planner permits), then across
  molecules. SCF here means the self-consistent field loop, which rebuilds the Fock
  matrix from the current density until the density stops changing.

**The density-fitted arm — its stage and its bar (added 2026-09-19).** **Stage.** No stage
in this phase owns the fitted three-index tensor — Stage 12 owns the QFMM subsystem, Stage
13 distributes the direct builder's shell-quartet batches, Stage 16 owns integral
derivatives — so the arm is recorded in **Stage 15's consolidated backlog**, this phase's
backlog for the builder-family questions no stage owns
(`docs/phase2/phase2-stage15-phase2-close-plan.md`). Its work is already DONE
OUTSIDE this phase: the post-phase-1 symmetry plan's aux-orbit expansion increment LANDED
the aux-orbit expansion (the symmetry plan's own increment record), reachable as
`method.ri_orbit_expansion` (schema 26).
**Acceptance criterion.** The landed reading's own three legs, none of them a wall claim.
**The counts** — 900,698 screened cells to 264,280 representatives, **3.41x fewer ERI
blocks**, on c8h18/def2-SVP + def2-universal-jfit (C2h, order 4). **The measured deltas**,
ceiling-pinned rather than byte-compared (an expansion replaces a member's evaluation
instead of dropping an exact zero, so byte identity is not available to it) — max
2.867193e-14 against `EXPECT_LT(..., 1e-13)` (`integrals/tests/ri_orbit_test.cpp:1076`).
**The RI engine suite** is green (11 passed / 1 skipped). The item's own SKIP reading
measured **0** cells and was dropped by owner ruling (2026-09-13) — so this arm closed on
a measurement, not on a deferral.

**The QFMM arm — its stage and its bar.** **Stage.** **Stage 12**, whose plan owns
*whether and when* QFMM is selected and *how tight* its budgets are. The post-phase-1
symmetry plan's dependency-and-boundary section states the seam and forbids either side
from absorbing the other.
**Acceptance criterion.** The arm closes on its recorded negative rather than on a plan
(owner ruling 2026-09-16). The negative has three parts:
- no zero to skip — 0 exactly-zero far-field interactions;
- *"by irrep"* has no referent — `SymmetryReduction` carries signed
  permutations and a group order, no labels or characters;
- the value sits inside the noise — the entire far-field pass family is 0.26%-0.35% of
  `QfmmJBuilder::BuildFock` at kNormal (0.764% at the benchmark floor, 0% at kTight, at
  most 1.52% at kLoose), while the near-field direct builder, which receives no reduction
  today, is the other 99.7%.
The
implementable, UNLANDED reading — displacement orbits on the M2L coefficient tables,
**2.97x** (2.34x at 562 BF) — belongs to a future track. Stage 12 therefore accepts this
arm by NOT spending itself on the far field.

**The disk arm — its stage and its bar.** **Stage.** **Stage 15's consolidated backlog**,
the section that already owns the disk rung's selection policy for exactly this reason.
No stage in this phase owns `storage/`'s disk rung, and the question is phase-level
(`docs/phase2/phase2-stage15-phase2-close-plan.md`). **Acceptance
criterion.** Closed by measurement, not by layout work. The symmetry ceiling of the
chunked `(μν|P)` store is **ZERO in both shapes the arm names** — 0 of 590 wholly-zero aux
function columns, 0 provably-zero canonical cells and 0 provably-zero store entries on the
grid's own fixture (c8h18/def2-SVP at the T0svp preset, the fixture the measurement
campaign runs). The positive control (145 provably-zero cells, but 0 of 71
wholly-zero aux columns) shows the counter is not blind. The zero is structural, killed
by the reduction's mixed-sign shells (26 of 102; 24 of 36)
(the symmetry plan's own ceiling measurement). A future picker-up re-opens it
only by measuring a **non-zero** ceiling first — the rule the aux-orbit expansion increment
was taken by.

**Threading — its stage and its bar.** **Stage.** **Stage 15's consolidated backlog**,
with the disk arm: same phase-level surface, and the two measurements it owes — the
batched/blocked rungs (the 5000+ basis-function HF memory audit) and the
flat-parallelism wall (the intra-kernel parallelism increment) — are already written in
there (`docs/phase2/carried-forward-from-post-phase-1.md`). **Acceptance
criterion.** In counts, on a clean machine: the k = 1-vs-k = 2 wall plus the k = 2
high-water fit-check (the intra-kernel parallelism increment's own bar), with
the per-batch chunked contraction's `k = 1` bit pin absolute and **NO NESTED PARALLELISM**.
The disk rung's own threading is named here as a pipeline and not as a tuning
pass: producer-consumer with asynchronous I/O, double buffering, a bounded queue that
respects the commit cap, large sequential batches, and sharding across files so parallel
reads do not serialise — because the naive version is *"much worse than serial"*.

**Both items are DERIVED FROM THE PLAN, not independent switches** — that dependency is
stated in the answered record and is the reason the three questions were asked in one
consult. Neither is a plan yet. Both start from that record.

**Correction (2026-09-19) — the sentence above is kept as the dated statement it was, and
the three arms are no longer all open.** The density-fitted arm's work LANDED outside this
phase (the arc's aux-shell screening increment). The QFMM and disk arms CLOSED on
measured negatives (the arc's QFMM far-field and disk-backed RI-J increments). So what
remains without a plan is **threading**, whose bar is the Stage 15 measurement pair named
above. The ruling text and the splits are unchanged. This is the measurement status added
to them.

**PARKED AT THE HEAD OF PHASE 2 (owner, 2026-09-13 ruling / 2026-09-14 implementation):
the contraction-side strong form of the Abelian class path — implement it where it is
possible, and not after the close.** The owner's instruction, verbatim: *"No after close,
implement strong form where possible simply"* and *"do not just report issues, solve them in
a good way"* (the strong-form symmetrization lane record). The
commissioned design ruling is the strong-form design answer.
**It is parked here because it has no other home.** `strong-form` has exactly ONE hit under
`docs/`, and that hit is a gate AGAINST the work —
the full-group-labeling track plan: *"Go/no-go gate for any future
strong-form work: measure the petite-list win at the Abelian scope first (A3b's own data)."*
The measurement that gate demands now EXISTS and is citable rather than re-runnable. The
class path's own decomposition on c8h18/def2-SVP (C2h, order 4) gives 2,379,972 ERI blocks
over 8,811,481 screened cells = 0.2701, **3.70x fewer**
(the symmetry plan's own class-path decomposition). What the gate's second half asks —
whether the FULL-GROUP uniqueness multiple is needed on top — is a different question, and
the strong form at the Abelian scope does not claim it.

**What the work is.** The contraction-side half of the petite list (the symmetry-unique
shell quartets, one per symmetry orbit), on the DIRECT/machinery
class path. The density is group-symmetrized BEFORE the build (`SymmetrizeDensity`,
`D_sym(μ,ν) = (1/|G|) Σ_g s_μ(g) s_ν(g) D(gμ, gν)` — the signs are part of the condition,
not a convention). Each orbit representative block is contracted ONCE into a Fock-shaped
skeleton. Every screened member then receives the group image of that single contribution
with the **two-index** sign product (`F(g a, g b) += s_a(g) s_b(g) S(a,b)`), keyed by SHELL
PAIR so a coincident arrangement — a diagonal pair, a self-role-swapped or a fully
degenerate quartet — scatters once rather than once per coincident slot pair. **The
accumulation is reduced, not only the integral evaluation**, and that is the whole content
of the change. Its scope test is the lane's own family verdict: the strong form is available
iff every index of the contracted composite index transforms under the group, so **DIRECT
and LEAN DIRECT are in scope and RI-J / RI-K / QFMM / DISK are not** — the aux, octree-box
and fixed disk-chunk indices are not carried by the group.

**Acceptance criterion.** Landing this work means all five of these, together:
- **the strong form's own pins green** — `DirectJkFockBuilderTest.WaterC2vClassPathMatchesPlain`
  (`integrals/tests/fock_build_test.cpp:783`) at its 1e-12 gate, and the reduction COUNTED,
  orbit blocks against member blocks through the chunk partials;
- **the pin the work itself exposed green again** —
  `DirectJkFockBuilderTest.LiveClassTableBytesAgainstTheNeverUnderCeiling`
  (`integrals/tests/fock_build_test.cpp:2434`), which is the one that says whether the
  symmetrized density's screening is covered. On a 24-water cluster in STO-3G (168 functions,
  24 x 7) under an order-2 mirror reduction (`MakeClusterMirrorReduction`, `:2350-2377`) the
  engaged leg differs from the plain build on the same symmetrized density by **5.5e-9**
  against that pin's 1e-12 gate, because the class-table orbit membership does not cover every
  screened quartet. That is the first sign, and it is small: 119 member blocks distributed
  for 120 screened quartets on the H2O/STO-3G C2v fixture, where that quartet contributes zero;
- **the anchored case returns** — H2O/STO-3G with an explicit `direct` request gives total
  `-74.9629282707982` against the anchor `-74.962928270826`, and the `-74.962928246436` that
  `scf/tests/dense_rhf_test.cpp:8` carries sits inside that file's 1e-5 pin (`:10`);
- **the enforcement contract's disclosure reaches the RUN RECORD**
  (`densitySymmetrizedByGroupOrder`) — the lane's in-API documentation exists, but its JSON
  half was outside that lane's file scope and is still open;
- **the footprint boundary holds.** The work adds **two** O(N²) matrices on top of the
  owner's five — the symmetrized density and the skeleton. That is inside the two-or-three
  the ruling allows, and there is no pair-like or per-quartet structure.

**One candidate was tried and REVERTED as a no-op, recorded so it is not retried:**
canonicalizing the screened quartet keys in `BuildClassRepTasks` — the Schwarz neighbor list
is already triangular (ket <= bra, `integrals/src/internal/fock_screen.hpp:351`, `:554`).

**Provenance of the preserved patch.** `docs/phase2/attachments/strong-form-strongblock-WIP.patch`
— a `git diff` over exactly that lane's paths, taken BEFORE the working tree was restored and
verified to apply cleanly against the restored tree: **77,461 bytes, 1,279 lines, 8 files,
+785/-70**, tracked in the repository. **Moved here on 2026-09-19**, out of the lane-status
folder: the paragraph three below forbids
leaving this work in a lane record, and the artifact was the last piece of it still living
there — the substance had a home here, the 1,279 lines did not. **It is also deliberately
UNCAPPED, and must stay so:** the process-budget checker caps only the paths it names,
and this one was never capped in either location — the lane-record rule requires both a
lane-status path prefix and a `.md` suffix, so a `.patch` never reached it and the move
changed nothing about its boundedness. That is the right disposition regardless: a 1,279-line
`git diff` is a frozen artifact rather than prose, and any line cap on it could only be met by
trimming the patch, which is the outcome this parking exists to forbid. A lane that wants the
directory bounded needs a check on `docs/phase2/attachments/` as a whole, not a `DOC_BUDGETS`
entry for this file. The eight
files: `docs/architecture.md`,
`docs/phase2/steps_summary.md`, `integrals/include/qcx/integrals/fock_build.hpp`,
`integrals/include/qcx/integrals/symmetry_reduction.hpp`, `integrals/src/fock_build.cpp`,
`integrals/src/symmetry_reduction.cpp`, `integrals/tests/fock_build_test.cpp`,
`integrals/tests/footprint_test.cpp`. **None of it is in the tree:** `docs/` carries zero
mentions of `SymmetrizeDensity`, and none of the patch's symbols (`SymmetrizeDensity`,
`DistributeSkeletonBlock`, `classSkeletonBlockCount`,
`ClassPathStrongFormCountsTheReduction`) matches anywhere under `integrals/` at HEAD — so
this is 1,279 lines that exist only in the patch. **The patch is not lane-local either:**
`integrals/tests/footprint_test.cpp` also carries another lane's hunks in the
`ClassTableAdmissionGateDisengagesWhenTheTableCannotFit` test (the patch's `@@ -824`,
`@@ -859` and `@@ -934` hunks), so applying it hands that lane's work back with this one's.

**Stage.** No stage in this phase owns `integrals`' Abelian class path. Stage 12 owns the
QFMM subsystem, and Stage 13 distributes `DirectJkFockBuilder`'s screened candidate list
with a plan that assumes **unchanged contraction code** (the Stage 13 section above, "In
scope"). Stage 16 owns integral derivatives. The post-phase-1 symmetry plan explicitly
excludes *"Any change to the Abelian reduction's own mathematics"*, so the arc is not its
carrier either.
The strong form therefore needs its own stage, carrying a number above the close under this
plan's no-renumber rule (the Stages 16–18 precedent above), claimed at kickoff. Its first
action is a BUILD and not a design: `git apply` the patch and relink. A sibling lane's
untracked stub records `qcx-integrals.lib` failing to link on `SymmetrizeDensity` during its
window (the stub's own note), while the patch places the
definition OUTSIDE the anonymous namespace (that patch, the `integrals/src/symmetry_reduction.cpp`
hunk at `@@ -388,6 +388,51 @@`). So the stub's diagnosis and the patch disagree, and only a
build settles which one the tree needs.

**LANDED, or EXPLICITLY DISCARDED — never left as a patch beside a lane record.** This is
the requirement this parking exists to state. A lane record is **not a plan home**: a plan
recorded only in a lane record does not survive. It is invisible to every reader
who searches `docs/`, it is covered by no doc sweep, and it sits among the lane files that
are meant to be transient. This work must therefore end in one of exactly two states, and a
lane picking it up must say which. Either the patch **lands**, with the class-table coverage
gap closed and the five acceptance items above satisfied, or it is **discarded**, with the
reason recorded — and then the reason, not the patch, is what remains. Leaving 1,279 lines
of +785/-70 work in a lane record is the state this paragraph exists to forbid. **Half of that
is now repaired rather than restated:** the artifact itself moved out of the lane-status folder
on 2026-09-19 and sits beside this plan (`docs/phase2/attachments/`, see the provenance
paragraph above), so the 1,279 lines are findable by anyone who searches `docs/`. What is
still owed is the decision — LANDED or DISCARDED — which only the stage that claims this
work can make.

**Status:** coding-agent-executable plans are COMPLETE for the whole phase — Stage 9
(`docs/phase2/phase2-stage9-dft-xc-foundation-plan.md`), Stage 10
(`docs/phase2/phase2-stage10-rks-uks-integration-plan.md`), and Stages 11–15 (landed
2026-08-30: `phase2-stage11-gpu-dft-compute-plan.md`,
`phase2-stage12-qfmm-validation-plan.md`, `phase2-stage13-mpi-distributed-fock-plan.md`,
`phase2-stage14-dft-validation-plan.md`, `phase2-stage15-phase2-close-plan.md`).
**Renumbering (2026-08-30, applied at plan placement per the stage-12 plan's
header):** the old Stage 12 (non-CUDA backend) is dropped by the GPU-seam retirement. The
remaining stages shift down — QFMM completion 13→12, MPI-distributed Fock 14→13, DFT
validation 15→14 — and a new Stage 15 (Phase 2 close) was added to absorb the
planning backlog. Section headers below carry the NEW numbers. The drop note under
Stage 12 records the old occupant.
**Renumbering (2026-09-12, the symmetry-parity round trip — reversed the same day):**
for a few hours this plan carried a NEW Stage 15 (symmetry parity across the builder
families) inserted before the close, and the close shifted 15 → 16, carrying sub-stages
16.1-16.5. **The owner then
promoted that work OUT of Phase 2** — its conditional was met by measurement (3.70x
fewer ERI blocks on the grid's own fixture) — into the post-phase-1 arc as a
top-priority item (the symmetry plan, reached through the staged post-Phase-1 plan's
symmetry-parity entry). So: the symmetry section this
document briefly carried is REMOVED, the close reverted to Stage 15
(`phase2-stage15-phase2-close-plan.md`, sub-stages back to 15.1-15.5), and this phase's
stage list is again the 2026-08-30 one. The 2026-08-30 note above is the historical
record of the *earlier* renumbering and its text is unchanged.
**Re-shape (2026-09-08, the excgrid re-shape):** Stage 9 is re-shaped to the in-tree
standalone `excgrid/` repo (grid + XC unified + D3; the full functional coverage list;
boys-style conventions) — the Stage-9 outline below and the stage-9 plan's re-shape
amendment carry the governing text; the stale "wrap Libxc" wording is fixed throughout this
document.
**Stages ADDED (2026-09-17, owner-ruled): 16, 17 and 18** — derivative integral
infrastructure, the DFT derivative layer (grid + functional derivatives), and CPHF/CPKS
orbital response. **Finding:** an external architecture review found Phase 3 carrying
gradients for HF/DFT/MP2 in the same phase as RI-MP2/Laplace/SOS, local-correlation
infrastructure, coupled cluster and the symmetry/sparsity-blocked tensor work — its verdict,
*"That is not a small add-on to an RI-MP2 phase. It is a phase of its own"* — while Phase 6's
geometry, transition-state and vibration stages need the same machinery and so waited on
gradients that arrive later. **That inversion is the one this addition fixes.** **Ruling:**
the infrastructure goes into Phase 2 as stages, **not** into a new phase (Phase 2 is open, its
Stage 13 is what the newly-ruled Phase 5 depends on, and Stages 11–15 have no work started).
**No existing stage is renumbered:** 16/17/18 carry numbers above the close's, and the
**execution sequence is stated in the sequencing notes at the end of this document** —
**Stage 19 → Stages 9–14 → 16 → 17 → 18 → Stage 15 (close)**. A later renumber that makes them
15/16/17 and moves the close to 18 is an owner option, recorded there, not taken here.
**Precedent, staged the same day:** `docs/phase4/phase4-master-plan.md`'s added Stage 8 is the
same shape and says it plainly — *"Stage 8 is a prerequisite, and its number is not its order"*
— so a stage whose number sits above its position is this plan set's established pattern, not
an improvisation here.
**Stages ADDED (2026-09-19, owner-ruled): 19** — the post-phase-1 close's unfinished items, re-homed
by the owner's ruling *"every close row not at DONE is re-homed to a NEW Phase 2 stage, and that
stage becomes the first thing Phase 2 does."* **Its position differs from 16/17/18's in one way only:
it is not merely out of number order, it is FIRST** — written into the authoritative order in the
sequencing notes ahead of Stage 9. **The same precedent carries it:** Phase 4's added Stage 8,
*"Stage 8 is a prerequisite, and its number is not its order"*. **No existing stage is renumbered** —
19 carries a number above the close's. **Its plan is a STAGING RECORD** like Stage 16/17/18's — scope,
re-homed donors marked and never deleted, unblocks, first action, order of magnitude — and the same
out-of-folder follow-ups are owed for it: the phase status summary gains one entry (it was
rendered by a generator and byte-parity checked against it, so the generator was edited and
never the summary, until that generator and its check both left the tree) and the
after-Phase-1 plan's start-condition table gains one.
**Stage ADDED (2026-09-22): 20** — **a symmetry-adapted angular grid for the exchange-correlation
quadrature.** Added under the same no-renumber rule as 16/17/18/19, with no existing stage
renumbered. **Its plan is a STAGING RECORD**:
`docs/phase2/phase2-stage20-symmetry-adapted-grid-plan.md`, written from an external review of the
symmetry surface, and **that file is authoritative for the stage's scope, its blocks, its
dependencies and its decision state — nothing here restates them.** *(Its length is deliberately not
cited: it is being written while this registration is made, and a line count would be stale on
arrival.)*
**Its decision state at this registration:** the stage's own *Decisions taken* section records
**one call taken — TD1, the wedge orbits out under the detected full group rather than the Abelian
computational group — with D2–D5 still open**, and states that the first two blocks and the
measurement block 0 owes are unaffected by D2–D5 and can start. Its own proposed position, quoted
from its header: **after Stage 19 and after Stage 9, and before Stage 17**; see the sequencing notes
for what that position turns on. **It is registered here because a stage that exists in a file and in
no stage list is the drift this section exists to prevent**, not because its position has been
ruled.
**Their plans are STAGING RECORDS, not the coding-agent-executable plans the paragraph above
describes:** each carries its scope, its re-homed donors, its unblocks list, its first action
and an order of magnitude. The executing lane writes the detailed plan at kickoff, per the
Stages 9–14 pattern. **What is owed outside this folder** (named, not fixed here — those files
are other owners'): the phase-status summary's Phase 2 rows gain the three entries
(`docs/phase2/steps_summary.md` was rendered by a generator and byte-parity checked against
it, so the generator was edited and never the summary, until both tools left the tree — the
additive-SCF-seam precedent in that summary's own history defers exactly this way) and the
after-Phase-1 plan's start-condition table (its Stage 15 entry is the one) gains entries for
16–18.
**Discharged in part, 2026-09-22:** the three 16–18 entries are in `steps_summary.md`, and **two
entries it had never carried were added with them** — **Stage 19**, which runs first and had no row
in that summary, and **Stage 20**. The after-Phase-1 plan's start-condition table is another
folder's and is still owed.
**Source:** an agent-drafted phase 2 DFT master plan (2026-08-29), landed
under the per-phase folder regime together with the stage-9 plan. The stage 11–15
plans came from agent-drafted drafts of the same kind (2026-08-30), reconciled against
local main as it stood at placement.
**Scope of scope:** the Phase 2 line in `docs/architecture.md`'s phased roadmap,
cross-referenced against its module-decomposition section (the module map — the DFT
functional/grid library is the standalone `excgrid/` repo at
`external/excgrid`, OUTSIDE the module DAG, per the excgrid re-shape), its
`scf` + excgrid design notes (the
`FockBuilder<Derived>` CRTP driver already names the hooks DFT will take, and the repo
supplies the functionals + grids), and its grid-infrastructure and reduced-scaling notes.
**Prerequisite:** Phase 1 close (all of Stages 0–8 done, per
that phase's own closing checklist) plus whatever of the Phase-1
hardening plan (see the naming note below)
is judged load-bearing enough to land first. That's a sequencing call for whoever opens this
phase, not settled here.

**Naming note (resolved by the folder regime):** the old root-level plan-of-plans file
is now the Phase-1 hardening plan-of-plans — titled "Phase 1 → Hardening:
Plan of Plans", it explicitly scopes DFT/Phase 2 *out*. Its name is historical. This
document, the real Phase 2 master, lives under `docs/phase2/`, and the two no longer
collide.

**Repos note:** decision records cited in stage work are claimed at kickoff per the repo
protocol. The Stage 12 that existed before the GPU-seam retirement is dropped by that
record (2026-08-29) and the renumbering above reflects it. The stage-9 plan's
density-assembly step carries the grid-budget-slot re-scope (2026-08-30).

Stage numbers continue Phase 1's Stage 0–8 sequence (Stage 9 onward). Each stage below
states **what's inside** and **what's explicitly deferred to a later stage or phase** —
no implementation approach, algorithm choice, or API shape is decided here.

---

## Stage 9 — the `excgrid` foundation repo: grids + XC functionals + D3 dispersion

**Home:** the standalone repo `excgrid/` — in-tree at the monorepo root when the user
ruling placed it 2026-09-08 (the excgrid re-shape), pinned as the submodule `external/excgrid`
by the change that landed the pin (2026-09-17). It is publish-ready (own CMake/tests/docs/CI, zero qcx-module
dependencies, only third-party/vendored deps), with NO public repo yet. The later cut to
`myamlak/excgrid` must be trivial. It is not a qcx DAG module:
`tools/check_dag.py` is untouched (boys precedent). Detailed plan:
`docs/phase2/phase2-stage9-dft-xc-foundation-plan.md` (re-shaped 2026-09-08 — its re-shape
amendment is the governing text).

**In scope:**
- Molecular block-grid construction (repo-side): Murray-Handy-Laming radial
  quadrature, Lebedev angular quadrature, Becke/SSF fuzzy-cell partitioning (the standard
  scheme that shares each grid point between the atoms it lies near rather than handing it to
  one of them), block
  trimming + spatial re-batching — over the repo's own minimal geometry types.
- XC functional kernels: niedoida-style Yacas symbolic codegen (the excgrid re-shape), the
  full functional coverage list (LDA/GGA/hybrids — the maximal-coverage ruling), order-1
  output (energy density + first derivatives) — not Libxc wrapping.
- D3 dispersion, repo-side (user override) — geometry-only closed forms, energy +
  coordinate gradients.
- The frozen kernel-API contract with qcx (grid blocks out, per-block density in,
  exc/Vxc out) — written before either side codes (seam-freeze).

**Explicitly deferred:** any SCF-loop integration (Stage 10); GPU-resident grid
evaluation (Stage 11); meta-GGA / range-separated / double-hybrid functionals (their
own future increments, unchanged); the correlation-side double-hybrid contribution
(Phase 3). The qcx-side halves — the density-assembly step and the grid-loop Vxc assembly —
land in `grid/`, which is where the grid-budget re-scope placed them, after the lean
program's fire clears.

**Exit shape:** `excgrid` is a standalone, independently testable library producing
block grids, per-point Exc/Vxc, and D3 dispersion — validated against pylibxc/pyscf
reference values (Python-side, never linked); qcx consumes it through the frozen
contract, via the pinned-submodule pattern after the cut.

---

## Stage 10 — RKS / UKS / ROKS integration into the SCF driver

**Modules:** `scf` (consuming `excgrid`).

**In scope:**
- Wiring Stage 9's Exc/Vxc into the existing `FockBuilder<Derived>` CRTP driver
  alongside the J/K terms — the driver's own design notes, `architecture.md`'s
  `scf` + excgrid section, already name this as the intended landing point.
- RKS (closed-shell Kohn-Sham) and UKS (open-shell Kohn-Sham) as first-class methods.
  ROKS (restricted open-shell Kohn-Sham) is a second,
  narrower variant.
- Hybrid and range-separated exact-exchange fractions routed through the *existing*
  J/K Fock-builder paths (direct, RI-J, LinK — all already production for HF), not a
  new exchange code path.
- Functional selection exposed through the `io`/`driver` input schema (extending the
  existing TOML run schema from Phase 1's Stage 5).
- DIIS/ADIIS convergence behavior re-validated against DFT's different numerical
  profile (grid-related energy/gradient noise that HF doesn't have).
- The double-hybrid and range-separated **seam** into `correlation` (the "acyclic
  interface header" `architecture.md`'s `scf` + excgrid section names) is defined
  here. The correlation-side math behind that seam is Phase 3's, not this stage's.

**Explicitly deferred:** GPU execution of any of the above (Stage 11); MPI
distribution (Stage 13); the correlation math behind the double-hybrid seam (Phase 3).

**Exit shape:** a `qcx run` with `method = "RKS"`/`"UKS"` (or similar) produces a
converged DFT energy on CPU, through the same driver/schema path HF already uses.

---

## Stage 11 — GPU DFT compute path

**Modules:** `excgrid`, `scf`, `backend` (CUDA).

**Plan:** `docs/phase2/phase2-stage11-gpu-dft-compute-plan.md` (complete, 2026-08-30)
— its prerequisite section sharpens the "no CPU round-trip" framing (the real target is no
*additional* round-trip beyond the one the host-side `FockBuilderFn` seam already
imposes) and its decisions section removes the GPU-QFMM half of this stage entirely (see
below).

**In scope:**
- GPU-resident grid evaluation: density assembly, functional evaluation, and Vxc
  accumulation on-device, so a full RKS/UKS SCF iteration doesn't round-trip through
  the CPU for the XC term the way Stage 10's CPU path does. The device-side
  evaluator is a CUDA port of the landed `grid` tiered evaluator
  (`AoEvaluator::EvaluateDerivatives`) — the detailed plan's device-evaluator
  decision.
- Extending Stage 4's existing `GpuJkFockBuilder` pipeline (already production for
  HF) to include the XC contribution in the same device-resident Fock assembly.
- ~~GPU QFMM tree traversal~~ — `architecture.md`'s Phase 2 line names this
  explicitly, but the detailed plan REMOVES it from this stage: no QFMM CUDA
  port exists to extend, so the deferral target is Stage 12's already-production CPU
  tree (Stage 12's plan corrects the reasoning — the tree layout is finalized, and
  only the CUDA port is missing). GPU QFMM is a future increment on Stage 12's tree,
  not this stage's job.

**Explicitly deferred:** the non-CUDA backend (see the drop note under Stage 12);
QFMM's own algorithmic completion (Stage 12).

**Exit shape:** an RKS/UKS SCF run on GPU hardware with no additional CPU round-trip
for the XC term, on the CUDA backend specifically.

---

## Stage 12 — QFMM completion: full linear scaling (renumbered from Stage 13)

**Modules:** `integrals` (QFMM subsystem).

**Plan:** `docs/phase2/phase2-stage12-qfmm-validation-plan.md` (complete, 2026-08-30)
— the detailed plan re-scopes this stage to its measured gaps. There is no new QFMM
algorithmic work: the tree, translation operators, and composed Coulomb builder are
already production (the octree, the verified translation operators, the accuracy presets
and the measured crossover heuristic), and already schema-selectable as `kQfmm`. The actual
work is benchmark-backed replacement of the crossover heuristic's unmeasured placeholder and
the accuracy presets' single-fixture budgets. It runs through the comparative-benchmarking
track's landed harness (runners, case manifests,
orchestrator and report, crossover benchmark, landed 2026-08-29), extended with a
spatial-extent fixture axis.

**In scope:**
- The measured crossover-vs-RI-J decision rule (replacing
  `kQfmmCrossoverBasisFunctionCount`'s placeholder 500 with a measured value or a
  justified small mechanism extension), feeding the `qfmm` entry of the auto-selection cost table
  — the entry whose builder selection and reporting in `resources_resolved` is
  a recorded decision.
- Re-validation (or tightening) of the accuracy presets' error budgets against genuinely
  far-field-alive fixtures at scale — the preset record's own flagged gap.
- The remaining production-readiness increments the Phase-1 QFMM production track
  plan scopes beyond measurement (the
  RIJCOSX-style composed HF, UHF acceptance, ladder recalibration) stay with that
  track — this stage's plan and that track overlap on the measurement slice. The
  formal reconciliation is Stage 15's QFMM-benchmark reconciliation item.
- Feeds **this stage's own** GPU QFMM traversal work — a future increment on this
  stage's tree (corrected 2026-09-13: this bullet used to say "Feeds Stage 11's",
  which the Stage 11 section above already contradicts). The CPU
  tree/expansion machinery exists in a production, GPU-traversable shape today (per the
  detailed plan's prerequisite section). Only the CUDA port is missing.

**Explicitly deferred:** GPU traversal itself (a future increment on this stage's own
tree — the Stage 11 plan split it off and the bullet above records where it
went); MPI distribution of QFMM work (Stage 13).

**Exit shape:** QFMM is a genuine alternative Fock-build path selectable — **explicit
opt-in only** (the direct-default flip, a recorded decision, retired the auto-selection this
sentence used to describe) — alongside RI-J/LinK/direct, at production correctness and
measured near-linear scaling on large systems.

---

### Dropped stage (formerly Stage 12): non-CUDA backend — the GPU-seam retirement, 2026-08-29

**Original scope (superseded):** a second GPU backend (SYCL/OpenCL) built against
the device-abstraction pattern, "in parallel" with the CUDA DFT work per the
architecture text written before the retirement.

**Drop:** the SYCL stub and the OpenCL/VexCL fallback layer were **retired** as
zero-consumer speculative surface (the GPU-seam retirement, 2026-08-29,
the three commits that removed the SYCL stub, the OpenCL/VexCL layer and the WSL install
it left behind) —
a non-CUDA backend is a trigger decision, not an open option. It now amounts to the
trigger-gated portability stage in `docs/architecture.md`'s phased roadmap:

- **Trigger — AMD deployment (LUMI/Frontier-class):** HIP dual-source (hipify of the
  `.cu` TUs; rocBLAS behind the linalg batched-GEMM seam).
- **Trigger — Intel GPU deployment:** SYCL re-evaluation (the AdaptiveCpp WSL
  procedure the backend-module record carries is recorded).
- OpenCL returns only as VexCL under the amgcl GPU backend for large sparse response
  solves. GPU AMG = amgcl+VexCL, GPU LOBPCG = Ginklo, device BLAS = the vendor-BLAS seam
  extended (cuBLAS today, oneMKL/rocBLAS later).
- Every added backend multiplies the certified mixed-precision matrix — no port
  without a per-backend re-certification plan.

**Exit shape:** no scheduled work — the trigger decision point only. The slot was
renumbered (13→12, 14→13, 15→14, plus the new Stage 15) at plan placement,
2026-08-30.

---

## Stage 13 — MPI-distributed Fock build (renumbered from Stage 14)

**Modules:** `scf`, `integrals`, `backend`.

**Plan:** `docs/phase2/phase2-stage13-mpi-distributed-fock-plan.md` (complete,
2026-08-30) — its prerequisite section found that the `ExecutionContext` seam the outline below
assumed does not exist yet (only forward references in `architecture.md`'s
parallelization-strategy notes and `cpu_topology.hpp`). Its decisions scope the minimal
first cut (an MPI-communicator owner, nothing more), follow the Phase-0
dependency-resolution record's Boost.MPI intent, and land static dispatch
first with dynamic/work-stealing deferred — niedoida's own `#ifndef _WIN32`
exclusion of its dynamic dispatcher is the cited sequencing driver.

**Deferral status, recorded 2026-10-19.** The stage plan's own header carries
`**DEFERRED (user ruling 2026-09-08)**` — the stage waits until the DFT core (stages 9–10) and
the linear-scaling DFT architecture consult's measurement set land. This section still reads as
unscheduled-but-open; for scheduling, the header wins. The inconsistency is also the close plan's
master-plan-reconciliation item (see the finding under the Phase 6 prerequisites), and PR4 plan
decision 3 asks the owner to confirm the deferral stands. No side is chosen here.

**In scope:**
- Distributed-memory parallelization layered on top of the existing
  OpenMP/CUDA intra-node model (a genuinely new scaling axis this project hasn't
  touched — everything through Phase 1 is single-node).
- What specifically gets distributed — shell-quartet batches, RI tensor blocks,
  Fock-matrix assembly, XC grid batches, or some combination — was an open design
  question here. The detailed plan decides it: shell-quartet batches over
  `DirectJkFockBuilder`'s existing screened candidate list, unchanged contraction
  code, MPI reduction for the partial Fock matrices (that plan's decisions section).

**Explicitly deferred:** distributing anything beyond the Fock build itself (later
phases' correlation/response modules will have their own distribution needs, per
`architecture.md`'s note on amgcl-backed sparse solvers for large response
systems); dynamic/work-stealing dispatch (its own gated increment); RI-J/QFMM
distribution.

**Exit shape:** a Fock build (HF or DFT) that scales across multiple nodes, with a
stated (not necessarily optimal) data-distribution strategy.

---

## Stage 14 — DFT validation & benchmarking (renumbered from Stage 15)

**Modules:** none new — extends the Phase-1 hardening plan's Track D pattern.

**Plan:** `docs/phase2/phase2-stage14-dft-validation-plan.md` (complete, 2026-08-30) —
extends the comparative-benchmarking track's LANDED harness (landed 2026-08-29) to RKS/UKS;
pyscf as
primary whole-SCF reference; functional × molecule sweep over the functional coverage list
Stage 9 defines;
grid-integration error measured against the budget line the grid-term budget slot defines.

**In scope:**
- Correctness validation of RKS/UKS energies and Vxc matrices, following Phase 1's
  established provenance-chain pattern (mpmath/pyscf pins; psi4 as the reference
  chosen after the CCCBDB validation track was dropped in Phase 1).
- A validation channel Phase 1 didn't need: cross-checking the functional
  evaluation itself against pylibxc/pyscf (Libxc's Python-side reference — never
  linked into any CMake tree, per the excgrid re-shape), separate from a full-SCF
  cross-check against a reference package.
- Grid-integration error is a distinct numerical error source DFT introduces that HF
  never had. It is reported as its own budget line — the line itself is defined by the
  grid-term budget slot in the accuracy preset, which carries the per-preset provisional
  accuracy target, and this stage measures against it. It is not folded
  into the same error accounting Phase 1 used for basis-set/algorithmic error.

**Explicitly deferred:** performance benchmarking of the DFT path vs. reference
packages — that's a natural extension of the Phase-1 hardening plan's
comparative-benchmarking track, and
whether it's folded into this stage or kept as its own track is a sequencing call for
whoever opens this phase.

---

## Added stages — Stage 16, Stage 17, Stage 18 (2026-09-17): derivative and response infrastructure

**⚠ Sequence: these three execute BEFORE Stage 15 (the close), although they carry higher
numbers.** The numbers follow the owner's no-renumber rule for this addition — every existing
stage keeps its number, so nothing that cites "Stage 13" today becomes wrong. The authoritative
order is in the sequencing notes at the end of this document. The alternative (renumber these
15/16/17 and move the close to 18) is recorded there as an owner option.

**What has landed since the first pull request (added 2026-09-22).** The first Phase 2 pull request
is **MERGED**: it is the single **squash** commit **`217ecbd4`** on `origin/main`, whose parent is
`55b9a825` (the `v0.1.0` tag). It is a squash, so `git merge-base --is-ancestor` answers "not
merged" for the branch that carried it (`myamlak/phase2-pr1`) — **that is an artefact of the squash
and not evidence of anything unmerged.** It closed the functional contract, the grid's derivatives,
the one-electron and ERI derivative tier, the response solver, the harmonic interface, D4 and the
memory measurements; `PR1_plan.md` carries the lane-by-lane record. Since it, nine further commits
are on the working branch — **and none of the nine is on `origin/main` yet**, so each row below is a
branch state and not a merged one. The three status blocks below carry them:

| Commit | What it landed |
|---|---|
| `723e6dc7` | `properties.xc_gradient` — the input key the exchange-correlation gradient had none of |
| `52bd5aca` | The Kohn-Sham composition assembling that gradient when a run asks for it |
| `5a78302d` | The Kohn-Sham lane exercised from an input file on disk |
| `145c4402`, `06cbdf7b` | The XC gradient recorded in the molecule's canonical atom order, and its documentation corrected to match |
| `ab4bde7c` | The RI Coulomb energy differentiated **through its fitting coefficients** — a change of route for the three-centre item Stage 16 left open, and it also closes Stage 16's pair-bound item |
| `0778c692`, `1e9e4fee` | Two measurements on the Boys argument, in `benchmarks/` only — no stage in this phase owns them |

**Why they are here rather than in Phase 3.** Phase 3's own record already points this way:
its master plan's deferral list says "DFT gradients (XC kernel — **Phase 2**) … Phase 4/6", and
its Stage 3.5's upstream list names "`integrals` module: integral derivatives (**must be
added**)" and "`linalg` module: CPHF solver infrastructure" — two items with no
owning stage anywhere in the plan set. Phase 4 defers "Analytic 2e integral derivatives … to
Phase 5 or later" while its own Stage 4.2 needs them for the nuclear-displacement
perturbation. Phase 2 is the home because it is the open phase whose DFT core (Stages 9/10)
these stages consume and whose Stages 11–15 have no work started.

**Phase title.** It is unchanged. "DFT + GPU Integrals + QFMM Completion" no longer describes
the phase's full contents, and a retitle ripples to `docs/architecture.md`'s phased roadmap,
the after-Phase-1 plan, the generator and the Phase 3/4 cross-references — so it is named here
as an owner option rather than taken.

**Position in the module DAG.** Stage 16 lands in `integrals` (no DAG change). Stage 17 spans
`external/excgrid` (outside the DAG) and `grid`/`scf` (no DAG change). Stage 18's module is an
open kickoff decision — see its section. A new `response` module would be a DAG-edge change
requiring `tools/check_dag.py` and an update to `architecture.md`'s module map and its
current-state section, which is a decision record at kickoff, not a decision taken here.

### Re-homed donors (marked in their own phases, never deleted)

| Donor phase | Donor stage / section | What moves | Now owned by |
|---|---|---|---|
| Phase 3 | Stage 3.5's integral-derivatives task ("Priority: Blocking") | the whole task | **Stage 16** |
| Phase 3 | Stage 3.5's CPHF-solver task ("Priority: Blocking") | the solver | **Stage 18** |
| Phase 3 | Stage 3.1's downstream note: "3.5 … uses CPHF solver foundations" | same, seen from 3.1 | **Stage 18** |
| Phase 3 | the master plan's deferral list, "DFT gradients (XC kernel — Phase 2)" | the DFT derivative layer | **Stage 17** |
| Phase 4 | Stage 4.2's CPHF assembly, solver bands and CPKS kernel form | the solver core | **Stage 18** (Stage 4.2 keeps dynamic response, the `[response]` block, property output) |
| Phase 4 | the master plan's "Deferred beyond Phase 4": "Analytic 2e integral derivatives" | the derivative path | **Stage 16** |
| Phase 6 | Stage 6.2 `ScfGradient` / `DftGradient` | ownership of the HF/DFT gradient **implementation stays in Phase 6**; it becomes a consumer | Stage 16+17+18 |

Each donor file carries its own dated RE-HOMED mark. **None of them is deleted**, so the record
that the work was ever planned there survives.

---

## Stage 16 — Derivative integral infrastructure

**Status 2026-09-21, corrected 2026-10-19: partly landed.** The one-electron derivative tier and
the four-index ERI derivative path are built and verified (3.294e-12 first order, 4.889e-10 second,
against the stage's own 1e-7); the pair-bound producer the two-electron screen multiplies is closed
at `ab4bde7c` (row below); and the S/T/V and ERI derivative entry points are public on the working
branch (row below). **Open:** the three-centre resolution-of-identity derivative path and the
second-derivative increment the stage plan's 2026-09-20 amendment puts in scope.

**What remains, row for row, 2026-09-22 — one closed, one partly closed by a change of route.**

| Item | Standing | Evidence |
|---|---|---|
| The one-electron derivative tier (S/T/V, orders 1 and 2) | **Landed** | `integrals/src/internal/md_derivative.hpp`; `integrals/tests/md_derivative_test.cpp` at 1e-8 |
| The four-index ERI derivative path | **Landed** | `integrals/src/internal/md_eri_derivative.hpp`; `integrals/tests/two_electron_derivative_test.cpp` at 1e-7 |
| Derivative-aware screening, pair and quartet levels | **Landed** | `integrals/include/qcx/integrals/screening.hpp`; `screening_derivative_test.cpp`, `screening_quartet_derivative_test.cpp` |
| **The pair-bound producer** the screen multiplies | **CLOSED** (`ab4bde7c`) | `ComputeTwoElectronPairBounds` in the same header; `integrals/tests/screening_pair_bounds_test.cpp` |
| **The three-centre RI integral derivative** `(μν\|P)` | **Not started, and the route changed** | No three-centre derivative tier exists: `integrals/include/qcx/integrals/ri_gradient.hpp` says so in its own text, and `ab4bde7c` reaches the RI Coulomb gradient by differentiating the **fitting coefficients** through the existing two-electron tier (an auxiliary shell paired with a phantom `s` function) instead |
| **The public `integrals` derivative surface** | **Partly landed on the working branch** (corrected 2026-10-19) | Public now: `screening.hpp` (the screening), `ri_gradient.hpp` (the RI Coulomb derivative entry, orders 1 and 2), `one_electron.hpp` (the S/T/V derivative surface, `ComputeOneElectronGradient`, and `ComputeOneElectronFockDerivative`) and `two_electron.hpp` (`ComputeEriGradient` and `ComputeTwoElectronFockDerivative`). What stays open is the three-centre `(μν\|P)` derivative tier above, not the S/T/V and ERI entry points |

**The route change is a plan amendment, not a shortcut.** Differentiating the fitting coefficients
is what the settled-by-consult route in `steps_summary.md` already names; what it means for this
stage's scope line above is that **the 3-center integral `(μν|P)`'s own derivative may never need to
exist as a public object**, and the exit shape's "RI at 1e-7" is being met through the energy
gradient rather than through the integral. An owner call on whether the scope line should be
rewritten to say so is owed, and is not taken here.

**Modules:** `integrals`.

**Plan:** `docs/phase2/phase2-stage16-derivative-integrals-plan.md` — a **staging record**
(scope, unblocks, donors, first action, size). The executing lane writes the
coding-agent-executable plan at kickoff.

**In scope:**
- Analytic nuclear-coordinate derivatives of the classes an energy gradient needs: overlap,
  kinetic, nuclear attraction, the 4-index ERI, and the 3-center RI integral `(μν|P)` — so the
  RI path never materializes a 4-index derivative.
- A public `integrals` surface for them. Measured at that revision: `grep -rn "derivative"
  integrals/include/qcx/integrals/*.hpp` matches **nothing**, so the machinery has no owner
  *and* no surface (scope: that directory's headers at that revision).
- Reuse of the existing shell-pair/class screening rather than a second screening path.

**Explicitly deferred:** derivatives through QFMM (a future increment on Stage 12's tree, not a
prerequisite of anything here); GPU execution of the derivative path (an increment on Stage 11's
landed tiered evaluator); solvent effects.

**Second derivatives are no longer among them** (stage plan amended 2026-09-20, recorded here
2026-10-19): the analytic-Hessian and frequency tier is in the phase's scope, the surface is
designed for a derivative order from the start, and whether third and fourth derivatives are
analytic, numerical or a hybrid is not decided.

**Unblocks:** Phase 3 Stage 3.5's re-homed integral-derivatives task; Phase 4 Stage 4.2's nuclear-displacement
RHS; Phase 6's HF/DFT gradients, analytic Hessians, frequencies and reaction paths.

**Exit shape:** every integral class a gradient needs has an analytic nuclear derivative on the
public `integrals` surface, each validated against finite differences at the thresholds the
donor plan already set (1e-8 for S/T/V, 1e-7 for ERI and RI).

---

## Stage 17 — DFT derivative layer: grid and functional derivatives

**Status 2026-09-21, corrected 2026-10-19: substantially landed.** The grid's coordinate
derivatives, the contract growth carrying them, and the exchange-correlation gradient are done —
accepted at 2.362e-10 Ha/Bohr against a 1e-8 bar with its consistency line exactly zero. The
functional second-derivative tier is complete for all twenty-four functionals at `7e5bcce`
(PR #3). **Landed 2026-11-01 at `9eecbc5e`:** the sigma/tau fixed-density XC Hessian walk, its
exact-condition acceptance (`grid/tests/xc_hessian_exactness_test.cpp`) and the validation leg.
What remains is the total Hessian assembly, now a funded Phase 2 stage
(`phase2-funded-program.md`). The gradient is reachable from a run
(`properties.xc_gradient`; row below), so the 2026-09-21 sentence that "nothing but a test asks
for a gradient" is superseded.

**What remains, row for row, 2026-09-22 — and the second row's 2026-09-21 reading was wrong.**

| Item | Standing | Evidence |
|---|---|---|
| The grid's coordinate derivatives, and the contract growth carrying them | **Landed** | `external/excgrid`'s `grid_derivatives.hpp` at the committed pin `075b97e` — `GridDerivativeProvider` and the public `CreateGridDerivativeProvider` door; qcx side `grid/include/qcx/grid/xc_gradient.hpp` and `driver/src/internal/ks_grid.hpp`, with `grid/include/qcx/grid/geometry_translation.hpp` supplying the one params mapping the two must share |
| **The qcx-side XC gradient assembly** | **Landed, and now reachable from a run** | `grid/include/qcx/grid/xc_gradient.hpp`; accepted at 2.362e-10 Ha/Bohr, net force 3.005e-15, consistency line exactly zero |
| **"Nothing but a test asks for a gradient"** | **CLOSED on the working branch** | `properties.xc_gradient` is an input key (`io/include/qcx/io/run_input.hpp`, result block at schema **40**); the KS composition assembles it (`driver/src/internal/ks_grid.hpp`, `driver/src/run_driver.cpp`); an unhonourable request is refused by name; `driver/tests/ks_input_file_test.cpp` runs the lane from an input file on disk. **The 2026-09-21 reading was true at `217ecbd4` and is not true at `ab4bde7c`** |
| **The functional second-derivative tier** | **Complete — twenty-four of twenty-four** (2026-11-01) | At the committed `external/excgrid` revision `7e5bcce` (PR #3, "Complete the second-derivative tier"), every name in `kRegistry` (`std::array<const XcFunctional*, 24>`) carries a tier that spans its required mask; the zero-gradient and zero-spin-density kernel corners are fixed, and the analytically divergent entries are pinned by name in `tests/second_derivative_test.cpp` |

**The tier's count, now closed.** Both this document and `steps_summary.md` once said "one
functional of twenty"; `kRegistry` is `std::array<const XcFunctional*, 24>`, so the honest
denominator is twenty-four. **Closed 2026-11-01:** the numerator is twenty-four at `7e5bcce`
(PR #3). The seven-name state at `075b97e` (PR #2) is the historical reading this record carried
until then.

**Modules:** `external/excgrid` (repo-side) + `grid`, `scf`.

**Plan:** `docs/phase2/phase2-stage17-dft-derivative-layer-plan.md` — a **staging record**.

**In scope:**
- **The frozen kernel-API contract grows first** (Stage 9's seam-freeze pattern) to carry
  per-point derivative quantities and the grid's own coordinate derivatives.
- **Grid coordinate derivatives** (`external/excgrid`): ∂(grid point)/∂R and ∂(weight)/∂R —
  a Becke/atom-centred quadrature is defined relative to the nuclei, so the grid moves with
  them. This is the channel a DFT gradient has and an HF gradient does not.
- **The functional second-derivative tier** (`external/excgrid`): the API doc already names it
  as mechanical and unshipped. `kernel-api.md` calls it "order-1, the only shipped tier", and
  says "second/third derivative tiers exist solely for energy-gradient machinery; they are a
  documented, mechanical generator [extension]".
- **The qcx-side XC gradient assembly**, wired into the `grid`/`scf` consumer path Stage 9/10
  established, following `external/excgrid/docs/maintainer-guide.md`'s add-a-functional
  procedure.

**Explicitly deferred:** meta-GGA/range-separated derivative tiers (those families are
themselves deferred); the GPU derivative path; TDDFT/TDA excited-state XC gradients (Phase 4
Stage 4.4 consumes this stage, it does not belong here); dispersion derivative work (D3's
coordinate gradients already ship — only their assembly is a consumer's job).

**Unblocks:** Phase 3 Stage 3.5's DFT half (its out-of-scope list names "requires XC kernel —
Phase 2 delivers this"); Phase 6 Stage 6.2's `DftGradient` and, through it, DFT geometry
optimisation;
Phase 6 Stage 6.5/6.6 on the DFT side; Phase 4 Stage 4.2's CPKS extension and Stage 4.4.

**Exit shape:** a DFT energy has an analytic nuclear gradient from the grid and functional
side, validated against finite differences and against a reference package's DFT gradient,
with the grid-motion term present and separately measurable.

---

## Stage 18 — CPHF/CPKS orbital response

**Status 2026-09-21, corrected 2026-10-19, closed 2026-11-01.** The orbital-Hessian operator in
its Hartree-Fock form, the diagonal preconditioner, the solver and the nuclear-displacement
right-hand side are done, in a module of their own. The density-functional kernel form
(`KohnShamOrbitalHessian`, with the exchange fraction and the kernel term), the medium
explicit-CSR solver band and the perturbed-density/`ResponseState` surface are now landed and
tested, as is the total gradient assembly in `properties`. What remains is Stage 14's validation
and the Phase 4 CPKS extension, neither of which is this stage's.

**What remains, row for row, 2026-09-22 — unchanged in substance except the nuclear-displacement
row, corrected 2026-10-19.**

| Item | Standing | Evidence |
|---|---|---|
| The orbital-Hessian operator, Hartree-Fock form, matrix-free | **Landed** | `response/include/qcx/response/response_operator.hpp` |
| The diagonal preconditioner, with the small-gap rule and its refusal by name | **Landed** | `response/include/qcx/response/response_solver.hpp` — `PreconditionerKind`, `PreparePreconditioner` |
| The iterative solver, carrying its reuse state | **Landed** | the same header; `response/tests/response_solver_test.cpp` |
| **The nuclear-displacement right-hand side** | **Landed** (corrected 2026-10-19) | `response/include/qcx/response/response_gradient.hpp` and `response/src/response_gradient.cpp`, with `response/tests/response_gradient_test.cpp`; tracked since `8361b216` |
| **The density-functional kernel form and the CPKS kernel half** | **Landed (2026-11-01)** | `response/include/qcx/response/response_kernel.hpp`: `KohnShamKernelTerm` and `KohnShamOrbitalHessian`, whose exchange fraction comes from the functional and whose kernel term is the quadratic part of the energy derivative; finite-difference Hessian tests for Slater, PBE+HF and tau_x, polarizability tests and named refusals in `response/tests/response_kernel_test.cpp` |
| The medium explicit-CSR solver band | **Landed (2026-11-01)** | `response/include/qcx/response/response_band.hpp`: the dense/explicit-CSR/matrix-free selector, the AMGCL seam and the nnz cap; `response/tests/response_band_test.cpp` pins the ceilings and the same physics through all three bands |
| The perturbed-density / `ResponseState` surface | **Landed (2026-11-01)** | `response/include/qcx/response/response_state.hpp`: one solver per displacement ordinal with warm-start evidence; `response/tests/response_state_test.cpp` pins the reuse and the named refusals |

**Closed 2026-11-01.** The nuclear-displacement right-hand side is tracked in `response` since
`8361b216`; the CPKS kernel surfaces, the solver band and the state surface landed with
PR #5 and are tested in their own suites. The total gradient assembly in `properties` is landed
and finite-difference-tested; what remains for the stage's consumers is Stage 14's validation and
the Phase 4 CPKS extension.

**Modules:** an open kickoff decision (see below) — candidate `response`, with `linalg`, `scf`.

**Plan:** `docs/phase2/phase2-stage18-orbital-response-plan.md` — a **staging record**.

**In scope:**
- The **orbital-Hessian operator** (the sigma/A·x matvec) in its HF and KS (XC-kernel) forms.
- The **coupled-perturbed solver**: the Z-vector/CPHF solve with the `(ε_a − ε_i)`
  preconditioner and the solver-band ladder the response plan already names (small dense,
  medium explicit-CSR via the amgcl seam the Phase-0 dependency-resolution record chose,
  large matrix-free CG).
- The **nuclear-displacement right-hand side** — the perturbation that makes a gradient, as
  distinct from the electric-field one that makes a polarizability. Consumes Stage 16.
- The **CPKS extension** (the kernel contribution), consuming Stage 17's second-derivative tier.
- The perturbed-density / `ResponseState` surface gradient and response consumers both read.

**Open decision, owed at kickoff (not taken here):** *which module owns the orbital response.*
Phase 3's donor puts the solver under a "`Linalg` developer" with `linalg`-module
infrastructure. Phase 4's master produces a `response` module (`libqcx-response`, DAG position
`scf → response → storage`), and its Stage 4.2 owns the class. `linalg`-as-seam,
`response`-as-owner, or a split is a decision record at kickoff. If `response` is chosen the
DAG gains
an edge, and `tools/check_dag.py` plus `architecture.md`'s module map and current-state
section must follow in the same commit.

**Explicitly deferred:** dynamic/frequency-dependent response, user-facing polarizabilities and
the `[response]` input block (Phase 4 Stage 4.2's, now a consumer of this stage);
magnetic-field/GIAO perturbations (deferred in Phase 4 Stage 4.2's CPHF-infrastructure
section); TDA/TDDFT
eigenvalues and
vectors (Phase 4 Stage 4.1's, on this stage's operator); MPI distribution of the response solve.

**Unblocks:** Phase 3 Stage 3.5's re-homed CPHF-solver task (HF and RI-MP2 gradients); Phase 4
Stages
4.1, 4.2 and 4.4; Phase 6 Stages 6.1/6.2 and, on the analytic path, 6.5/6.6.

**Exit shape:** the coupled-perturbed equations solve for both an electric-field and a
nuclear-displacement perturbation, HF and DFT (with the kernel term), validated against
finite-field SCF and a reference package, with the solver band ladder in place.

---

## Stage 19 — the post-phase-1 close's remaining items (added 2026-09-19)

**⚠ Sequence: this stage executes FIRST in Phase 2, before Stage 9.** Its number sits above the
close's for the same no-renumber reason Stage 16/17/18 carry theirs. The order is the sequencing
notes' and is stated there. **Why first, in the ruling's own shape:** an item an earlier phase judged
worth doing now is work the phase has already inherited, so it is taken before the phase's own new
work rather than after it — and the close that left these items cannot be declared until they are done.

**Modules:** those of its five donors — `driver`, `io`, `integrals`, `tools/bench` and the documents.
No DAG change.

**Plan:** `docs/phase2/phase2-stage19-close-remainder-plan.md` — a **staging record**. The executing
lane writes the coding-agent-executable plan at kickoff.

**In scope:** the five post-phase-1 items that tree evidence at that close's own
final revision shows **not at DONE**:
- the **timed profiler-candidate acceptance** (the machine gate is
  gone, and the acceptance record is what is missing);
- the **knob-conformance family** the enforcement contract gathered (four items and one owner
  call stand);
- the **`eri_store` seam increment** (the designed UHF refusal
  is in the tree and the wiring it announces is owed, plus the `io/` half);
- **build/route reproducibility and the CI-blocking defects** (reproducibility's residue: the
  gcc-Release test, the CI half that moved to the
  tag, and the owner's CUDA-tree decision);
- and the **timing protocol's amendment residue** (the amendment itself being discharged).
**Each item
arrives with its evidence re-derived at that revision**, in the Phase 2 worklist's Stage 19
section. This
section names the items. That one carries what each one now rests on.

**Explicitly deferred:** nothing to a later phase — the ruling moves these items *into* Phase 2 instead
of parking them. The windows two of them wait on (the post-phase-1 close's clean-machine queue) are
**shared instruments this stage uses and does not own**, and the re-homing moved the items without
moving the queue.

**Unblocks:** the post-phase-1 close's declaration — a dated event over a green revision, which cannot
be declared while any of that close's own requirements is open. **It does not gate Phase 2's own
sign-off beyond that:** whatever this stage leaves open is Phase 2's residue, and Stage 15's
consolidated backlog is where such a residue is recorded.

**Exit shape:** the five items at DONE, each on the evidence its worklist entry names.

---

## Stage 15 — Phase 2 close: consolidation and sign-off (new)

**Modules:** none new.

**Plan:** `docs/phase2/phase2-stage15-phase2-close-plan.md` (complete, 2026-08-30) —
collects the backlog the stage 9–14 plans flagged but never landed:
- the
  decision-record sweep (the Libxc-versus-port question LANDED as the excgrid re-shape in the
  2026-09-08
  re-shape. Remaining: Stage 10's additive-vs-CRTP, Stage 13's
  ExecutionContext/static-first calls, Stage 14's validation calls, the QFMM-crossover
  reconciliation slot),
- the doc-accuracy sweep (the Treutler-Ahlrichs radial claim in
  `architecture.md` fixed with the excgrid re-shape's landing; the phase status summary's stale "QFMM
  skeleton"
  label),
- master-plan reconciliation verification (the renumbering already applied at plan
  placement),
- the QFMM-benchmark reconciliation with that track's benchmark sections, and
- a Phase 2
  closing checklist mirroring the Phase-1 close plan's closing checklist, its Definition of Done.

**Scope widened 2026-09-17 (this document's own stage addition):** the close now trails
**Stages 16–18** as well — it executes LAST despite carrying a lower number (see the sequencing
notes) — so its consolidated-backlog sweep and its exit checklist cover the three new stages'
decision records
(the module-placement decision for the orbital response among them), their doc ripples, and the
two out-of-folder follow-ups the header names (the generator's Phase 2 entries and
the after-Phase-1 plan's start-condition table). Its own header sentence — "Stage 14 is the
last stage the master plan actually named" — is a dated statement about when the close was
authored and is retained as that record.

**In scope:** decision records, doc fixes, and checklist verification only — no
implementation work belonging to Stages 9–14 or 16–18.

**Explicitly deferred:** any implementation work belonging to Stages 9–14 or 16–18
themselves.

**Exit shape:** every cross-stage backlog item recorded or explicitly closed, docs
and code state in agreement, and a checked-off Phase 2 closing checklist.

---

## Sequencing notes (non-binding)

> **RECONCILED 2026-09-21 — four orderings were live and this section wins.**
>
> The heading above says *non-binding*, and the subsection below it is titled **the AUTHORITATIVE
> order**. That contradiction was real and it cost time: three other documents carry their own
> sequence, and a lane reading any of them would have started somewhere different.
>
> **The authoritative line, and the only one to schedule against:**
>
> `Stage 19 → 9 → 10 → 11 → 12 → 13 → 14 → 16 → 17 → 18 → Stage 15 (close)`.
>
> **Stage 20 is not in that line.** It was added 2026-09-22 as a staging record with a **proposed**
> position; **one stage-internal call has been taken (TD1) and its placement is not one of them**;
> see its own subsection below. Nothing schedules against it yet.
>
> **The other three defer to it, and each now says so at its head:**
>
> | Document | What it carries | Its standing |
> |---|---|---|
> | `phase2-work-plan.md` | the milestone and pull-request table | **superseded** — its PR numbering is a work-breakdown, not an order |
> | `plans-functional-derivative-device.md` | the derivative chain within 16–18 | **correct and narrower** — it orders work *inside* those stages, and does not contradict the line above |
> | `PR1_plan.md` | the first pull request's wave structure | **spent** — that pull request is complete |
> | `phase2-stage20-symmetry-adapted-grid-plan.md` | a proposed stage's own position | **proposes** — after 19 and 9, before 17; **the position is not taken**, and the file is authoritative for the stage's scope |
>
> **And the one thing all four got wrong together:** none of them recorded that the first pull
> request finished. A scheduler reading any of them would have found no evidence it had. **That is
> repaired: it is the squash commit `217ecbd4` on `origin/main`**, recorded at this document's
> added-stages header and in `PR1_plan.md`'s own outcome block.

- Stage 9 → 10 is a hard dependency (SCF integration needs the functional/grid
  library to exist first).
- Stage 11 depends on both Stage 9/10 (something to run on GPU). Its QFMM half was
  split off by the detailed plan (2026-08-30) — GPU QFMM traversal is now a
  future increment on Stage 12's tree, not part of Stage 11.
- The Stage 12 that existed before the GPU-seam retirement (non-CUDA backend) is
  trigger-gated by that record — no hard gate on Stages 9–11.
- Stage 12 (QFMM) and Stage 13 (MPI) are each independent of the DFT-specific stages
  (9–11) — they extend infrastructure (`integrals`, parallelization) that serves HF
  and DFT alike.
- Stage 14 naturally trails whichever of 9–13 it's validating, and should probably be
  revisited incrementally (validate RKS as soon as Stage 10 lands CPU RKS, don't wait
  for the whole phase) rather than run once at the end.
- Stage 15 (close) trails the whole phase. Its doc-accuracy items (sub-stage 15.2) can run at
  any point.
- The symmetry-parity work this plan briefly carried as a new Stage 15 (2026-09-12) is
  NOT part of this phase: the owner promoted it to the post-phase-1 arc the same day
  (the symmetry plan, the symmetry-parity entry in the register), so no stage below
  depends on it and its sequencing neighbours are the arc's and the defaults
  campaign's, not this phase's.

### Derivative/response sequence (added 2026-09-17 — the AUTHORITATIVE order)

**Stage 19 → Stages 9–14 as already ordered → 16 → 17 → 18 → Stage 15 (close).** Stage 19 was
added ahead of all of them on 2026-09-19 and executes **first** (see its own note below). The close
executes LAST despite carrying a lower number. The numbering follows the no-renumber rule stated in
the header. A later renumber (16/17/18 → 15/16/17, close → 18) remains an owner option. It
would touch four files and is deliberately not taken by this addition.

**Within the new block — the real edges, which are narrower than the numbering suggests:**
- **16 gates 18's nuclear-displacement RHS** — the review's named ordering, *integral
  derivatives before orbital response*. 18's **CPHF core** needs only 16's **one-electron**
  (S/T/V) derivative path, not its ERI or RI paths, so it can start before 16 finishes.
- **17's kernel half has no dependency on 16 at all** — the grid's coordinate derivatives and
  the functional second-derivative tier are `external/excgrid`-internal — so **17 and 18's CPHF
  core may be developed in parallel** once 16's one-electron path lands.
- **18's CPKS half waits on 17's second-derivative tier** (the kernel term).
- Recommended landing order is 16, 17, 18. The dependency graph is
  16(one-electron) → 18(CPHF), 16 → 18(nuclear RHS), 17(kernel tier) → 18(CPKS).

**What must land before Phase 3 starts.** Phase 3 **Stage 3.5** must not begin before
**Stages 16 and 18** land (its re-homed integral-derivatives task and CPHF-solver task). Its DFT
half additionally consumes
**17**. That is the inversion-repair restated: Stage 3.5's own remaining entry criterion
("Stage 3.2: RI-MP2 energy frozen") now sits *after* the infrastructure it depends on, so
RI-MP2 no longer gates the derivative work. Phase 3 Stage 3.1's "uses CPHF solver
foundations" line also now points at Stage 18. Phase 3 Stages 3.2/3.3/3.4 do **not** depend on
the new stages and are unaffected.

**Which Phase 6 stages can start early (the fixed inversion).** Once Stages 16+18 land and
Phase 6 Stage 6.2's **HF/DFT gradient subset** exists — and only that subset — Phase 6 can run
**Stage 6.1** (function-evaluation/gradient-driver framework, whose Lagrangian + Z-vector
machinery *is* Stage 18's solver), **Stage 6.3** (internal coordinates), **Stage 6.4**
(optimization framework), **Stage 6.8** (constrained optimization) and **Stage 6.7** (reaction
path following). I.e. **HF and DFT geometry optimisation and TS search land immediately after
the derivative work**, as the review proposes. **Stage 6.5/6.6** (Hessians, vibrations) can
start early on the HF/DFT side too, and their **analytic** path needs second integral
derivatives, which the Stage 16 plan's 2026-09-20 amendment puts in the phase's scope. There is
no numerical-Hessian fallback: the owner ruling at the head of this file makes harmonic
frequencies analytic, with no numerical fallback, so the analytic path is the path. (Corrected
2026-10-19: this sentence used to say they begin on the numerical-Hessian fallback.) **Correlated
geometry waits for correlated gradients:** `Mp2Gradient`/`CcsdGradient`/`CasscfGradient`/`ResponseGradient` stay consumers of
Phase 3 (3.5/3.6), Phase 4 (4.4) and Phase 5, and no correlated optimisation is scheduled
before those land. Before 2026-09-17 Phase 6's dependency list pointed at Phase 3/4/5 for
gradients, which put its *cheapest* deliverable behind correlation and response: **the
inversion was in the dependency edges, not in the phase order.**

**What in Phase 2's own unfinished stages becomes a prerequisite:**
- **Stage 10 (`done`)** supplies RKS/UKS to Stages 17/18 — landed, so not a blocker. It is
  why this phase is the right home.
- **Stage 9 (`partial`)** owns `external/excgrid`, its kernel API and its grid, so its
  repo-side machinery is Stage 17's real prerequisite — including its add-a-functional
  procedure as the path a kernel tier is added by. Its two open exit-checklist boxes stay
  Stage 9's
  own. (Corrected 2026-10-19: §A.11 has nine boxes, seven ticked and two open — the D3
  reference-value box and the Libxc-verification box. The count here said five.) This addition
  needs the contract's **growth path** (which the seam-freeze established)
  and does not re-open them.
- **Stage 14** gains a relationship rather than a gate: it becomes the natural validation home
  for Stage 17's derivative layer and a DFT-gradient leg for its budget line.
- **Stages 11/12/13 are NOT prerequisites** of 16/17/18, and 16/17/18 do not gate them.
  Stage 18's large-system band is matrix-free CG on one node, so it does not need Stage 13,
  and Stage 13's newly-ruled status as a Phase 5 dependency is unaffected. GPU and QFMM
  derivative work is explicitly deferred under Stages 16/17.
- **Finding, named not fixed:** Stage 13's plan carries a `**DEFERRED (user ruling
  2026-09-08)**` header (it waits on the DFT core and the linear-scaling DFT architecture
  consult's measurement set), while this
  document's Stage 13 section above still reads as unscheduled-but-open. A lane scheduling
  against Stage 13 should read that header first. Correcting this section is the close plan's
  master-plan-reconciliation item, not this addition's.

### The post-phase-1 close's remainder — Stage 19 executes FIRST (added 2026-09-19)

**Where it sits in the order, stated as one line: `Stage 19 → 9 → 10 → 11 → 12 → 13 → 14 →
16 → 17 → 18 → Stage 15`.** The authoritative line above carries it. This note says why, so a
scheduler reading the stage list in number order does not start at Stage 9.

**Why first, and not merely early.** The five items it carries were the **post-phase-1 close's own
requirements not at DONE** on tree evidence at its final revision (the timed profiler-candidate
acceptance, the knob-conformance family, the `eri_store` seam increment, build/route reproducibility
and the CI-blocking defects, and the timing-protocol amendments — the
per-item evidence is in `carried-forward-from-post-phase-1.md`'s
Stage 19 section). The owner's ruling of
2026-09-19 re-homes **every** such item — *"and that stage becomes the first thing Phase 2 does"* — on
the reasoning that the close is a **dated event over a green revision**, so an item its own phase could not
finish is work already judged worth doing now, taken up before the phase's new work rather than after it.
That ruling's other half is why the close is not declared here: **the close itself is not this phase's
to declare.**

**What it does NOT do.** It does not move the post-phase-1 close's clean-machine queue, fire windows or
gate instruments into this phase — **the timed limbs of the profiler-candidate acceptance and of the
timing-protocol amendments run in the close's windows, and the
items moved without the instruments moving.** It does not renumber anything (Stage 9 is still Stage 9),
and it does not change Stages 9–18's own scope: this stage's items are additions to the phase's **front**,
not amendments to its body. Its own residue, if any, is recorded at Stage 15's consolidated backlog like
every other backlog item.

**The alternative, recorded and not taken:** numbering it 15 and moving the close to 16 — the same owner
option the derivative/response note already records for 16/17/18, and refused here for the same reason:
a renumber ripples to every document that cites a stage by number, and the number is not the order.

### Stage 20 — a proposed position, and it is not in the line (added 2026-09-22)

**One line: a symmetry-adapted angular grid for the exchange-correlation quadrature**
(`docs/phase2/phase2-stage20-symmetry-adapted-grid-plan.md`). Its scope, its blocks, its measurements
and its dependencies are **its own file's**, and this note does not restate them.

**Where it proposes to sit, and why it is not in the authoritative line above.** The stage's own
header proposes **after Stage 19 and after Stage 9, and before Stage 17**, and gives the reason —
**Stage 17 differentiates the grid, so a grid whose shape changes afterwards invalidates what the
derivative layer was written against.** That is a real edge and this document records it as the
stage states it. **It is not taken**, for two reasons a scheduler needs:

- **No owner ruling places it.** One stage-internal call has been taken (TD1, recorded in the
  stage's own *Decisions taken*); **its placement is not one of them**, and the file says its
  placement is a proposal.
- **Its own record names the conflict it creates, and leaves it open.** `D4` in that file asks
  whether Stage 17's frozen contract must reserve the reduced-grid fields **now**, or whether this
  stage runs first and Stage 17's contract is written after — and calls that a sequencing call
  rather than a coding one. **Stage 17's contract has already been written and its derivative layer
  already landed** (see that stage's status), so the first horn is the one available in practice and
  the second is spent.

**A stage whose number sits above its position is this plan set's normal shape**, not an
improvisation: Phase 4's added Stage 8 says so in as many words (*"Stage 8 is a prerequisite, and
its number is not its order"*), and 16/17/18/19 were added the same way. **Stage 20 is registered
here so that it is not invisible; it is deliberately not placed.**

---

