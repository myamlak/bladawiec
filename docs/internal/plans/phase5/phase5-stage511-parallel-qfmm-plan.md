# Stage 5.11 Plan (Phase 5): Parallel QFMM

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** owner ruling 2026-09-17, on the external architecture review of
`.claude/agent-protocol/T2/Q-084.md`. Re-homed from Phase 7's distributed-tensor item
(see `docs/phase5/carried-forward-from-phase7.md`) and, on the Phase 2 side, from the
"MPI distribution of QFMM work (Stage 13)" island at
`docs/phase2/phase2-master-plan.md:191`. Facts read at HEAD `30ac4e05`.
**Repo note:** D-numbers here are not claimed — per this folder's convention the
executing lane claims the next free D-slot at kickoff. Code sketches are shape
sketches; real code follows the CLAUDE.md naming rules (D5).

Objective
Distribution of QFMM's far-field passes across processes, so the reduced-scaling
Coulomb path serves the multireference phase at a size that matters. **A parallel
QFMM is not a configuration change** — see the serial fact below — so this stage is a
restructure with a measurement behind it, not a switch.

**Is it a prerequisite of Phase 5's methods?** Of two, and specifically rather than
generally: **Stage 5.5 (F12)**, whose geminal three- and four-center integrals are
evaluated through QFMM at scale, and **Stage 5.6**, whose `QFMMForF12` and
reduced-scaling multireference arms consume this path. It is not a prerequisite of
Stages 5.1-5.4 in their small-fixture forms.

**Boundary against Stage 5.6, stated so the two are not read as one.** Stage 5.6 owns
the **Slater-type-geminal kernel** — the M2M/M2L operators for the F12 geminal, near
field exact/RI, far field multipole-expanded. This stage owns the **parallel
traversal** of the far field: how the tree passes are distributed once the kernels
exist. A kernel that has not been written cannot be distributed, and a traversal that
has been distributed does not supply a kernel.

THE GATE: this stage waits on Phase 2 Stage 13
**`docs/phase2/phase2-stage13-mpi-distributed-fock-plan.md` — the MPI-distributed
Fock build**, which owns the communicator (`ExecutionContext` gaining an MPI
communicator, the minimal first cut of §2.1) that any distribution rides. At HEAD
`30ac4e05` it is **not started and is deferred** by user ruling 2026-09-08, and there
is no `find_package(MPI)`, no Boost.MPI and no `mpi.h` include anywhere in the tree.

**An ownership island this stage inherits, named rather than absorbed.**
`docs/phase2/phase2-master-plan.md:191` defers "MPI distribution of QFMM work (Stage
13)" to Stage 13, while Stage 13's own detailed plan scopes itself to the Fock build
and lists distribution beyond it as explicitly deferred. The two Phase 2 statements
therefore leave MPI-distributed QFMM with no owner. **This stage is that owner.** The
Phase 2 documents are another lane's surface and are left untouched here; the
reconciliation is theirs to make, and it is recorded as an open item rather than
silently resolved.

Prerequisites
**Phase 2 Stage 13 (MPI substrate)** — hard, and unlanded; see above

The landed CPU QFMM (D54-D56: tree, translation operators, composed Coulomb builder)

The M2M serial-share measurement in Step 1 — this stage's first action, and the thing
that decides which restructure is worth building

Detailed Work Plan
**Step 1 — measure the serial share before designing around it.** Time the four
far-field passes separately (`AggregateLeafMoments`, `AggregateNodeMoments`,
`BuildFarFieldPotentials`, `AccumulateFarFieldJ`) on a far-field-alive fixture from
Track D2's landed harness. The point is a refutation, not a confirmation: if
`AggregateNodeMoments` is a small fraction of far-field wall time at scale, the
restructure below may not be worth its complexity, and the measurement says so first.
**This is a timed pass and belongs to a quiet window** (benchmark interference rule).

**Step 2 — the tree-pass restructure.** `AggregateNodeMoments` is serial by a
**reverse pre-order children-before-parents dependency** (`integrals/src/qfmm_fock_build.cpp:556-571`,
HEAD `30ac4e05`), which does not decompose into the single-writer subtrees the other
passes use — the pass is excluded from the parallel list by design, not by omission.
Two candidate restructures, chosen by Step 1's data: a **level-synchronous traversal**
(each tree level independent, one barrier per level) or a **process-local subtree with
a reduction** at the node boundary. Both change the pass's contract; neither is a
thread-count knob.

**Step 3 — distribution of the far-field passes.** Partition the multipole pairs
across processes through Stage 13's communicator, with the near field and the Fock
accumulation unchanged; the conservation leg is the acceptance, not the speedup.

**Step 4 — the multireference-scale validation.** F12 geminal integrals through the
distributed path against the serial path, and the far-field accuracy ladder re-run so
the distributed path's error budget is the pinned one and not a re-derived one.

Deliverables Checklist
□ The four-pass serial-share measurement, at a far-field-alive fixture
□ The M2M restructure (level-synchronous or subtree-plus-reduction, chosen by Step 1)
□ Distributed far-field passes over the Stage-13 communicator
□ F12 geminal integrals through the distributed path, vs the serial path
□ The accuracy-ladder re-run on the distributed path
□ A no-MPI conformance leg: the restructured serial pass is bit-identical to today's

Acceptance Criteria
The restructured serial pass is **bit-identical** to the current pass — the
restructure changes how the tree is walked, never what the moments are

Distributed far-field energy matches the serial far-field energy within the D55
preset budget for the fixture

The distributed path holds the D55 accuracy ladder; a preset's error budget is not
re-derived by the distribution

**Known-serial facts this stage must confront rather than inherit.** (1) **The
far-field tree-aggregation pass is serial, and it is not a configuration change.**
`AggregateNodeMoments` is documented at its call site as staying serial because its
reverse pre-order children-before-parents dependency does not decompose into the
single-writer subtrees the other passes use, and it is excluded from the parallel
list; the P7 chunk override rides the *other* far-field passes and not this one. A
stage that promised "parallel QFMM" by raising a thread count would be promising
something the code's own comment refuses. Hence Step 1 before Step 2. (2) The
**disk-backed RI-J three-center path has a symmetry ceiling of zero by construction**
(D140, `docs/decisions.md:1032#[## D140]`) — relevant here because a distributed far field must
not be justified by a solver-side symmetry gain the disk path cannot supply.

First action and order of magnitude
**First commit:** Step 1's four-pass measurement, recorded with its fixture, its
machine and its scope (one laptop, one fixture — a local number, not a hardware-general
claim). **Order of magnitude:** about **a week** to that measurement; **3-5 weeks**
for the stage to its acceptance criteria, and only after Phase 2 Stage 13 lands — and
it may close early and legitimately if Step 1 measures the serial share too small to
move, which is a decision the data makes and not the plan.
