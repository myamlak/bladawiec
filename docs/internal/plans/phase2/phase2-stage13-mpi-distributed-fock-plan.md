# Stage 13 (renumbered) — MPI-Distributed Fock Build: Coding-Agent Implementation Plan

**DEFERRED (user ruling 2026-09-08):** the stage waits until the DFT core (stages 9–10)
and the linear-scaling DFT architecture consult's measurement set land. The risk named is
designing distribution against a moving DFT core. The plan stays the design contract, and
execution is unscheduled. The niedoida two-level task-farm skeleton (the study digest)
remains the design input when the deferral lifts.

**Repo:** `myamlak/bladawiec` (qcx). **Source doc:** the master plan's original
Stage 14 ("MPI-distributed Fock build"), **renumbered to Stage 13**. That follows the
same renumbering Stage 12's plan already applied: old 12 dropped, old 13→new 12,
old 14→new 13, old 15→new 14. The renumbering is applied to the landed master plan
(2026-08-30). **Audience:** a coding agent. MPI is the message-passing standard that lets
one calculation run across several machines, and a Fock build is the assembly of the Fock
matrix, the operator the SCF loop diagonalises. This stage has no hard dependency on
Stages 9-12. It is a Coulomb/exchange-build concern, orthogonal to DFT and to the tuning
of QFMM (the fast multipole method, which computes far-field Coulomb interactions
cheaply). It does share `integrals`/`driver` territory with several of them.

**Repo-state reconciliation (2026-08-30, plan placement):** authored against
origin/main as it stood then, and reconciled against local main 341 commits later.
Deltas: the SYCL/OpenCL removal landed per the GPU-seam retirement record (2026-08-29).
The module-bootstrap listing's "alongside CudaTag/SyclTag" is corrected to CudaTag alone.
`ExecutionContext` is now *anticipated by name* in two places:
`backend/include/qcx/backend/cpu_topology.hpp` (a Doxygen comment: "the ExecutionContext
(architecture.md section 6) consumes it when it lands") and `docs/architecture.md`'s own
execution-model section. No type exists, so the `ExecutionContext`-does-not-exist finding
below stands. There is no MPI anywhere in the tree, re-confirmed at reconciliation.

**Status:** COMPLETE as a coding-agent-executable plan, with one major scope
correction: **the abstraction the master plan's own trigger condition assumed already
existed does not exist at all.** That changes the stage from "extend an execution
abstraction with a communicator" into "design that abstraction from scratch, kept
deliberately narrow". The opening sub-stage is therefore bigger and more foundational
than the master plan's outline implied.

---

## Before you start

- **Re-verify state as always** — run `git log --oneline -5` first.
- **OpenCL/SYCL removal — landed per the GPU-seam retirement record** (2026-08-29).
  Three commits: the SYCL stub, the OpenCL/VexCL fallback layer, and the WSL disk
  cleanup that followed.
- **niedoida relevance: checked, genuinely load-bearing this time** — more so than
  Stages 11/12, which found little or nothing. See the niedoida-precedent section below.

---

## The load-bearing prerequisites

### `ExecutionContext` does not exist anywhere in the codebase

The Phase-0 dependency-resolution decision record states the deferral
trigger for MPI plainly: *"MPI → Phase 2 distributed Fock (when `ExecutionContext` gains a
communicator)."* This phrasing assumes an `ExecutionContext` type already exists, waiting
to be extended. **Checked directly: it doesn't.** A repo-wide search for
`execution_context` (any case, any extension) returns no *type*. At reconciliation
(2026-08-30) it surfaces two forward references, both anticipating the name without
defining it: a Doxygen comment in `backend/include/qcx/backend/cpu_topology.hpp`
("the ExecutionContext (architecture.md section 6) consumes it when it lands"), and the
paragraph in `docs/architecture.md`'s execution-model section naming a single
`ExecutionContext`. There is **no MPI in the tree**, corrected 2026-09-13: the note here
read "no MPI anywhere in the tree either (confirmed — the one grep hit for 'mpi' was
incidental, not a real reference)", and the grep has since grown. `git grep -i -w mpi`
returns **12 lines in 6 files** — in
`backend/include/qcx/backend/topology_profile.hpp` (`:12`, `:26`, `:30`, `:46`, `:47`,
`:55`), `backend/src/topology_profile.cpp` (`:32`),
`backend/tests/topology_profile_test.cpp` (`:20`),
`driver/include/qcx/driver/selection_heuristic.hpp` (`:28`, `:270`),
`driver/src/selection_heuristic.cpp` (`:21`) and
`driver/tests/selection_heuristic_test.cpp` (`:270`). Every one is a *forward-looking
comment* ("MPI is Phase 2 Stage 14 …"), not a reference. Nothing is wired: **no
`find_package(MPI)`, no Boost.MPI, no `mpi.h` include anywhere**
(`git grep 'boost/mpi\|mpi\.h'` is empty). Those comments also still carry the
**pre-renumbering** stage number; MPI-distributed Fock is Stage 13 now, per the master
plan's own heading. The load-bearing claim stands: no `ExecutionContext` type, no
communicator, nothing to layer onto.

**This is a bigger opening task than the master plan's outline implied.** "Layered on
top of the existing OpenMP/CUDA intra-node model" (the master plan's own phrasing)
assumes a clean seam to layer onto, and there isn't one yet with this name. The scoping
decision below settles how narrowly to build it.

### niedoida check — a real, working precedent, with a serious Windows caveat that drives this stage's own sequencing

niedoida's `CMakeLists.txt` genuinely requires Boost.MPI
(`find_package(Boost REQUIRED filesystem mpi ...)`), and it is actually used
throughout. `core_kit`'s J/K/combined-JK/pseudo-Fock generators, `gto_kit`'s XC
(exchange-correlation) integral engine, `posthf_kit`'s entire MP2 machinery, and the
top-level drivers (`niedoida.cpp`, `single_point.cpp`, `geometry_optimization.cpp`) all
consume it.

**The actual abstraction is `misc_kit/include/misc_kit/dispatcher.hpp`, and it is
directly useful design precedent** (algorithm, not code, per this plan family's standing
boundary). It is a `Dispatcher` interface with a single method, `get_task()`, returning
`boost::optional<Range>`: a `(begin, end)` pair of work-item indices, or none when
exhausted. That is a **pull-based** work-distribution model, not a static a-priori split
alone. Three concrete strategies exist:

- **`TrivialDispatcher`** — presumably the serial/single-rank no-op case.
- **`StaticDispatcher`** — a pre-partitioned queue, split once up front.
- **`DynamicDispatcher`** / **`DynamicCacheDispatcher`** — genuine MPI-aware dynamic
  load balancing. A background thread, a condition-variable-guarded task queue,
  timer-based load statistics, and live work-stealing across ranks via the held
  `boost::mpi::communicator&`. `DynamicCacheDispatcher` batches multiple ranges per
  request ("bundles") to cut communication overhead.

**The caveat that matters most for this project specifically:**
`DynamicDispatcher`/`DynamicCacheDispatcher` are both wrapped in `#ifndef _WIN32`.
**niedoida's own author excluded MPI-based dynamic dispatch from Windows builds
entirely**, keeping only `TrivialDispatcher`/`StaticDispatcher` available there. This is
a real, concrete signal, not a hypothetical risk: MPI-based dynamic work distribution ran
into genuine trouble on Windows for a closely related prior project, on the exact platform
this project has repeatedly stated is its primary target. It should drive the
dispatch-sequencing decision below, the same way niedoida's own recorded Windows friction
shaped Stage 9's Yacas-smoke-test-first sequencing.

**MPI ownership is simple in niedoida, and is not itself wrapped in any broader
abstraction.** `mpi::environment env; mpi::communicator world;` are created once at the
very top of `main()` (`niedoida.cpp:74-75`), then threaded through call signatures by
reference; `single_point.cpp:18`'s function takes `boost::mpi::communicator&` directly.
**niedoida never built an `ExecutionContext`-style wrapper either.** qcx's own
dependency-resolution trigger implies wanting something more encapsulated than this, so
this stage is doing genuinely new design work rather than porting niedoida's ownership
pattern wholesale.

---

## Decisions

### `ExecutionContext` scope — decided: build the minimum this stage needs, not a speculative unified execution model

Given the prerequisite finding above, there is a temptation to design `ExecutionContext`
as a grand abstraction unifying OpenMP/CUDA/MPI execution modes at once. **Decided
against that.** The reasoning is the same as Stage 10's own scoping decision: defer
generalization until a second real consumer justifies it. This project's own Track B1
Morton-ordering NO-GO is the established precedent for not building speculatively.
`ExecutionContext` here means something that owns an MPI communicator, and for now
nothing else, passed by reference to whatever needs distributed-work coordination. That
is closer to niedoida's own simple pass-by-reference pattern (the precedent above) than
to a large new subsystem, but it is wrapped in a named type rather than a raw
`boost::mpi::communicator&` threaded everywhere. A second consumer later, should one
arise, then has somewhere to extend rather than a precedent of raw MPI types leaking
through every signature. This is the concrete first cut of the name
`docs/architecture.md`'s execution-model section and `cpu_topology.hpp` already
forward-reference; the decision narrows their promise, it does not contradict it.

### MPI library choice — decided: Boost.MPI, following the project's own already-recorded intent

The same Phase-0 dependency-resolution decision record already names Boost.MPI as the
anticipated choice: *"compiled components are added per consumer only (boost-mpi with
MPI)"*. That is consistent with this project's extensive existing Boost usage
(boost-graph/filesystem/uuid/accumulators, all added under that same per-consumer rule).
No reason was found to deviate from a call this project already made in principle, and
this stage is the first actual consumer exercising it.

### Dispatch strategy sequencing — decided: static first, dynamic explicitly deferred, directly because of the niedoida Windows finding

**Land the `StaticDispatcher`-equivalent (upfront, even work-range partitioning) first,
as this stage's actual deliverable. Defer dynamic/work-stealing dispatch to its own
later increment, explicitly gated on confirming it actually works on this project's
Windows/MSVC target.** It is not assumed safe just because niedoida's design exists,
given niedoida's own author apparently couldn't get the dynamic variant working on
Windows at all. A static partition is a real, useful, much lower-risk deliverable on
its own, because uneven load across ranks is a performance question, not a correctness or
platform-support one. Shipping that first, proving MPI itself works end-to-end on the
target platform, then tackling dynamic dispatch's harder Windows question separately,
mirrors this project's own established pattern of de-risking in stages (Track A's
CI/WSL2 verification pass, Stage 9's Yacas-Windows-first sequencing).

### First distribution target — decided: `DirectJkFockBuilder`, not RI-J or QFMM

niedoida distributed its own most basic J/K builders first (`standard_j_matrix_
generator.cpp`/`standard_k_matrix_generator.cpp`), not its more specialized paths.
qcx's closest analog is `DirectJkFockBuilder`: the certified mixed-precision lane, and
the most mature and best-tested CPU Fock builder in the project. **Decided: this is the
first, and this stage's only, distribution target.** RI-J's tensor-block distribution and
QFMM's own distribution are both real future work, and the master plan explicitly defers
both to whatever comes after this stage. RI-J is the resolution-of-the-identity
approximation to the Coulomb term. Each of the two has its own distribution-unit
question: RI tensor blocks for one, QFMM's near/far-field split for the other. Neither
should be
decided speculatively alongside this stage's actual, narrower deliverable.

### Distribution granularity — decided: shell-quartet batches, matching niedoida's own precedent and this project's existing screening architecture

`DirectJkFockBuilder` already processes shell-quartets in batches. A shell quartet is
four shells of basis functions taken together, the natural unit for the electron-repulsion
integrals. The existing machinery is the Schwarz-screened, density-weighted candidate
list (screening is the practice of skipping integral contributions whose size a bound proves is
below a chosen threshold), which Stage 4's own GPU plan references as "the shared internal/fock_screen.hpp"
path. The natural MPI work-unit is a range over that same existing candidate list. Each
rank pulls a `(begin, end)` range of already-screened quartets — the `Dispatcher::Range`
shape niedoida's dispatcher returns — and computes its own partial J/K contribution
locally using the existing CPU contraction code unchanged. An MPI reduction then combines
the partial Fock matrices across ranks. **No change to the screening or contraction logic
itself.** This stage only adds the range-distribution and reduction layer around
already-existing, already-certified code.

---

## Sub-stage breakdown

### `ExecutionContext` and Boost.MPI vendoring

**Delivers:** the minimal `ExecutionContext` type the scoping decision above describes,
owning an MPI communicator; Boost.MPI vendored as a compiled component, per the library
decision above and the same per-consumer rule; and a smoke test confirming MPI itself
initializes and does a trivial collective (e.g., an all-reduce of rank IDs) correctly
**on the actual Windows/MSVC target, not assumed from niedoida's own precedent**. That
smoke test is the literal opening gating check, the same role Stage 9's Yacas smoke-test
played there.

**Gated by:** nothing — opening task.

### Static dispatcher

**Delivers:** the static (upfront-partitioned) range dispatcher the sequencing decision
calls for. It is a fresh implementation informed by niedoida's `StaticDispatcher` shape
but written for this project's own conventions — not niedoida's code copied, matching
this plan family's standing boundary. It is testable independent of any actual Fock
build; a synthetic range-consumption test suffices.

**Gated by:** the execution-context and vendoring sub-stage above (it needs the
communicator to distribute ranges across).

### Distributed `DirectJkFockBuilder`

**Delivers:** the target and granularity decisions above. `DirectJkFockBuilder`'s
existing shell-quartet batch loop is wrapped with the static dispatcher. Each rank
computes its own partial contribution via the existing unchanged contraction code, and an
MPI reduction combines them into the full Fock matrix.

**Gated by:** the execution-context and vendoring sub-stage, and the static dispatcher.

### Validation

**Delivers:** confirmation that a multi-rank MPI run reproduces the existing
single-process `DirectJkFockBuilder`, across at least a couple of rank counts (2 and 4,
say) and the existing fixture set. The match is bit-identical, or appropriately
tolerance-bounded, matching this project's own certified-precision conventions elsewhere.

**Gated by:** the distributed-builder sub-stage above.

### Explicitly deferred, not this stage's scope

- Dynamic/work-stealing dispatch — its own future increment, gated on confirming it
  actually works on Windows, given niedoida's Windows warning sign.
- RI-J/QFMM distribution.
- Any distribution of `excgrid`'s grid work — a real future question once Stage 9/10
  have landed, not designed here.
- Anything beyond the Fock build itself, per the master plan's own original scope
  boundary for this stage.

---

## Module bootstrap — concrete edits

```
# Top-level CMakeLists.txt / vcpkg manifest — new compiled Boost component,
# following the project's own established per-consumer rule:
find_package(Boost CONFIG COMPONENTS mpi REQUIRED)
```

```
# backend/ — ExecutionContext lives here, alongside the existing CudaTag
# execution-relevant concept (SyclTag retired with the SYCL stub, by the GPU-seam
# retirement record)
# (its scope: an MPI communicator owner, nothing more yet):
backend/include/qcx/backend/execution_context.hpp   # new
backend/src/execution_context.cpp                    # new
```

```
# A new dispatcher component — home not fully decided here (backend, alongside
# ExecutionContext, is the likely fit given it's an execution-coordination concern
# rather than an integrals-specific one, but worth confirming against this
# project's own module-boundary conventions before committing):
backend/include/qcx/backend/dispatcher.hpp           # new — the dispatcher shape the
                                                     #   granularity decision names
backend/src/dispatcher.cpp                            # new — StaticDispatcher only
```

```
# integrals/src/fock_build.cpp — DirectJkFockBuilder's batch loop wrapped with
# the dispatcher + MPI reduction, per the granularity decision. Concrete diff not
# sketched here — needs the actual current loop structure examined closely before
# editing, which this pass didn't do (see exit checklist).
```

---

## Stage 13 exit checklist

- [ ] The MPI smoke test (a trivial collective) passes on the actual Windows/MSVC
      target — confirmed, not assumed from niedoida's own (Windows-incomplete)
      precedent.
- [ ] The static dispatcher correctly partitions and exhausts a range across
      multiple simulated/actual ranks, with a regression test.
- [ ] The distributed `DirectJkFockBuilder` lands. The existing screening and
      contraction code is confirmed unchanged — a diff review, not just "tests pass".
- [ ] Multi-rank results agree with the existing single-process builder within
      this project's own established tolerance conventions, at 2+ rank counts.
- [ ] The phase status summary updated (`docs/phase2/steps_summary.md`).
- [ ] A decision record written for the `ExecutionContext` scoping decision and
      the static-first sequencing decision, with the niedoida Windows finding cited as
      the explicit reason. Both are real, disputable calls worth a reviewer's sign-off.
- [ ] Before this stage is picked up: actually read `integrals/src/fock_build.cpp`'s
      current batch-loop structure in full before attempting the distributed-builder
      edit. This pass did not do that — the plan reasons about the loop from its
      documented contract, not its literal code.
