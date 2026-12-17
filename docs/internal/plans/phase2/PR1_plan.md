# The first pull request — implementation plan

## This pull request is COMPLETE AND MERGED — the record, 2026-09-22

**Its work is finished and its pull request is MERGED.** It landed on `origin/main` as the single
**squash** commit **`217ecbd4`** — *"Add the functional contract, analytic derivatives and the
response layer (#1)"* — whose parent is `55b9a825` (the `v0.1.0` tag). The branch carries the same
work as one commit, `53223187`, cut from the same parent; **the two trees are not identical**, so
**the squash commit is the record and the branch commit is not.**
The two libraries it depends on are merged into their own mains, and the squash commit records both
at the commits that are actually on those mains: `external/excgrid` at **`440f97d`** (that
repository's own pull request #1, pin bumped from `3c551d8`) and `external/boys` at **`007c5dd1`**.
**Nothing in the sections below is a plan any more — they are the record of what was built, and this
block is its outcome.**

**It was squash-merged, and that is why the ordinary check says otherwise.** `217ecbd4` is a single
commit on `main` with one parent and no merge parent, so the branch's ancestry is not preserved, and
`git merge-base --is-ancestor myamlak/phase2-pr1 origin/main` answers **no** — measured on this
machine, 2026-09-22. **That is an artefact of the squash and not evidence that the work is
unmerged.** Read the commit's content (`git show 217ecbd4`, or `git diff 55b9a825 217ecbd4`) and not
the branch graph.

**This is not "pull request 1" in `phase2-work-plan.md`'s numbering, and the collision is worth
naming once.** That document's row 1 is the *previous phase's* loose ends alone; its row 2 is the
contract and meta-GGA. This pull request carried both, plus the grid's derivatives, the integral
derivatives, the response solver, the harmonic interface and the memory measurements — so the
loose-ends work did **not** land as a separate pull request that merged first (`git log 55b9a825..217ecbd4`
is one commit, and it is this one). Read "the first Phase 2 pull request" as this document's object,
which is the phase's **second** change under the work plan's numbering.

### What it closed, with the measurement that closed it

| Block | The number |
|---|---|
| The functional contract | The component table and schema, with every functional passing at least one named exact condition |
| The grid's derivatives | Computed and exposed, with the provider reachable through a public door for the first time |
| The integral derivatives | **3.294e-12** at first order and **4.889e-10** at second, against a 1e-7 bar — and 1e-8 for the one-electron classes |
| The exchange-correlation gradient | **2.362e-10** Ha/Bohr against a 1e-8 bar, net force 3.005e-15, and the energy-path-versus-gradient-path line **exactly zero** |
| The response solver | The matrix-free orbital-Hessian action and its preconditioner, in its own module |
| The harmonic interface | The six conventions asserted one test each |
| D4 dispersion | **0.997913** of its published reference value |
| The memory measurements | Six numbers, each with its fixture |

### Every lane, and how it ended — read against `217ecbd4` and the two mains

**The lane names below are §7's.** The pull-request count in §1 (three, across two repositories)
did **not** hold: the previous phase's loose ends (§6's lane Z, which §1 and §7 gave its own pull
request merging first) were folded into this one instead, and the library's half landed as
`external/excgrid`'s own pull request #1 (`440f97d`), whose pin this commit bumps. So the shape at
the end was **two changes, not three**, and `git log 55b9a825..217ecbd4` is a single commit.

| Lane | Ended | On what |
|---|---|---|
| **The contract** *(coordinator, not a lane)* | **Done** | The component table and schema in `external/excgrid`; every functional passing at least one named exact condition |
| **Z** — the previous phase's loose ends | **Done, folded in** | Not its own pull request: the `eri_store` seam increment (schema 38, presence rule moved), the `guess.type` refusal, the device-identity axis (schema 39) and the reference-build footprint cases are all inside `217ecbd4`. `enforce_certified_bound`'s demotion was handed forward and is not in it |
| **B** — the integral derivatives | **Done** | The one-electron tier at 1e-8 and the four-index ERI path at **3.294e-12** / **4.889e-10** against 1e-7; the derivative-aware screening |
| **B2 / B3** — the two-electron and approximate forks | **Done as one** | The fork happened but both halves landed together with lane B; the derivative entry points are **internal** (`integrals/src/internal/md_derivative.hpp`, `md_eri_derivative.hpp`), which is the public-surface gap below |
| **C** — the response solver | **Done** | The `response` module (the module decision §10.2 owed), the HF orbital-Hessian action, the diagonal preconditioner, the iterative solver with its reuse state |
| **D** — the harmonic interface | **Done** | `molecule/include/qcx/molecule/harmonic.hpp`, with the six conventions asserted one test each |
| **E** — D4 dispersion | **Done** | `external/excgrid`'s D4, at **0.997913** of its published reference value |
| **F1 / F2** — the grid's derivatives | **Done** | Computed, and exposed through a public door for the first time; `external/excgrid`'s `grid_derivatives.hpp` |
| **G** — the hand-written meta-GGA reference | **Done** | `external/excgrid/src/meta_gga_reference.cpp`, kept reachable beside the generated kernel |
| **H** — the generator | **Done, partly** | The meta-GGA emission landed (`xc_defs/tau_x.ey` → `generated/tau_x.cpp`); the **second-derivative tier covers one functional of twenty-four** |
| **I** — the exchange-correlation gradient | **Done** | Assembled and accepted at **2.362e-10 Ha/Bohr** against a 1e-8 bar, net force 3.005e-15, consistency line exactly zero |
| **M** — the memory measurements | **Done** | The six numbers below, each with its fixture |

**Which milestone numbers these close, in `phase2-work-plan.md`'s count.** That document numbers
milestones rather than lanes, and it is **superseded as an ordering** but remains the phase's
progress unit. Read against its table: the contract is **Milestone 1**, D4 is **Milestone 2**, the
integral derivatives and the response solver are **Milestone 3**, the functional derivative layer is
**Milestone 5** in part, harmonic frequencies are **Milestone 8** in part (the interface's shape, not
the frequencies), and the scaling measurements are **Milestone 10**. **Milestone 0 is not closed** —
it is the loose ends' own count, and lane Z landed three of its four families with one handed
forward.

### What it did NOT close, stated rather than implied

**As this pull request closed.** Each bullet keeps the standing it had at `217ecbd4`, and carries
the standing it has on **2026-09-22** beside it, because three of the five have moved since.

- **The three-centre resolution-of-identity derivative path** — not started. It is the next
  pull request's largest piece, and its route has since been settled by consult.
  **2026-09-22: the route changed and part of the work arrived by the new one.** `ab4bde7c`
  differentiates the RI Coulomb energy **through its fitting coefficients**
  (`integrals/include/qcx/integrals/ri_gradient.hpp`) rather than through a three-centre integral
  derivative tier, which the header states does not exist. **The path itself is still not started,
  and the surface it would live on is still absent.**
- **The functional second-derivative tier** — one functional of twenty. Every other name answers
  a capability refusal rather than a matrix of zeros.
  **2026-09-22: still one functional, and the count is twenty-four, not twenty** — the registry
  (`external/excgrid/src/kernels_registry.cpp`) ships `kRegistry` as an array of 24 and only
  `tau_x` carries a non-empty `SecondDerivativeMask()` at the committed revision `440f97d`.
- **The pair-bound producer** the derivative-aware two-electron screen multiplies — the product
  rule and the filter are in; the pair numbers are still the caller's.
  **2026-09-22: CLOSED.** `ComputeTwoElectronPairBounds` /
  `integrals/include/qcx/integrals/screening.hpp` now produce the per-pair bounds, with
  `integrals/tests/screening_pair_bounds_test.cpp` as the gate.
- **No input key asks for a gradient**, so the exchange-correlation gradient is reachable only
  from a test. **A density-functional run may be in the same position** — the code paths appear
  wired and nothing has proved it end to end.
  **2026-09-22: CLOSED, both halves.** `properties.xc_gradient` is a real input key
  (`io/include/qcx/io/run_input.hpp`, result block at schema **40**), the Kohn-Sham composition
  assembles the gradient when a run asks for it, an unhonourable request is refused by name, and
  `driver/tests/ks_input_file_test.cpp` runs the lane from an input file on disk.
- **D4's remaining 0.2 percent** tracks geometry the source publication does not print.
  **2026-09-22: unchanged.**

### Defects found on the way, and every one was silent

Nine in total, across four blocks. They share a shape: **each produced a smooth, plausible, wrong
number and none crashed.** The sharpest is a first-derivative operator set exactly twice the
correct size, where **the energy value pin passed the whole time.** A consult later named the
pattern: the differentiation was right in every case and **the error was always in what the
differentiated object was contracted with.**



This is the lane map for the first pull request of Phase 2. It says what lands, who owns which
files, what each lane's first commit is, **what tests each lane must pass**, what each lane is
accepted on, and what tells us a lane is going wrong before it has gone wrong.

It is written to be briefed from. A lane reads its own section and the shared sections — *Where
work must be serialised*, *How the work is spread*, and *Risks with their early signals* — not the
whole file.

**It is the second version.** The first was written before four consults were absorbed, and three of
them changed the shape: the contract became a schema rather than a set of fields, its per-point
result became a contraction rather than a matrix, the grid lane split in two, and the parallelisation
consult named the falsely parallel pair the first version had missed.

---

## 1. The shape: three pull requests across two repositories

Measured at this revision:

- Three of the workstreams live in **the functional library's own repository** (`external/excgrid`,
  a submodule pinned at `3c551d8`, its `v0.1.2` tag).
- The rest live **here**.
- `boys` and `bladawiec-external` are cut and ready; if nothing in them changes they carry no pull
  request and their branches are abandoned.

| # | Repository | What it carries |
|---|---|---|
| 1 | `bladawiec` | The previous phase's loose ends only. **Merges first.** *Did not: see the outcome note under this table.* |
| 2 | `excgrid` | The contract, the grid's derivatives, D4. |
| 3 | `bladawiec` | The integral derivatives, the response solver, the harmonic interface, the memory measurements, and **the pin bump** onto the library's new tag. |

**Outcome, 2026-09-22, and it is not the shape above.** Row 2 landed as `external/excgrid`'s own
pull request #1, `440f97d`. Rows 1 and 3 landed **together**, as the single squash commit
`217ecbd4` on `origin/main` — so the loose ends did not merge first, they merged with everything
else, and `git log 55b9a825..217ecbd4` is one commit rather than three. The pin bump row 3 owed is
in that commit.

**The branch, created 2026-09-20.** All four repositories carry `myamlak/phase2-pr1`, cut from their
own remote top, and each is checked out on it:

| Repository | Cut from |
|---|---|
| `bladawiec` | `55b9a825` |
| `boys` | `a45ddaf` |
| `excgrid` | `3c551d8` |
| `bladawiec-external` | `9063934` |

**A lane working in `external/excgrid` is already on that branch**, so a commit lands on it. The
library's work ends in a **new tag** (`v0.1.3`), because the pin has always been a tag and the
contract's own change procedure is a new version of the document plus a release-tag bump.

---

## 2. What lands, and what each block can do at the end

| Block | What it can do that it cannot do now | Closes on |
|---|---|---|
| **The contract** | A meta-GGA can be written and evaluated; the derivative tiers have their slots and their shape reserved rather than added later | The shipped functionals reproduce their energies and first derivatives through the schema; the round-trip and refusal tests (below); the identifier query matches the table |
| **The grid's derivatives** | The grid's own motion under a nuclear displacement exists, to second order, and is reachable through the interface | Finite-difference agreement for coordinates and weights on a small molecule, and the grid-motion term checked against displaced-geometry energies |
| **The integral derivatives** | The analytic nuclear-coordinate derivatives of the one- and two-electron integrals exist | 1e-8 for overlap, kinetic energy and nuclear attraction; 1e-7 for the two-electron and approximate paths; the screening checkpoint |
| **The response solver** | The solver the second derivative sits on exists, and reuses its previous answer | Finite-field self-consistent comparison on a hydrogen molecule; the reuse test; the small-gap fallback |
| **D4 dispersion** | The second dispersion form, beside the D3 that ships | Published reference energies for both terms; the internal gradient, decay, invariance and refusal checks |
| **The harmonic interface** | The conventions are fixed on paper and proved on a stub | The five stub checks, with the cubic and quartic constants against their analytic values |
| **The memory measurements** | The numbers the contract freeze needs, counted rather than assumed | Six named measurements, each reported as a number |

---

## 3. What deliberately does not land

- **The device path.** It waits on the library being fully landed. **Its layout does not wait** —
  it is part of this pull request's contract (see §4).
- **The double-hybrid seam.** It is declared against the contract; the correlation mathematics is a
  later phase's.
- **Property derivatives.** Out of the phase by ruling: the phase differentiates the *energy*.
- **Second-derivative integrals.** They need the first-derivative recurrence to exist first.
- **The generator, the meta-GGA reference functional, and the consumer-side assembly of the
  exchange-correlation gradient.** Wave 1 and 2, blocked behind the freeze.
- **Distribution, the planner, property coverage and restricted open-shell.** Each is its own block.

---

## 4. The contract — the one thing that is not a lane

**This is not lane work** (parallelisation consult, 2026-09-20). The freeze "requires negotiation
between the library and its consumers, judgment about what belongs in the frozen interface, and
knowledge of both repositories. A lane can draft a proposal, but the coordinating session must
resolve the contract. **The coordinator should own the final contract commit.**" A lane may draft;
a lane may implement the mechanical parts; **the design and the commit are the coordinating
session's.**

### 4.1 Why it is a schema and not a set of fields

The consult's finding, recorded at `.claude/lane-status/q114-contract-reservation-answer.md`:

> **The contract is not one thing crossing the boundary. It is four** — the per-point functional
> partial derivatives, the grid's geometric derivatives, the execution model for host and device,
> and optional providers. **The version rule as written governs only the first of the four.** And if
> the device memory layout is frozen before the schema is designed, every later field addition is
> an ABI break, so "adding a field is a minor release" is true on paper and false in practice.

### 4.2 What it carries

**The input side.** A fixed capacity of **32 identifiers**, today's seven keeping positions 0–6 in
the order they arrived in. Positions 7–31 are reserved with **fixed meanings from the moment the
schema is frozen**:

| # | | # | | # | |
|---|---|---|---|---|---|
| 0 `RHO_A` | | 11 `JZ` | | 22 `SIGMA_MX_MZ` |
| 1 `RHO_B` | | 12 `RHO` | | 23 `SIGMA_MY_MY` |
| 2 `SIGMA_AA` | | 13 `MX` | | 24 `SIGMA_MY_MZ` |
| 3 `SIGMA_AB` | | 14 `MY` | | 25 `SIGMA_MZ_MZ` |
| 4 `SIGMA_BB` | | 15 `MZ` | | 26 `TAU_0` |
| 5 `TAU_A` | | 16 `SIGMA_RHO_RHO` | | 27 `TAU_X` |
| 6 `TAU_B` | | 17 `SIGMA_RHO_MX` | | 28 `TAU_Y` |
| 7 `LAPL_A` | | 18 `SIGMA_RHO_MY` | | 29 `TAU_Z` |
| 8 `LAPL_B` | | 19 `SIGMA_RHO_MZ` | | 30 `SPARE_30` |
| 9 `JX` | | 20 `SIGMA_MX_MX` | | 31 `SPARE_31` |
| 10 `JY` | | 21 `SIGMA_MX_MY` | | |

**The output side is a contraction, not a matrix.** The consumer never receives the second-derivative
matrix; it receives the matrix *contracted* with a vector, or accumulated into its own array. The
memory consult's arithmetic is the reason: the full matrix is 2048 bytes per grid point at 16 active
components, against 128 for the contraction — **a sixteen-fold reduction** — and *its* derivative
with respect to nuclear positions would be 614 GB at a million points and a hundred atoms, which is
why it "must never be stored per point". **A debug-only materialisation path stays** — one point, or
a small batch — because otherwise a functional author cannot test a kernel by looking at it.

**The first-derivative array is sized by the live slots, not by the capacity.** The capacity of 32
is a promise about the future, an allocation it is not: 56 bytes per point at seven active, against
256 for the full width.

**The grid's geometric derivatives get their own interface**, declared here and filled in later: the
first and second derivatives of each grid point's coordinates and weight with respect to nuclear
position, with the owning-atom index and the mapping into the global nuclear-coordinate array.

**The device execution model is in the freeze.** The batched evaluation over device pointers, the
array layout, the alignment, the active mask, the host fallback, **the stream handle, the workspace
handle and a context handle** — none of which can be added afterwards without changing every
signature.

**The version and the mask travel with every value.** And **units are a convention of the table, not
data in every value**: one fixed unit per identifier for the life of the major version, with the
device layout holding doubles and the mask only.

**A generic capability query and a provider seam**, so the double-hybrid provider can be declared and
refuse by name, and so that a capability can be added later without adding a virtual method to an
abstract class every implementor has already built against.

### 4.3 The promise it makes, which is weaker than the one on paper

> Within a major version, a **minor** release may activate reserved identifiers up to 32, add new
> optional capabilities, and add functionals that use only reserved identifiers. It may **not**
> change any identifier's meaning, reorder the table, raise the second-derivative active limit above
> 16, or require a consumer to understand a new spin representation. Anything beyond that is a
> **major** release.

"That is weaker than 'adding a field is always a minor release'. **It is also true.**"

### 4.4 The tests the contract must pass

| # | Test | What it asserts |
|---|---|---|
| C1 | **The adapter pin** | Every shipped functional reproduces its current energy and first derivatives through the new schema, **bit-identical against recorded values**. A moved number fails loudly. |
| C2 | **The round trip** | A value carrying the version and the mask survives a host call and a device call; the stream handle, the workspace handle and the context handle arrive where they should; the host fallback produces the same numbers. |
| C3 | **The active-only size** | The per-point storage is sized by the live count, not the capacity — asserted in bytes, not by inspection. |
| C4 | **The capability query** | The version, the identifier count and the per-identifier description (numeric identifier, name, unit, description, flags) are reachable and match the frozen table. |
| C5 | **Composition** | `+`, `+=` and scalar `*` still compose over the new shape, and a weighted sum of two functionals equals the functional of the sum. |
| C6 | **The unit convention** | Each identifier's unit is stated once in the table; a unit disagreement between the two sides is **refused, never converted**. |
| C7 | **The five refusals** | Each of these **refuses by name**, one test each: an unsupported capability; a missing provider; **an exhausted capacity** (more than 32 inputs, or more than 16 second-derivative components); a version mismatch, including an active identifier the consumer does not know; an unsupported combination, such as a noncollinear functional against a collinear mask. |
| C8 | **Zero is correct in exactly one case** | An identifier **outside** the mask reads exactly zero; an identifier **inside** the mask whose derivative cannot be computed **refuses** rather than returning zero. This is the test that answers "a silent fallback to zeros is exactly how a wrong Hessian looks plausible". |

### 4.5 The first commit, and its size

**The schema, and it cannot be split.** The identifier table; the output shape with the contraction
and the debug materialisation path; the version and mask in every value; the batched device
evaluation carrying the stream, workspace and context handles; the grid-derivative interface
declaration; the capability query; the provider seam. Together with a null kernel for host and
device, the tests above, and a **temporary adapter** so every shipped functional keeps working.

**The packet is deliberately minimal** — the consult is explicit that the freeze should be the
smallest interface the first consumer needs, committed early, rather than the whole table in full
generality committed late. **A minimal freeze committed early unblocks every consumer lane; a
complete freeze committed late does not.**

**And one obligation that removes a collision for everyone else in this repository:** this work
writes the library's top-level build file with **placeholder subdirectory entries for the grid
derivatives and for dispersion**, so those lanes add their own build files and never touch the top
one.

---

## 5. Where work must be serialised

Everything else is parallel. Three things are not.

### Serial 1 — the contract freeze, before any consumer or exposure work

**What it is true of, corrected by the parallelisation consult.** "The contract is frozen before
either side writes code" holds for the **exposure** step and for consumer code that compiles against
the headers. **It is not a gate for the mathematics or the kernels**: the grid derivatives'
computation, the analytic derivative kernels, the response solver's electric-field case, D4, the
harmonic interface and the memory measurements all proceed without it.

**Which is the argument for freezing early rather than completely.**

### Serial 2 — the derivative-aware screening, before two paths are *declared ready*

Screening drops integrals whose *value* is small. A derivative can be large where the value is
small, so a rule written for energies silently drops integrals the gradient needs.

**Where this gate sits was corrected, and the first reading of it was too strong.** The analytic
derivatives of overlap, kinetic energy and nuclear attraction can be written and checked **with no
screening at all**. The real dependency is narrower: screening must land before the two-electron and
approximate paths are **declared production-ready for gradients**. They are developed behind a flag
and accepted once it lands.

### Serial 3 — the freeze commit as the synchronisation point

Every implementation lane rebases on the contract-freeze commit and commits only to its own files.
**No three lanes share one branch.** The coordinating session merges.

---

## 6. How the work is spread

**This section and §7 are the plan as it was executed, and the `Ended` column added to the table
below is its outcome — not a new schedule.** The pull request is merged (`217ecbd4`), so no lane here
is live or queued and nothing below is to be briefed from.

Three principles, applied in order:

1. **Everything that does not need the freeze runs beside it.** The freeze blocks exposure and
   consumer code, not computation. Every lane below marked "needs nothing" is genuinely independent
   and starts on the first day.
2. **The longest jobs start first.** The grid's derivatives are three to five weeks; the response
   solver is two to four. Both would sit idle behind the freeze under a naive ordering.
3. **Ownership is by file, and collisions are designed out rather than managed.** The library's
   top-level build file is written once by the contract work, with placeholders; the driver in this
   repository is the coordinator's; a structure two lanes share is defined by the coordinator before
   either starts.

**The result: seven lanes in this pull request on the first day, plus the loose ends in its own
— eight live, which is the pool exactly.** The owner kept six after the consult recommended four,
then added the memory measurements as a seventh; the cadence was settled instead of the count:
**each commit is reviewed as it arrives, not in a batch.** *Written before execution, 2026-09-20;
all eight ran, and the loose ends' eighth lane landed inside this pull request rather than ahead of
it (see §1's note).*

**And the search for more parallelism was made and came back with two findings rather than two
lanes.** The grid lane's obvious split is false (the coordinate derivative is nearly trivial once
the points are per-atom; the weight derivative is the whole job), and D4's does not exist (the
three-body term needs the two-body term's damping machinery). **The extra parallelism is in wave 1,
where the integral lane forks into its two big paths** — and that fork is real, because the two
paths share no file and no acceptance once the screening is in.

| Lane | Repository | Day one? | Kept busy | Ended |
|---|---|---|---|---|
| The contract *(coordinator, not a lane)* | library | yes | the whole first wave | **done** |
| **B** — the integral derivatives | here | yes | 2–4 weeks | **done** |
| **C** — the response solver | here | yes | 2–4 weeks | **done** |
| **D** — the harmonic interface | here | yes | days | **done** |
| **E** — D4 dispersion | library | yes | short | **done** |
| **F1** — the grid's derivatives, computed | library | yes | 3–5 weeks | **done** |
| **M** — the memory measurements | here | yes | days | **done** |
| **Z** — the loose ends *(`own pull request, merges first` — did not: folded in)* | here | yes | short | **done, folded in** |
| **F2** — the grid's derivatives, exposed | library | after the freeze | the exposure | **done** |
| **G** — the hand-written meta-GGA reference | library | after the freeze | days | **done** |
| **B2** — the two-electron derivative path | here | after B's recurrence and the screening | the larger of the two forks | **done, with B** |
| **B3** — the approximate path's derivatives | here | after B's recurrence and the screening | the smaller fork | **done, with B** |
| **H** — the generator | library | after G | the largest library item after F1 | **done, tier one-wide** |
| **I** — the exchange-correlation gradient, assembled | here | after F2 and H | the join | **done** |

**Wave 1 is therefore four lanes wide where the first version of this plan had two** — the grid
exposure, the meta-GGA reference, and the two integral forks — with lane C still running beside
them. That is the widest the middle of the pull request gets, and it is the point at which the
forked integral paths pay for having been kept in one lane on the first day: they could not have
forked before the recurrence existed.

**The four jobs that are not one-build lane work** (parallelisation consult): the contract freeze
(the coordinator's); the grid derivatives' exploration, which needs finite-difference iteration; the
generator, which needs exploratory code generation; and the response solver's reuse tuning, which
needs measurement. **Those get agents with a build loop, or the coordinating session does the
exploratory part directly.**

---

## 7. The lanes

> **SPENT — do not schedule from this section.** This is the record of how the first pull request
> was organised, and that pull request is merged (`217ecbd4`). Every lane below ended as the `Ended`
> column in §6 says. **The order to schedule work against is `phase2-master-plan.md`'s sequencing
> notes**, which reconcile four live orderings and name this one *spent* in their standing table;
> this section states no order of its own that competes with that line.

### Wave 0

---

#### Lane Z — the previous phase's loose ends *(separate pull request, merges first)*

**Owns:** `driver/src/run_driver.cpp`, `io/src/parse_input.cpp`, `integrals/tests/footprint_test.cpp`.

**Must not touch:** anything another lane owns. This pull request merges before the others start, so
it is alone in the tree.

**Three items:** the seam wiring the refusal announces, on the grant path, plus the record payload
on the next free schema number — **taken at execution from the tree, not from this plan**, because
it has moved twice already; the four knob-conformance items, each closing with a resolution point, a
refusal by name, or a record field; and the compile failure in the integral tests under the
reference build.

| # | Test | What it asserts |
|---|---|---|
| Z1 | **The wiring is honoured end to end** | A run that asks for the combination gets its result **through the seam**, not around it |
| Z2 | **The unwired combination is refused by name** | The refusal text names what is missing — and its call site is one that a single-line search can see |
| Z3 | **Each conformance item** | One test per item: a refusal by name, or the field present in the JSON result |
| Z4 | **The compile failure is gone** | `qcx-integrals-tests` builds and its footprint cases pass under the reference build |

**Commands.** `python tools/check_binary_freshness.py --exe <tree>/driver/qcx-driver-tests.exe
--json`, then `qcx-driver-tests.exe --gtest_filter=<the new cases>`; and the same pattern for
`qcx-integrals-tests.exe`. A result is believed only when the binary is newer than every source
edited.

**Not this lane's:** the two timed items. They run on the close's own clean machine and book
windows; a pull request carrying them could not merge until a three-hour quiet stretch with at least
12 GB free memory and 28 GB free disk happened.

---

#### Lane B — the integral derivatives

**Repository:** this one. **Owns:** `integrals/include/qcx/integrals/**`, `integrals/src/**`,
`integrals/tests/**`. **Needs nothing.** Starts on the first day.

**Must not touch:** `grid/`, `scf/`, `driver/`, `linalg/`, the library.

**First commit:** the cheapest end-to-end slice that proves the recurrence path — the analytic
derivatives of overlap, kinetic energy and nuclear attraction, **for one atom pair**, with its test.

| # | Test | What it asserts | Threshold |
|---|---|---|---|
| B1 | **One atom pair, analytic against finite difference** | The recurrence path is right before anything is built on it | **1e-8** |
| B2 | **Each family, analytic against finite difference** | The full set, per family | **1e-8** for overlap, kinetic, nuclear attraction; **1e-7** for the two-electron and approximate paths |
| B3 | **The screening checkpoint** | An integral whose **value is below the screening threshold and whose derivative is large survives the screening** | The integral is present in the screened set |
| B4 | **The recurrence takes an order** | Asking for order 1 gives the first derivative, and the interface accepts a higher order without a second function beside the first | The call shape, asserted |
| B5 | **No energy moves** | The screening change does not shift any existing energy — the existing integral suite is the regression | Every existing expectation unchanged |

**Then, in order:** the derivative-aware screening; the two-electron derivatives; the approximate
path's derivatives. **B2 for the last two is where the screening gate bites** — they are written
behind a flag and **not accepted for gradients until B3 passes**.

**And this lane opens into two where the work actually forks.** Once the recurrence and the one-
electron path exist, **the two-electron path and the approximate path are independent of each
other** — different source files, different fixtures, and no shared acceptance once the screening is
in. They become **lane B2** and **lane B3** in wave 1, running beside the grid exposure and the
meta-GGA reference. **That is the single place the plan gains parallelism after the first day**, and
it is real rather than nominal because the two paths do not touch one another's files.

**Must read before briefing:** `integrals/src/internal/md_engine.hpp` and its neighbours
(`md_vrr.hpp`, `md_hermite.hpp`, `md_one_electron.hpp`, `md_vrr_3c.hpp`) — the proven pattern this
extends.

**Early signal:** the existing recurrence turns out to be nested per order rather than taking one.
Then the first commit is **a refactor with no new functionality**, every existing test must still
pass, and nothing else in this lane starts until it does.

**Size:** 2–4 weeks.

---

#### Lane C — the response solver

**Repository:** this one. **Needs nothing** — it is built on synthetic matrices. Starts on the first
day.

**Owns:** the module the solver lands in. **That placement is an open decision** (§10): the vendored
`linalg` seams, a new `response` module, or a split. Until it is taken the lane touches only its own
new files.

**Must not touch:** `integrals/` (lane B), `grid/`, `scf/`, `driver/`.

**First commit:** the orbital-Hessian action for the Hartree–Fock case plus the diagonal
preconditioner, with its test.

| # | Test | What it asserts |
|---|---|---|
| C1 | **The finite-field check** | H₂/STO-3G: the computed orbital response equals the same quantity obtained by running self-consistent field calculations in a small applied electric field. The anchor is pre-agreed — it is the donor plan's own unit test. |
| C2 | **The preconditioner earns its place** | The diagonal preconditioner reduces the iteration count against no preconditioner on a synthetic system |
| C3 | **The small-gap fallback** | A synthetic multiple-right-hand-side system with a small gap converges where the plain preconditioner stalls |
| C4 | **The reuse test — the one that matters** | A second solve against a slowly changing operator **reuses** the orbitals, the density, the convergence history and the previous solution vectors. Asserted as a **cost or a counter**, not as a returned number: a test that checks only the value cannot see a stateless implementation. |
| C5 | **The synthetic suite** | The whole linear algebra on made-up matrices, before any chemistry exists |

**Then:** the small-gap fallback, several right-hand sides, and the reuse discipline.

**Early signal:** the interface is stateless in practice — the symptom is a sweep that is unusable
rather than wrong, which is why only C4 catches it.

**Size:** 2–4 weeks.

---

#### Lane D — the harmonic interface's shape

**Repository:** this one. **Needs nothing.** The cheapest lane, and it guards the riskiest
conventions.

**Owns:** one new header in a low-level module — low enough that the response layer can implement it
and the anharmonic layer can use it without breaking the dependency order — plus one test file, and
its build entry.

**Must not touch:** anything another lane owns. This lane adds files; it changes none.

**First commit, and it is the whole first step:** the geometry type, the result structure, the
request flags and the interface; a stub over an analytic potential with known quadratic, cubic and
quartic terms; and the test below.

| # | Test | What it asserts |
|---|---|---|
| D1 | **Build and diagonalise** | A known Hessian is mass-weighted, diagonalised, and both transformations are built |
| D2 | **They are inverses** | The two transformations are inverses **on the vibrational subspace** |
| D3 | **The zero-displacement case** | At zero displacement the stub returns the equilibrium energy, a zero gradient, and the same Hessian |
| D4 | **The round trip through the coordinates** | Displace along one normal coordinate, convert to Cartesian, ask the stub for energy and Hessian, convert back |
| D5 | **The constants come out right** | The finite-difference cubic and quartic constants match the analytic potential's |
| D6 | **The conventions, one assertion each** | The mass unit; the displacement sign; the coordinate ordering (by atom against by direction); the mode normalisation; the mode phase; and the representation of an imaginary frequency. **Each is asserted explicitly rather than left implicit**, because every one of them is silently wrong when it changes and produces plausible numbers rather than an error. |

**The point of the lane, in the design's own words: "prove the shape, not the power."**

**Size:** days.

---

#### Lane E — D4 dispersion

**Repository:** the library. **Needs nothing at all.** Starts on the first day.

**Owns:** `external/excgrid/include/excgrid/dispersion.hpp` or a new `d4.hpp` beside it,
`external/excgrid/src/d4.cpp` and its parameter tables, `external/excgrid/tests/d4_test.cpp`, and
**its own build file**. **D3 already ships** (`src/d3.cpp`, `tests/d3_test.cpp`, six green cases)
and is not this lane's to change except where D3 and D4 share a caller surface.

**Must not touch:** `kernel.hpp` or any interface header (the contract), the grid sources (lane F1),
`xc_defs/`, `generated/` (lane H), the top-level build file.

**First commit:** the two-body term with the published damping, and its test.

| # | Test | What it asserts |
|---|---|---|
| E1 | **The two-body term against published values** | Reference energies from D4's own paper or its program's test set, for a named fixture, **typed in with their citation** |
| E2 | **The three-body term against published values** | Likewise |
| E3 | **The analytic gradient against a central finite difference** | The coordinate gradients, as D3 already does |
| E4 | **The decay shape** | The expected inverse-power fall-off with distance |
| E5 | **Translation invariance** | Moving the whole molecule changes nothing |
| E6 | **The gradient sums to zero** | No net force from the correction |
| E7 | **The parameter lookup, and the refusal** | The preset table resolves by method family, and an element outside the table is **refused by name** |
| E8 | **The caller surface** | The key that selects D3 against D4 resolves correctly, and an unknown key is refused by name |

**Why the external reference is published values and nothing else.** The machine cannot obtain one:
the pinned reference library carries no dispersion module, `pip install` is refused by the
environment, and the isolated-install fallback fails because there is no `ensurepip`. **And the
read-only reference implementation beside this project is not to be used as an oracle either** —
the option of building and running it was put to the owner and refused. If the published values turn
out not to cover a fixture this project needs, that is a new question, not a licence to run
something.

**Size:** one file and one test.

---

#### Lane F1 — the grid's derivatives, computed

**Repository:** the library. **Needs nothing.** Starts on the first day.

**This is the largest packet in the pull request** — three to five weeks — and the reason the pull
request is shaped this way. Its own plan says it has no dependency on the integral derivatives, and
the parallelisation consult confirmed the second half of that: **the computation needs no contract
either.**

**And it is deliberately not split further, because the obvious split is false.** The obvious cut is
between the point's coordinate derivative and its weight derivative. Read against the code, that cut
does not exist: **grid points are built per atom** — a radial set per atom times the angular set —
so moving an atom translates its own points and does nothing to any other atom's, which makes the
**coordinate derivative nearly trivial**. **The weight is the whole job**: the Becke partition
computes each point's weight from its distance to *every* atom, which is also why the derivative is
O(atoms) per point. Splitting there would make one almost-empty lane and one enormous one, and the
enormous one is the critical path.

**Owns:** a new grid-derivative computation directory under `external/excgrid/src/`, its tests, and
**its own build file**. Never the top-level one.

**Must not touch:** `kernel.hpp` or any interface header (the contract), the top-level build file,
the CI test registry, `src/d3.cpp` or `src/d4.cpp` (lane E), `xc_defs/`, `generated/` (lane H).

**First commit:** the partition's weight derivative for one atom pair, with its test.

| # | Test | What it asserts |
|---|---|---|
| F1.1 | **One atom, one point: the coordinate** | The derivative of a grid point's coordinate with respect to nuclear position, against a central finite difference |
| F1.2 | **One atom, one point: the weight** | The derivative of its weight, likewise |
| F1.3 | **A whole block** | The same over a full block, with the block's totals checked as well as individual points |
| F1.4 | **The second derivatives** | The second derivative of the coordinate and of the weight, against finite differences |
| F1.5 | **The grid-motion term, second order** | **One molecule's grid-motion term against energies at slightly displaced geometries.** This is the acceptance, and it is the test that proves the extension is sufficient **at second order**, not only at first. |
| F1.6 | **The trimming is differentiable, or it fails loudly** | A displacement sweep in which no point switches on and off — or, where one does, an explicit signal. **A point switching in and out as the geometry changes makes a finite-difference Hessian wrong in a way nothing else catches.** |
| F1.7 | **The measurements the contract freeze needs** | Recorded as numbers in the lane's own record: the derivative's cost per point, its scaling with the atom count, and the block's working-set size. **The Becke weight derivative is a hidden multiplier** — if each point's weight derivative depends on every atom, the array is O(atoms) per point, and this is where that is measured rather than assumed. |

**If it needs a new identifier in the contract, it asks the coordinator for one** rather than editing
a header. That request is the one serial cost the split leaves, and it is small and controlled.

**Early signal:** the partition's derivative turns out not to factor per atom — the whole-partition
derivative would then be needed rather than a per-atom correction, which changes the shape of the
work and is worth finding at the first commit rather than the last.

**Size:** 3–5 weeks. **This lane should be given an agent with a build loop**, not a one-build lane:
it needs finite-difference validation and iteration on the trimming rule.

---

#### Lane M — the memory measurements

**Repository:** this one. **Needs nothing.** Starts on the first day. **Days, not weeks** — and it
feeds the contract freeze, which is why it runs beside it rather than after.

The memory consult named six things to measure **before the interface is frozen**, and its last
instruction was that "theoretical arithmetic is not enough": the cliff "may be in the allocator, the
alignment, or the temporary buffers inside the functional kernel".

| # | Measurement | Why the freeze needs it |
|---|---|---|
| M1 | **The real active component counts** in production | "If the real count is 7, not 16, the budget changes by a factor of 4" — it decides whether the 16-component second-derivative capacity is generous or tight |
| M2 | **The basis-function derivative storage per point, counted in bytes** | **The hidden multiplier**: 40 GB at a million points and 500 basis functions, 80 GB at a thousand. Counted, never assumed |
| M3 | **The one-block allocation microbenchmark** | Every allocation in one block, recorded — because the cliff may be in the allocator or in a temporary inside the kernel |
| M4 | **The device high-water mark for one block**, with the matrix against with the contraction | It is the evidence for the contraction decision, on real hardware rather than in arithmetic |
| M5 | **The recompute-against-store crossover** for basis values and derivatives | The workspace ladder's second rung needs the crossover point, and the ladder asks for it before disk |
| M6 | **The scaling of the Becke weight derivatives with atom count** | The second hidden multiplier, and it shares a fixture with lane F1.7 |

**Acceptance:** six numbers, each with the fixture it was taken on, recorded in the lane's own
record. **A measurement with no fixture is not a measurement.**

**This lane makes the first day seven lanes rather than six**, one more than the owner's ruling.
**It is flagged rather than assumed** (§10), because the consult's instruction is that these must
happen before the freeze and they are independent of everything else.

---

### Wave 1 — after the contract freezes

---

#### Lane F2 — the grid's derivatives, exposed

**Repository:** the library. **Depends on lane F1's computation and on the frozen contract.** This
is the half that waits.

**Owns:** the provider registration file and the interface adapter — its own files only.

**Must not touch:** the contract headers, the top-level build file, lane F1's computation files.

| # | Test | What it asserts |
|---|---|---|
| F2.1 | **The interface returns correct values** | The contract's grid-derivative interface gives the right derivatives for a small molecule, against lane F1's already-proven computation |
| F2.2 | **The consumer can call it end to end** | A consumer-side call reaches through the interface and gets a usable result |
| F2.3 | **The trimming and re-batching survive exposure** | Both still behave as lane F1 proved, now through the interface |
| F2.4 | **The refusal** | Asking for second-order grid derivatives where the build cannot supply them is **refused by name**, not answered with zeros |

**This is the packet that would have been falsely parallel with the contract had the split not been
made.** It edits the seam, and the seam has to exist first.

---

#### Lane G — the hand-written meta-GGA reference

**Repository:** the library. **Depends on the frozen contract.**

**Owns:** one new source file for the reference functional, its test, and its single registry entry.

**Must not touch:** `xc_defs/`, `generated/`, `tools/regenerate.py` (lane H) — **this lane exists
precisely because it must not depend on the generator.** And no contract header: if it needs a new
identifier, it asks.

**What it is:** one simple meta-GGA with an exact condition, written by hand. Its job is to prove the
extra input, the mask handling and the device-shaped contract **without the symbolic toolchain**.
Shape-proving, not power-proving.

| # | Test | What it asserts |
|---|---|---|
| G1 | **The exact conditions for its family** | **At least one exact condition**, named — the uniform-gas limit, the scaling relations, and **the consistency of the kinetic-energy derivative**, which is a statement about the derivative this lane supplies. **A point-value comparison against a reference that shares this code's approximations proves little and is not accepted in its place.** |
| G2 | **The mask behaviour** | An input outside the mask contributes exactly zero; an input inside the mask is consumed and moves the result |
| G3 | **The finite-difference check over the new input** | The derivative with respect to the new input, against finite differences |

**Collision to respect:** lanes G and H both add a registry entry, and the registry test pins both
the count and the names. **G lands first; H does not touch the registry until G's entry is in.**

**A parallelisation this lane can take, stated because it is free:** the functional's formula and
its exact-condition tests are **mathematics**, and the consult's rule is that mathematics does not
wait for the contract. They can be derived and written against a plain signature **before** the
freeze, with only the wiring waiting. **The lane may start on that half on the first day**; what
cannot start is the part that touches the schema.

**Size:** days.

---

### Wave 2

---

#### Lane H — the symbolic generator

**Repository:** the library. **Depends on the frozen contract and on lane G.**

**Owns:** `external/excgrid/xc_defs/**`, `external/excgrid/generated/**`,
`external/excgrid/tools/regenerate.py`, `src/kernels_registry.cpp`, `tests/registry_test.cpp`,
`docs/maintainer-guide.md`.

**Must not touch:** interface headers, the grid sources (lane F1), the dispersion files (lane E).

**Two steps, in order:** the meta-GGA emission, then the functional second-derivative tier.

| # | Test | What it asserts |
|---|---|---|
| H1 | **Each generated functional's own condition test** | As in G1: an **exact condition** per functional, not a point-value comparison. The registered set grows only by functionals that pass one. |
| H2 | **The registry is consistent** | The registry test green on the new count **and the new names** — it pins both |
| H3 | **The freshness check** | The regeneration check runs green: the committed output is what the inputs produce. **Run the verifier, not the generator's own success message.** |
| H4 | **The generated second-derivative tier against finite differences** | The tier's outputs on a named functional, against numerical differentiation |

**The discipline the repository already sets:** the `.ey` source and its freshly generated output
commit **together**; one generation per addition, never a per-build regeneration.

**Early signal, and the fallback is pre-decided:** the generator fails on the first meta-GGA. The
fallback is **to keep the hand-written reference and stop expanding**, rather than to fight the
toolchain. The toolchain is a known-possible failure: it is a vendored symbolic engine whose
upstream is six years stale.

**This lane needs an agent with a build loop**, per the parallelisation consult — it is exploratory
code generation.

---

#### Lane I — the exchange-correlation gradient, assembled

**Repository:** this one. **Depends on lane F2 and lane H.**

**Owns:** `grid/` and `scf/` — the consumer path. **The driver wiring is the coordinator's.**

| # | Test | What it asserts |
|---|---|---|
| I1 | **The assembled gradient against finite differences** | The exchange-correlation contribution to the nuclear gradient, on a small molecule |
| I2 | **The thresholds are reused, not re-derived** | The truncation and screening thresholds used in the energy path are **reused** in the gradient, either identically or explicitly tightened with a recorded justification. Asserted, because a gradient that re-derives its own thresholds produces forces inconsistent with the energy's own density. |
| I3 | **The consistency line is reported separately** | The energy-path against gradient-path difference appears as **its own line** and is not merged into the agreement number |

**Early signal:** the gradient agrees with finite differences and the energy does not move with it.
That is the inconsistency I2 exists to catch, and it is invisible unless it is reported separately.

---

## 8. Risks, with their early signals

| Risk | It looks like | What catches it |
|---|---|---|
| The contract is frozen twice | A consumer needs a field the reservation does not have | The freeze reads all four consumers' needs before writing the table; the promise in §4.3 is stated as what it is |
| The schema is designed completely instead of minimally | A long freeze and no consumer lanes running | The packet is the smallest interface the first consumer needs, committed early |
| A lane edits a header it does not own | A build break in someone else's lane | File ownership lists; a new identifier is **requested**, not added |
| The reservation changes a semantic rather than adding a field | An existing functional's energy moves | **C1, the adapter pin** — bit-identical or it fails |
| The generator cannot handle the extra input | A failure on the first meta-GGA | Pre-decided fallback: keep the hand-written reference, stop expanding |
| The meta-GGA gate is too weak | Functionals pass the uniform-gas limit and differ elsewhere | **G1 and H1: an exact condition per family**, named |
| The screening lands late | **Silently dropped integrals**: small value, large derivative | **B3**, and the two big paths are not accepted for gradients until it passes |
| The recurrence is nested per order | The first commit becomes a refactor | The inspection is the lane's first commit; nothing else starts until it passes |
| The solver is stateless | A sweep that is unusable rather than wrong | **C4, the reuse test** — a cost or a counter, not a returned value |
| The grid's second-order motion is missed | A Hessian that is wrong and plausible | **F1.5**, the check at second order |
| The trimming is discontinuous | A finite-difference Hessian that is wrong and nothing flags it | **F1.6** — differentiability asserted, or a loud failure |
| **The memory cliff, which is not the matrix** | A comfortable calculation becomes impossible with no single alarming number | **M2 and M6**: basis-function derivative storage, and the weight derivative's scaling |
| A full matrix is requested where a contraction is needed | 2 GB where 128 MB would do | The production interface returns the contraction; the matrix is a debug path, and an unpayable request is **refused by name** |
| A silent zero reaches a Hessian | A plausible wrong answer | **C8** — a zero is correct only outside the mask |
| The gradient re-derives its thresholds | Forces inconsistent with the energy density | **I2 and I3** |
| D4's external reference cannot be obtained | No independent value for the damping | Published values, ruled; if they do not cover a fixture, that is a new question |
| **Four jobs a one-build lane cannot do** | A late build failure after weeks of work | The contract, F1's exploration, H's generation and C's reuse tuning get build-loop agents |

---

## 9. What the pull request must state when it is opened

> **RULING 2026-09-20: each branch is squashed to ONE commit immediately before its pull request is
> opened** — a simple title, **no commit body, and no attribution trailer of any kind**.
>
> **The squash is also what removes the trailers already on the branch.** Measured at 2026-09-20:
> **16 of 18** framework commits and **5 of 35** library commits carry a `Co-Authored-By` trailer,
> added by the agent harness rather than by intent. **Neither pull request may carry one.** Writing
> the squashed message by hand — one line, nothing after it — discharges this in one step, and the
> message must be composed deliberately rather than copied from `COMMIT_EDITMSG`.
>
> **Do it last, not early.** Both branches still take commits from live lanes, so squashing at any
> earlier point produces two commits and the squash has to be done again. The library branch was
> pushed once un-squashed while work was still landing; that is harmless because nobody else has the
> branch, and the final squash force-pushes with `--force-with-lease` onto the feature branch only.
>
> **Never force-push `main`, in either repository, under any instruction.**

**The milestones it closes, with measurements** — what was measured, against what, and what the
checks showed, as numbers rather than as a claim.

| Block | The number that closes it |
|---|---|
| The contract | The shipped functionals' energies and first derivatives through the schema, pinned; C7's five refusals, named; C8's zero and refusal |
| The grid's derivatives | The finite-difference agreement for coordinates and weights, with the difference stated; the grid-motion term at second order |
| The integral derivatives | The worst deviation per family, with its threshold — 1e-8 and 1e-7 |
| The response solver | The finite-field comparison on H₂/STO-3G; the reuse test's result |
| D4 | The published reference energies and their citations, plus the internal checks |
| The harmonic interface | D1–D6, with the cubic and quartic constants against their analytic values |
| The memory measurements | The six numbers, each with its fixture |
| The loose ends | The refusal texts removed and their call sites, with the tests that trigger them |

**Two things it must state as omissions rather than leave implied:** which checks did not run on
this machine, and where a threshold is a labelled estimate rather than a measured number.

---

## 10. Open items

**Read this list as "what this pull request left standing", not as a live list**, 2026-09-22: the
pull request is merged, and items 2 and 3 were settled in it — the response module exists as
`response`, and the harmonic interface's header is in `molecule`. Items 4, 5 and 6 were open
questions about shape and were **not** closed by landing; they are still owed, and item 4's device
path is not in this phase. Item 1 was settled before execution (seven lanes, plus the loose ends =
eight).

**Settled, recorded so the list does not carry them twice.** The library's work goes through a pull
request in its own repository. Both conformance calls in the loose-ends lane are already taken and
written into that stage's decisions. The CUDA build tree is rebuilt. D4 is checked against published
values, and the read-only reference implementation is not used as an oracle. The first day is six
lanes with per-commit review.

**Still open.**

1. **Settled: the first day is seven lanes.** The owner kept lane M on 2026-09-20. The memory
   consult's own instruction is that these measurements happen **before** the interface freezes, and
   they need nothing from it — so the seventh lane is the cost of taking that instruction seriously
   rather than a lane added for its own sake.
2. **SETTLED — the response solver lives in its own `response` module**, between `scf` and
   `storage`, added to the module graph, the build and the Doxygen input together.
3. **SETTLED — the harmonic interface's header lands in `molecule`**, the fifth in the dependency
   order: the geometry is built from `Molecule` and takes its linearity flag from that module, so it
   is the lowest viable home, and it sits below `response` so the response layer can implement it and
   everything above can use it. **Rejected:** `core` and `linalg` (they cannot see `Molecule`).
4. **Whether the device path's dependency on the library being "fully landed" includes the one item
   still open there** — an independent D3 reference value. The device path ports the evaluator and
   the kernels; D3 is orthogonal to it. Read literally the dependency holds it back; read by what it
   needs, it does not.
5. **The third-derivative question.** If analytic third derivatives are ever wanted — cubic force
   constants for anharmonic frequencies — reserving only second derivatives forces a second freeze.
   The consult's advice was to reserve a way to *attach* a third-derivative tier rather than the
   tensor itself.
6. **The second-derivative shape, which the memory consult left as a live alternative.** It said the
   Hessian developers "will wish you had parameterized the second-derivative matrix as a compact
   active-only form or as a separate provider seam rather than a full fixed matrix inside the main
   aggregate". **The contraction answers the memory half of that; whether the second-derivative
   tier should be its own interface carries the same question and is not settled.**

---

## The memory measurements, and what they change (2026-09-20)

Six measurements taken on this machine before the contract freeze, because the memory consult said
they had to happen first. **They are measurements, not estimates, and two of them correct something
this plan says.**

| # | Measured | On |
|---|---|---|
| M1 | **Five** inputs consumed by the widest shipped functional (seven names use four, six use two); seven schema-active identifiers; **none of the twenty-three shipped functionals produces a non-zero tau slot** | the library at its release tag, all twenty-three names *(twenty-three at that tag; the registry ships **24** since `tau_x` was added — the extra name is the meta-GGA, and it is the one that reads tau)* |
| M2 | **32 bytes per basis function per point** for values and first derivatives; **80 bytes** with second derivatives; the engine's per-point scratch is one **576-byte** set, allocated once | water and benzene, def2-SVP |
| M3 | The dense path takes **8.004 allocations per point** and **zero per block** — 21,915 allocations for 2,738 points. The screened path takes **thirty, total**, independent of points and blocks | the same two molecules, dense and screened |
| M4 | For a 1024-point block at sixteen active: the matrix layout is **43,220,992 bytes**, the contraction **41,254,912** — a saving of **1.88 MiB, a ratio of 1.048** | a 4 GiB device, real device allocation |
| M5 | Recomputing costs **111–142 ns per AO per point**; storing and reloading costs **2.4–2.8 ns from cache, 7–12 ns from memory** — a ratio of **0.02–0.10** | three molecule and basis combinations, Release |
| M6 | The weight derivative touches **4, 4, 8, then 32** entries per point as the atom count runs from 2 to 64 (a dense build would be 12,288); a jittered cluster stays **at or under 243** | hydrogen chains and clusters |

### Two corrections to what this plan says

**1. The contraction's saving is not sixteen-fold on the working set.** The memory consult computed
2048 bytes per point for the matrix against 128 for the contraction and called it a sixteen-fold
reduction. **That is true of the matrix array alone. Measured against a whole block's working set it
is a ratio of 1.048** — the difference between the two layouts is about one matrix per block, and
everything else in the working set is unchanged. **The contraction is still right, and its reason is
the same as before**: the matrix must not be stored per point, and its nuclear-coordinate derivative
must not be either. But **the number to quote is the measured one, not the sixteen-fold**, and the
plan's §4 reason now says so.

**2. The recompute rung of the memory ladder is a capacity rung, not a speed rung.** Recomputing is
**ten to fifty times slower** than reloading, across every fixture measured, with **no crossover at
any ratio**. The plan and the ladder treat recomputation as a rung you take when memory is tight,
which is right — but it is never *faster*, and a design that recomputes to save time has the trade
backwards.

### And one defect, which is the action item

**The dense path allocates 8.004 times per grid point, and four of those allocations are sized by the
basis-function count squared.** At a million points with five hundred basis functions that is **8.02
TB of allocator churn**; at a thousand basis functions, **32.03 TB**. The allocations are per point and
should be per block — the screened path already takes thirty allocations *in total*, which is the
shape the dense path should have. **This is a real defect in the existing code, found by the
measurement, and it belongs in this pull request's block rather than later** because the contract
being frozen is what the allocation shape follows from.

### One caveat other lanes need

**A perfectly symmetric fixture can reorder its atoms under a displacement as small as 1e-5 Bohr,
which corrupts a finite-difference derivative.** Any lane whose gate is a finite-difference check
against a symmetric molecule should use a jittered or asymmetric fixture, or assert the atom ordering
is unchanged across the displacement. This was hit on a cubic cluster fixture during M6.
