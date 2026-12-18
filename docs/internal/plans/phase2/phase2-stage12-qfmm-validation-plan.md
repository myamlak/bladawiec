# Stage 12 — QFMM: Crossover and Preset Validation at Scale

**Repo:** `myamlak/bladawiec` (qcx). **Source doc:** the master plan's original
Stage 13 ("QFMM completion: full linear scaling"), **renumbered to Stage 12 here**. The
master plan's old Stage 12 (the SYCL/OpenCL backend) was dropped by the
GPU-seam retirement, and Stage 11's plan already flagged that. The renumbering is now
applied to the landed master plan (2026-08-30). **Audience:** a coding agent. This
stage has no hard dependency on Stages 9/10/11: QFMM is a Coulomb-build concern,
independent of the DFT/XC work those stages cover, so it can be picked up in
parallel with any of them.

Glossary for this plan: **QFMM** is the fast multipole method, which computes far-field
Coulomb interactions cheaply. **RI-J** is the resolution-of-the-identity approximation to
the same Coulomb term. A **crossover** is the system size at which one of the two becomes
the better choice. An **accuracy preset** is a named accuracy setting for the multipole
expansion.

**Repo-state reconciliation (2026-08-30, plan placement):** authored against
origin/main as it stood then, and reconciled against local main 341 commits later.
Deltas: the comparative-benchmarking track is **no longer "not started"**. Its
harness-construction steps LANDED 2026-08-29: the bench
runners, the 10 case manifests + molecule mirrors, the orchestrator + report, and
`benchmarks/d2_crossover_benchmark.cpp` + target `qcx-bench-d2-crossover` with the
physics guard. Its curated-set measurement runs are EXECUTING. The
fixture-set and timing-harness work below is therefore re-scoped from "build a harness" to
"extend the landed one with the spatial-extent axis". The SYCL/OpenCL removal
landed as part of the GPU-seam retirement (2026-08-29). The QFMM pair-store memory
refactor landed (2026-08-29, the c60/nt84 cap-death root-cause fix). The docs moved
into `docs/phaseN/` folders, so the paths below are the moved ones. The algorithm
auto-selection cost table landed with its builder-selection record (2026-08-30), and it
carries a `qfmm` entry whose calibration is exactly the measured crossover this stage
produces (see the measured-crossover sub-stage below).

**Status:** COMPLETE as a coding-agent-executable plan, with a major scope
correction: **QFMM is far more finished than the master plan's outline assumed.**
"Completing the Stage-3 QFMM skeleton... into a genuinely production... engine" is
largely already true. What is genuinely missing is narrow and specific, and it is already
self-documented in the repo's own decision log (see the load-bearing prerequisite
below). This is not a broad completion effort.

---

## Before you start

1. **Re-verify state as always** — run `git log --oneline -5` before trusting anything
   below.
2. **OpenCL/SYCL removal — landed with the GPU-seam retirement** (2026-08-29). That is
   the three commits that removed the SYCL stub, the OpenCL/VexCL layer and the WSL
   install it left behind, and it is taken as settled context.
3. **niedoida relevance: checked, nothing found.** A search for FMM/fast-multipole
   content across niedoida's tree turned up nothing genuine — one incidental
   substring match in an unrelated CIS file, not followed further. **Not
   load-bearing for this stage**: niedoida's 2018 scope never included this.

---

## The load-bearing prerequisite: QFMM's own "skeleton" label is stale — here's what's actually done and what's actually missing

`docs/phase2/steps_summary.md` still describes Stage 3 as a **"QFMM skeleton"**, tagged to
the three Stage 3 QFMM decision records: the octree/interaction-list/translation-
operator record, the accuracy-preset and composed-J-builder record, and the
crossover-heuristic record. That was confirmed still true at reconciliation, 2026-08-30.
But those decision entries and the direct inspection recorded below tell a much more
complete story. This is
the same class of finding as Stage 9's radial-quadrature-naming and Stage 10's
CRTP-not-built discrepancies, where a doc label lags the actual state, except that here
it undersells completeness rather than oversells it.

### What's actually done — confirmed by direct inspection, not just the self-review's own summary

- **Full octree + interaction lists + generated translation operators (M2M/M2L/L2L)**
  — landed, per the octree and crossover-heuristic records and
  `integrals/src/internal/qfmm_{tree,multipole,geometry}.cpp`. The three operators are
  the multipole-to-multipole, multipole-to-local and local-to-local passes that move
  multipole data between octree levels.
- **A complete, production Coulomb-only Fock builder** — `qfmm_fock_build.hpp`'s own
  doc comment states its exact composed contract. The near field comes from the existing
  `DirectJkFockBuilder`, restricted to octree near-field pairs, and the far field comes
  from the M2M/M2L/L2L passes. The two are combined into `H + 2J(rho)`, which is the same
  builder shape
  (`static Create` + `const BuildFock`) every other Fock builder in this project uses.
  A Fock builder is the object that assembles the Fock matrix, the operator the SCF loop
  diagonalises.
- **Already fully schema-selectable** — `io/include/qcx/io/run_input.hpp`'s
  `BuilderKind` enum has `kQfmm` ("The octree multipole builder", carrying the three
  Stage 3 QFMM record tags) as a first-class option alongside
  `kDirect`/`kRiJLink`/`kGpu`. **This is not something this
  stage needs to add**, which contradicts the master plan's "selectable... alongside
  RI-J/LinK/direct" framing as a future exit criterion. It is already true. Beyond
  that, the builder-selection record's auto-selection work (2026-08-30) landed
  `qfmm` in the algorithm auto-selection cost table. The table's `qfmm` entry carries an
  admission floor, and the measured crossover
  this stage produces is exactly what calibrates it.
- **An architecturally deliberate scope boundary, not a gap**: QFMM computes
  Coulomb (J) only. Exchange (K) stays with the direct/RI builders in a
  RIJCOSX-style combination, by design, per `qfmm_fock_build.hpp`'s own doc
  comment ("the multipole far field has no meaningful exchange analog"). That
  split mode comes from Stage 1's UHF records, which settled the J-only arrangement.
  **This stage should not treat "QFMM doesn't do K" as a defect to fix.** It is a stated
  architectural decision.
- **An acceptance suite already exists**: θ→0 bit-exact-vs-unrestricted-direct-build
  gate, strict θ/L-monotonicity, preset-ladder-within-budget tests, and serial-pin
  determinism. Those are the accuracy-preset record's own listed acceptance gates.

### What's actually missing — both gaps are self-documented, explicit, and honest

**The crossover-heuristic record, verbatim, is the load-bearing finding for this
entire stage:** *"The
crossover heuristic is a basis-function-count threshold with an explicit override,
and it is honestly UNMEASURED."* The constant is `kQfmmCrossoverBasisFunctionCount = 500`
(`qfmm_fock_build.hpp:109`; an older citation pointed at `:82`, which is a comment line,
while `:84` is the
`crossoverBasisFunctionCount` override field). Its own header comment documents it as *"a
round-number stand-in, not a validated crossover."* The same record states plainly: *"no
QFMM-vs-RI-J benchmark exists yet... so 500 is a stand-in... where that happens is
an open measurement question (a Stage-3 tuning item, tracked with the far-field-
alive geometry gap the preset record flags)."*

**The accuracy-preset record's related, explicitly-flagged gap:** the accuracy-preset error budgets (the
θ/L-monotonic ladder) were measured on a single modest fixture, a C12 alkane with 86
basis functions. That record states directly: *"reaching the Phase 0 closure
numbers requires
far-field-alive geometries the current fixture range cannot produce at a
non-vacuous theta... which is a Stage-3 tuning item, not a builder defect."* The
committed budgets were read as carrying "one order of magnitude of slack" over what was
actually measured on that one small fixture, not validated at the system sizes
where QFMM's far field is actually doing real work. **Corrected 2026-09-13: the
accuracy-preset record's own
later amendment (2026-09-12 — landed after this plan's last
edit) retires that reading.** The three preset-era multipole errors were calibrated at the
**all-tau = 1e-10 extent**, not at each preset's own tau. They are therefore "correct for a
configuration this record does not name" and "unusable as the preset values they
are labelled with". The preset-ladder recalibration re-measured
the same (theta, L) pairs
per-preset on C12 and found **6.4x / 3.4x shifts**, and the slack claim "does not carry
to those presets". The stage's job is unchanged: re-measure at scale. But the premise
that a comfortable margin is sitting there to be confirmed is not supported.

**Both gaps point at the same missing piece: genuine, large-system benchmarking.**
This is exactly the **comparative-benchmarking track** from the Phase-1 hardening
plan, and the plan's original "confirmed not started" claim is now stale, corrected
here: **that track's harness-construction steps LANDED 2026-08-29**. That landing was the
bench runners
`tools/bench/qcx_runner.py` and
`pyscf_runner.py` — pyscf is the Python reference implementation this project validates
against — plus the 10 case manifests + molecule mirrors, the orchestrator + report with
the B1 protocol, and `benchmarks/d2_crossover_benchmark.cpp` + target
`qcx-bench-d2-crossover` with `qcx_apply_blas_runtime` and a physics guard. Its
**curated-set measurement runs are EXECUTING** as of 2026-08-30, with no-timing
verification passing (h2o×3 + c12h26), a QFMM far-field-liveness accessor landed, and a
QFMM
pair-store memory refactor fixing the c60/nt84 cap deaths 2026-08-29. That track's
in-plan crossover sweep
(~14→~840 basis functions) is the substrate this stage extends. What that set
does **not** yet span is the other benchmark axis, spatial extent, which the fixture-set work below adds.
See Stage 14's "what already exists" section and Stage 15's comparative-benchmarking
reconciliation for the formal reconciliation.

### A correction to Stage 11's own framing, now that QFMM's real state is clear

Stage 11's plan (its own prerequisite section) said GPU QFMM traversal was deferred partly
because "attempting to design GPU traversal against a tree that doesn't exist yet
would mean guessing at Stage 13's own eventual data layout." **That is no longer the
right characterization.** The CPU tree/translation-operator data layout is fully
finalized and production, as the done-work section above shows, not undesigned. The actual
reason GPU
traversal is deferred is simpler and still valid: **no CUDA port has been started at
all**, with zero `.cu` files, confirmed in Stage 11's own pass. That is a normal, expected
future increment, not evidence the design itself is unstable. Worth noting for
whoever eventually scopes that future GPU-QFMM stage: it is a port of an
already-decided structure, lower-risk than Stage 11's plan implied. Stage 11's own
scope decision (GPU QFMM isn't its job) stands unchanged; only the reasoning behind
it is corrected here.

---

## Decisions

### Scope — decided: this stage is the comparative-benchmarking track's QFMM-relevant slice, not a QFMM rewrite

Per the prerequisite section, there is no new QFMM algorithmic work here and no new
correctness work, because the acceptance suite
already covers correctness. **This stage runs that track's benchmarking harness, now
landed (see the missing-pieces section) and extended with the spatial-extent fixtures the two
benchmark-axis decisions below describe, specifically
against QFMM-vs-RI-J at a range of system sizes.** It then uses the results to replace
the crossover-heuristic record's placeholder threshold and the accuracy-preset record's
single-fixture preset budgets with measured ones.

### What "large enough to be far-field-alive" means — decided: needs its own fixture set, not the existing small fixtures

The accuracy-preset record's own language ("far-field-alive geometries the current fixture range cannot
produce") is explicit that the existing test fixtures (the C12 alkane, 86 functions)
are too small and too compact for QFMM's far field to carry real weight. **This stage needs
a genuinely new fixture set**: larger, more spatially extended systems (longer
alkane chains, or other elongated/sparse geometries where near/far separation is
real). A re-run of existing small-molecule fixtures at bigger basis sets is not enough,
because basis-set size and spatial extent are different axes, and the flagged gap is about the
latter.

### Benchmark axes — decided: system size (basis-function count) AND spatial extent, not just one

Given the fixture-set finding above, a benchmark sweep needs at least two independent axes: basis
function count (what `kQfmmCrossoverBasisFunctionCount` is actually thresholding on)
and spatial extent/compactness (what determines whether the far field is
"far-field-alive" at all, per the accuracy-preset record). Conflating them, for example by
only varying chain length,
which changes both at once, risks re-deriving a crossover number that is actually
confounded by geometry rather than genuinely basis-function-count-driven. The latter is
what the current placeholder already assumes without evidence.

### Deliverable shape for the crossover threshold — decided: keep the existing mechanism, replace only the constant (and reconsider whether it should be a constant at all)

`RecommendQfmmOverRiJ`'s existing shape (a single basis-function-count threshold
with an explicit override) doesn't need replacing architecturally. **But the
two-axis finding above means a single scalar threshold might turn out to be the wrong
shape once real data exists.** Decided: run the benchmark first, then decide whether
the existing single-threshold mechanism is sufficient or whether it needs a second
parameter (e.g., a spatial-extent term). That is **not decided here, deliberately**, since
deciding the mechanism's shape before having the data to justify it would repeat
exactly the mistake the crossover-heuristic record already avoided (a guessed number). If the data supports a
single threshold, update the constant in place. If it does not, this stage's own findings
should drive a small, targeted mechanism change, not this plan pre-committing to one.

---

## Sub-stage breakdown

### The benchmark fixture set

**Delivers:** the spatial-extent extension of the landed comparative-benchmarking harness. That is a new fixture
set spanning the two benchmark axes above. The basis-function-count axis is largely covered by
that track's curated manifests (`tools/bench/cases/*.toml` + `tools/bench/molecules.py`
generators), so the new set crosses that with a range of spatial extents (e.g., compact vs. elongated
geometries at comparable basis-function counts, the axis that track's set does not yet
span). It must be large enough to include genuinely far-field-alive cases, per the
accuracy-preset record's own gap.
It extends the landed case manifests rather than a parallel mechanism, and the C++-side
fixtures live alongside the existing `qfmm_fixture.hpp` pattern.

**Gated by:** nothing — this can start immediately, independent of any other Phase 2
stage.

### The timing harness: QFMM vs. RI-J vs. direct

**Delivers:** the timing runs themselves, through the **landed** harness.
`benchmarks/d2_crossover_benchmark.cpp` (target `qcx-bench-d2-crossover`) is the
substrate and the precedent, extended with the fixture-set work's fixtures and whatever
far-field-alive print support it still needs. This sub-stage times
`QfmmJBuilder::BuildFock` against `RiJkFockBuilder`/`DirectJkFockBuilder` across
that fixture set, following the track's own measurement protocol (warm-up / 2×5 interleaved /
median+MAD / slower-run-median, wall+CPU). Wall-clock stands, or a more stable proxy if
wall-clock proves noisy across runs (the track's own open implementation question).

**Gated by:** the fixture set.

### The crossover threshold, re-derived from measurement

**Delivers:** an actual measured crossover (or, per the deliverable-shape decision above, a small mechanism
extension if the data demands one). That replaces `kQfmmCrossoverBasisFunctionCount`'s
placeholder value with a number (or rule) this stage can point to real timing data
for. It also delivers a decision record
recording the measurement, following the crossover-heuristic record's own stated intent ("measure, don't
guess") now actually being fulfilled. The free record slot is re-derived at record time; the
live ceiling was the RI-J rung routing record as of 2026-08-30. The measured value also calibrates the
algorithm auto-selection cost table's `qfmm` entry (the builder-selection record, 2026-08-30). That
calibration is this
stage's own follow-up once the number exists, and its consumer already shipped.

**Gated by:** the timing harness.

### Preset error-budget re-validation at scale

**Delivers:** re-running the accuracy-preset record's own preset-ladder-within-budget acceptance gates
against the fixture set's larger, far-field-alive fixtures, which closes that record's own explicitly-flagged
gap ("reaching the Phase 0 closure numbers requires far-field-alive geometries the current
fixture range cannot produce"). If the existing committed budgets hold at scale, this is
a confirmation, not new work. If they don't, this sub-stage's job is tightening them with
real justification. **Amended 2026-09-13: the "one order of magnitude of slack" this
sentence used to predicate the confirmation case on is itself refuted** — see the
missing-pieces correction above and the accuracy-preset record's own
amendment (2026-09-12). The budgets as labelled are
calibrated at the wrong extents, so "hold at scale" is an open measurement, not a
likely confirmation.

**Gated by:** the fixture set (the same one). This sub-stage is independent of the timing
harness and the measured crossover, because it is a different measurement and can run in parallel.

**Amended 2026-09-18 — the first in-budget FAILURE is already measured, on C24 at
kLoose, and it is the strongest case this sub-stage owns.** It was found while re-siting the
two QFMM chain pins onto the smallest fixture that carries each row. The facts below are stated
whole so that this plan does not depend on that work's own record, the chain-pin cost lane's
note.

- **What was measured** (MSVC Release, `qcx run`, the pins' own TOMLs). C24 direct
  kTight `-927.0523206245`; C24 direct kLoose `-927.0521712846` → class `1.49340e-4`.
  The composed (QFMM) kLoose run stood at `-927.0529290685` at SCF iteration 16
  (dE `2.39e-9`, against its own 1e-8 energy gate) — **6.0844e-4 BELOW** the
  near-exact kTight direct.
- **It misses by 3.04x, and it is not a convergence failure.** The kLoose
  composed-vs-near-exact bound is **2e-4**, and 6.0844e-4 is **3.04x over it**. But the
  composed path converges *below* the kTight direct, so it lands on a **different
  minimum**, not on a failure to converge. The GCC limb reads **6.0748e-4**, matching
  to **0.2%**, so this is platform-independent and not a numerically marginal case.
- **Why it was not caught, and why the budget is the suspect.** The run's Create-time
  record reads **far_pairs = 65803** at (kLoose tau 1e-6, surface-ball k = 1.0), against
  **1997** in the preset-ladder recalibration's own table
  (the recalibration record, the C24 kLoose entry).
  The **QFMM far-field criterion flip (2026-09-15)** moved the kLoose far field ~**33x**,
  and **both the
  2e-4 budget and the recorded `1.29971e-4` deviation PREDATE it**. So the recorded
  budget describes a far field that no longer exists, and the deviation it once bounded is
  not the deviation now measured. This is the same class as the missing-pieces
  correction above, a budget
  calibrated at the wrong extent, one preset over.
- **Status: NOT diagnosed, NOT re-banded.** Deliberately left open for this sub-stage.
  What this sub-stage must decide here is the same question the accuracy-preset
  record's amendment asked: is the
  binding number the **budget** (re-band kLoose for the post-flip far field) or the
  **procedure**? The procedure question is whether the composed path reaching a lower
  minimum than its own reference is
  a reference-selection problem rather than a multipole-error problem. Note that the kTight
  reference and the kLoose run screen at *different* thresholds (screening is the practice of
  skipping integral contributions whose size a bound proves is below a chosen threshold),
  which is the recalibration
  record's plateau mechanism. A band move without that answer would be the guess this plan refuses
  elsewhere. **Re-run the band at the post-flip extent before touching the constant.**

### The C24 kLoose overrun, and what would settle it

**What it is.** The receiving section for the C24 resolution the exit checklist's forward
pointer sends away from this file. That pointer names Stage 15's comparative-benchmarking backlog entry and its
QFMM-benchmark-adoption sub-stage, and **neither carries the
finding**. The comparative-benchmarking backlog entry
(`docs/phase2/phase2-stage15-phase2-close-plan.md`) is the comparative-benchmarking
reconciliation, and the adoption sub-stage beneath it delivers that track's
crossover and decision-record sections superseding this plan's own fixture-set and timing-harness work. C24 is not a comparative-benchmarking finding, so its resolution
is received here, and Stage 15's half of that pointer stands for the comparative-benchmarking question only. Both
sections were read at the revision current on 2026-09-19.

**The overrun, in the preset-budget re-validation's own numbers**, re-read at the current
revision rather than re-measured here. The
composed (QFMM) C24 kLoose run stood at `-927.0529290685` at SCF iteration 16, **6.0844e-4
below** the near-exact kTight direct `-927.0523206245` (the two direct legs read
`-927.0523206245` / `-927.0521712846`, class `1.49340e-4`), against the kLoose
composed-vs-near-exact bound of **2e-4** — an overrun of **3.04x**. It is not a convergence
failure: the run's own dE is `2.39e-9` against its 1e-8 energy gate, and the GCC limb reads
`6.0748e-4`, matching to 0.2%. The composed path therefore lands on a **different minimum**,
not on a failure to converge, and the overrun is platform-independent rather than
numerically marginal.

**What would settle it.** One measurement, already named in the preset-budget re-validation and owed before any
constant moves: **re-run the kLoose band at the post-flip extent.** The run's Create-time
record reads `far_pairs = 65803` where the preset-ladder recalibration's own C24 kLoose entry reads **1997**
(the recalibration record). The QFMM far-field criterion flip (2026-09-15) moved the kLoose far field ~**33x**,
and **both the 2e-4 budget and the recorded `1.29971e-4` deviation PREDATE it**, so the
budget in force bounds a far field that no longer exists. That re-run decides whether the
binding number is the **budget** (re-band kLoose for the far field that now exists) or the
**procedure**. A composed path reaching a lower minimum than its own reference points at a
reference-selection problem, not a multipole-error problem: the kTight reference and the
kLoose run screen at *different* thresholds, which is the recalibration record's plateau mechanism. A band move made
without that answer is the guess this plan refuses in the deliverable-shape decision above.

### The disk rung's remainder

**What it is.** The cached-ERI disk rung's ordered remainder, parked here because no phase
plan carries it. Its source is the disk-full lane's own design note, which left the
ordered items in its final section and this verdict on the last of them, quoted verbatim: *"a
selectable path with no test that runs it end to end is not landed."* The note is a lane
record, not a plan.

**The ordered items, as the lane left them.** First the `integrals` seam, the approved
`FockBuildOptions::engineDecorator` factory, which is public API on a DAG boundary — a
directed acyclic graph of module dependencies — and is to be sequenced
beside the live RI-K work. Then the driver wiring: construct the decorator, own it, read
`Stats()` after the SCF, and demote-with-disclosure on store failure. Then the `io` key and the
record block that names what ran. Then the read-side chunk accessor, owed only if the
streaming shape is chosen over the decorator's request shape. Last, the end-to-end test with a
physics pin, the item the quoted verdict is about.

**What has landed since, verified on 2026-09-19.** The `integrals` seam, the
driver wiring, the `io` key and record block, and the end-to-end test are
in. The read-side chunk accessor is not owed on the shape that landed, because the note's own
verdict on the streaming shape says so. The citations are
`integrals/include/qcx/integrals/fock_build.hpp:543`
(`std::optional<EngineDecoratorFactory> engineDecorator`), its type at
`integrals/include/qcx/integrals/eri_cache.hpp:121`, the install site at
`driver/src/run_driver.cpp:7615` (`directOptions.engineDecorator = MakeEriStoreFactory(...)`,
the factory at `:6670`), the key at `io/src/parse_input.cpp:1404` (`method.eri_cache_store`;
the field at `io/include/qcx/io/run_input.hpp:504`, the record's gate at
`driver/src/run_driver.cpp:6770`), and the end-to-end test at
`driver/tests/eri_store_record_test.cpp`, wired at `driver/CMakeLists.txt:73`, six cells
including `PlainPathRunOpensTheStoreAndLandsOnTheUnmovedEnergy` (`:221`).

**What is genuinely unparked — the seam's existence is not it.** The seam, its type and its
schema are documented, and what that documentation describes is the seam and its schema, not
the remainder (`docs/qcx-run-schema.md`; the block's own consumers live in
the schema's own consumer sections and the key table). Two things are actually open:

- **The KS half-adapter** — `NOT LANDED`, per
  the engine-decorator-seam lane's own design section, which derived it in full and ran
  out of budget to write it *and* verify the energy against the composition convention. The
  enforcement contract's own rule applies here: "an unverified composition is worse than a
  refusal". It wants an enum plus an adapter
  beside `MakeRiJLinkKsHalf` (`driver/src/run_driver.cpp:3470`), an insertion at both KS
  arms, and the whitelist cell's removal. Its arithmetic is fixed there as
  `kCoulomb = H + 2*h.coulomb` and `kExchange = H - h.exchange`, against `RiFullFockHalves`
  (`integrals/include/qcx/integrals/ri_full_fock.hpp:379`) and the public `BuildFockHalves`
  (`:594`).
- **The disk rungs under KS and UHF** still refuse by name, and their refusal texts are now
  FALSE about the storage builder. `DiskRiFockBuilder` exposes the halves —
  `BuildCoulombOnly` (`storage/include/qcx/storage/disk_ri_fock_build.hpp:215`) and
  `BuildExchangeOnly` (`:251`), landed as its own change per
  the disk-rungs-coverage lane's record — while `RiJLinkDiskRungRefusalText()`
  (`driver/src/run_driver.cpp:1362`, "no per-spin adapter") and
  `RiJLinkKsDiskRungRefusalText()` (`:1376`, "exposes neither half") still say otherwise.
  The store's own unrestricted leg refuses `eri_cache_store` the same way (`:9484`). This is
  a driver-cell edit, not new storage machinery.

**Why this stage, and what closes it.** It is not a QFMM finding and this stage does not own
it. It is parked here because the sub-stage breakdown is where this plan's owned remainders live and a reader of
this plan must find it without a lane record. What closes it is the driver lane the coverage
record names: generalise the two adapters' builder parameter, re-point them on the
`engageDiskRung` path, delete both refusal texts and their call sites, and add the cell's
end-to-end test.

**Cross-reference, not re-derived here.** The rung's *selection* question is a separate item
at `docs/phase2/phase2-stage15-phase2-close-plan.md`'s "From the ladder's own selection"
backlog entry. The automatic fallback is unreachable at every settable memory cap, so
the rung is reached by naming it, and that section owes the three-way policy decision. This
section owns the member's remaining cells; neither item decides the other.

### Explicitly out of Stage 12's scope

- Any new QFMM algorithmic work (the done-work section: correctness and architecture are
  already done).
- GPU QFMM traversal, its own future increment per the Stage 11 framing correction above,
  now on firmer footing given the finding that the CPU data layout is stable.
- Exchange (K) support in QFMM, a deliberate and permanent architectural boundary rather
  than a gap (the done-work section).
- MPI-distributed QFMM (the master plan's own next stage after this one). MPI is the
  message-passing standard that lets one calculation run across several machines.

---

## Module bootstrap — concrete edits

This stage is mostly benchmarking/measurement work, not new module structure — no
DAG changes, no new modules. Concrete additions:

```
# integrals/tests/ (fixtures) + the landed benchmarks/ location
# (benchmarks/d2_crossover_benchmark.cpp is the comparative-benchmark precedent
# this stage extends — see the timing-harness sub-stage):
qfmm_fixture_large.hpp       # new — the spatial-extent fixture set
# benchmarks/d2_crossover_benchmark.cpp — extended, not duplicated
```

```
# integrals/include/qcx/integrals/qfmm_fock_build.hpp — update in place once
# the measured crossover has real data:
inline constexpr std::size_t kQfmmCrossoverBasisFunctionCount = /* measured value,
    or replaced by a small mechanism extension per the deliverable-shape decision —
    not pre-decided here */;
```

---

## Stage 12 exit checklist

- [ ] The fixture set spans both basis-function-count and spatial-extent axes. It
      includes at least one genuinely far-field-alive geometry per the accuracy-preset record's own
      criterion (non-vacuous at theta values the preset ladder actually uses).
- [ ] The timing harness produces reproducible (or explicitly noise-bounded)
      comparative measurements across QFMM/RI-J/direct.
- [ ] `kQfmmCrossoverBasisFunctionCount` replaced with a measured value (or a
      justified small mechanism extension per the deliverable-shape decision). A decision record records
      the measurement and methodology, closing the crossover-heuristic record's "honestly UNMEASURED" flag.
- [ ] The accuracy-preset record's preset error budgets re-validated (or tightened) against
      far-field-alive fixtures at scale. A decision record closes that record's own
      flagged gap explicitly.
- [ ] The C24 kLoose band re-run at the post-flip extent (`far_pairs = 65803`
      against the preset-ladder recalibration's `1997`), and its result recorded as an answer to the
      budget-versus-procedure question the C24 section poses. The band is re-run BEFORE any
      constant moves.
- [ ] The disk rung's remainder handed off with its landing state stated, not
      carried as open work. What is built (the seam, the wiring, the end-to-end
      test) is distinguished from what is not (the KS half-adapter, the KS/UHF disk
      cells and their now-false refusal texts).
- [ ] The phase status summary updated (`docs/phase2/steps_summary.md`), including correcting the stale "QFMM
      skeleton" label itself (the load-bearing prerequisite's own finding), not just adding a new line.
- [ ] Before this stage is picked up: the comparative-benchmarking question the plan originally left open
      is now answered. That track's harness is landed and its curated-set measurement runs are EXECUTING
      (2026-08-30), so this stage consumes it rather than duplicating it. Reconcile live
      with whoever runs those measurement runs (its c24h50 leg is held pending the QFMM cap-death
      re-verify), and route the formal resolution through Stage 15's comparative-benchmarking reconciliation.
      That reconciliation carries the **comparative-benchmarking** half only. The C24 half is
      received at this file's C24 section, since Stage 15's comparative-benchmarking backlog
      entry (`docs/phase2/phase2-stage15-phase2-close-plan.md`)
      and its QFMM-benchmark-adoption sub-stage state neither the overrun nor its resolution.

---

## DRAFT — amendments from the linear-scaling DFT and sparse-SCF consults (2026-09-08, pending verification)

**Status: DRAFT, appended only — nothing here overrides the ratified sections above.** Source:
the linear-scaling DFT architecture consult's QFMM error-control item and the
document-analysis pass's Stage-12 findings. The verify-first pass
applies before any of it becomes ratified plan text. All numbers below are LABELED ESTIMATES
until measured — data-before-defaults.

**Verify-first verdict integration (2026-09-10).** The verify-first pass over this draft section, recorded in
the lane's own integration record, CONFIRMed the placement, the
niedoida-as-ground-truth framing and the re-pointed crossover consumer. It ATTACKed the
violation-tolerance sourcing: "derived from the Phase 0 and accuracy-preset error-budget lines" conflated two
baselines that the accuracy-preset record itself records as four to five orders of magnitude apart and explicitly
unreconciled. The substitution below records the consequence: the preset-budget re-validation owes the design decision
(which baseline governs, or what reconciled combination) before any number can be pinned. The
tolerance itself stays measurement-gated.

### The linear-scaling DFT consult's correction step as a validation-plan element

That consult's closing attack item, QFMM error control, is absent from this plan. **Add
it: a post-SCF direct-J comparison at the converged density.** After the SCF converges
through QFMM's J, compute the direct (untruncated) J at the converged density and compare. On
violation, rerun at higher multipole order (the M2M/M2L/L2L ladder's L) or fall back to RI-J
for that system. This is a validation-plan element here, and it also feeds the QFMM production track's
own crossover-and-policy and production-benchmark steps.

- **Placement: a new sub-stage for post-SCF QFMM-vs-direct-J verification**, gated by
  the fixture set and the preset error-budget re-validation. The placement is a draft; the verify-first pass
  decides whether it folds into the preset-budget re-validation instead.
- **The violation tolerance has NO number in the consults, and it cannot simply be "derived
  from the Phase 0 and accuracy-preset budgets".** The accuracy-preset record itself records that its own QFMM
  multipole budgets — the error the far-field multipole approximation is allowed to carry — are 4-5 orders of
  magnitude looser than the Phase 0 closure-gate screening budgets, with the gap explicitly unresolved
  (the accuracy-preset decision record). The preset-budget re-validation's own far-field-alive
  measurement must first decide which
  baseline (or what reconciled combination) the post-SCF violation check is actually held to,
  before a number can be pinned. That decision is a design output this stage owes, not a lookup.
  The tolerance stays a LABELED ESTIMATE until then — data-before-defaults.
- **Ground-truth grounding (the niedoida digest):** niedoida has no FMM machinery. Use its
  screened-direct/DF-J Coulomb as the reference target: QFMM results for small/medium
  molecules must reproduce screened-direct J to tight tolerance. There is nothing to borrow or avoid
  algorithmically. niedoida numbers are ground truth for J, not a multipole source.

### The re-pointed crossover consumer (the explicit-opt-in model)

The measured-crossover sub-stage says the measured value "calibrates the algorithm
auto-selection cost table's `qfmm` entry".
The direct-default flip (2026-09-08) retired model auto-selection. An absent `fock_builder` now resolves `kDirect` at
every size, and RI-J/RI-JK/QFMM/GPU are **explicit opt-ins only**. The consumer of the measured
crossover is therefore re-pointed:

- the cost-table calibration stays (it is an estimator entry, not an auto-default);
- the SCF-facing consumer becomes an **explicit-opt-in advisory**. The measured crossover
  surfaces as a recommendation to the user/input layer, for example a note when QFMM is selected
  below the crossover, or when a large-system direct run could opt in. It is never a silent
  builder flip.

The deliverable-shape decision's discipline is exactly right: keep the mechanism, replace the
constant, and decide the mechanism's shape only
after data exists. The document-analysis pass flagged it as the discipline to keep, and this
amendment changes only the consumer's authority, not the mechanism. Timed windows are
interference-protected (the benchmark interference rule). Consume that track's curated-set
measurement output (its c24h50 leg held pending the cap-death re-verify). The decision-record
slot is re-derived at kickoff: the
live ceiling was the direct-default flip as of 2026-09-08, not the RI-J rung routing record.
