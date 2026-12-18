# Stage 14 — DFT Validation & Benchmarking: Coding-Agent Implementation Plan

**Repo:** `myamlak/bladawiec` (qcx). **Provenance:** this is Stage 14 of Phase 2, the
DFT-validation stage, which is the master plan's "DFT validation & benchmarking" outline under a
moved number. DFT is density-functional theory. The master plan's stage list was reshuffled on
2026-08-30: old Stage 12 (the non-CUDA backend) was dropped by the GPU-seam retirement, and the
rest shifted down (13→12, 14→13, 15→14). A reader holding an older copy of the master plan will
find this work at Stage 15 there. The reshuffle is applied to the landed master plan.
**Audience:** a coding agent.

Hard dependencies. **Stage 9** (the DFT/XC foundation stage, the `excgrid` re-shape): this stage
needs `excgrid` to validate against. There is no `dft-xc` module, and that framing was retired by
the excgrid re-shape decision record. That record put the grid and the XC (exchange-correlation)
terms in a standalone in-tree repository, with generated kernels as the implementation and Libxc
reached only through its Python-side reference for verification. And **Stage 10** (RKS/UKS
integration): RKS and UKS are the restricted and unrestricted Kohn-Sham methods, and both have to
exist before anything can be cross-checked end-to-end.

Soft dependency: **Stage 11** (GPU DFT compute). If that stage has landed by the time this one
starts, its results fold into this stage's cross-checks as well.

**Repo-state reconciliation (2026-08-30, plan placement):** authored against origin/main as it
stood then, and reconciled against local main 341 commits later. Deltas since:

- The comparative-benchmarking track and its plan document have moved. Its harness construction
  (runners, case manifests, orchestrator and report, crossover benchmark) landed 2026-08-29, and
  its measurement runs are executing. The harness half of this stage's opening question therefore
  resolves to "executed and reusable". The earlier note here that the harness was confirmed
  not yet executed is corrected below.
- The grid-error budget line no longer has to be defined. It was already defined: the grid term
  has a slot in the precision-and-residency design's budget arithmetic, and the accuracy presets
  (the named accuracy settings the engine offers) carry a named per-preset grid-error budget.
  It was defined before stages 9–11 started precisely
  so this stage could measure against it. What sharpens here is the task, from "define a budget
  line" to "measure and report against the line that exists".
- The decision-record tail has moved well past where this plan assumed it was when written.
  Re-derive the next free decision-record slot at kickoff rather than trusting any position
  recorded here.
- The SYCL/OpenCL removal landed 2026-08-29, in three commits: the SYCL stub, the OpenCL/VexCL
  fallback layer, and the WSL disk cleanup that followed, all committed locally.

**Status:** complete and coding-agent-executable, with a major grounding correction: **this stage
is not starting from scratch.** A detailed, already-landed plan for the Hartree-Fock-scoped sibling
of this work, the comparative-benchmarking track, already exists. It explicitly excludes DFT by its
own stated scope boundary, and it hands this stage a direct infrastructure template to extend
rather than reinvent. Its harness core has now also *executed* (2026-08-29). The section below is
about what to reuse, not what to discover.

---

## Before you start

- **Re-verify state as always** — run `git log --oneline -5` first.
- **The OpenCL/SYCL removal has landed** (2026-08-29, the same three commits, committed
  locally). This stage builds on the post-removal tree, where CUDA is the only shipped GPU path.
- **niedoida relevance is already covered by Stage 9's own plan.** That plan's
  verification-harness section already designed the pylibxc/pyscf verification harness this stage
  extends, and pyscf is the Python reference implementation this project validates against. Do not
  re-investigate it fresh here: re-deriving it would duplicate work already done, not add rigor.
- **Read the comparative-benchmarking plan before starting this stage's
  actual implementation.** This plan cites it extensively but does not reproduce it. The harness
  shape, fairness protocol, and reporting conventions it defines are the template the decisions
  section below builds on. The harness itself has landed; see the reusability subsection below.

---

## What already exists that this stage must reuse, not rebuild

### The comparative-benchmarking harness, explicitly scoped to exclude DFT

That plan states its own scope boundary verbatim:
*"Scope boundary (per plan-of-plans Track D): RHF/UHF Phase-1 only. No DFT, no MPI, no post-HF, no
gradients."* MPI is the message-passing standard that lets one calculation run across several
machines. This is not an oversight this stage needs to work around. It is a deliberate boundary,
and this stage is precisely what sits on the other side of it.

**Execution status has moved since this plan was written.** The CCCBDB validation track's record
left a note that the comparative-benchmarking plan "must shift to a free slot at implementation".
That note has been consumed: the harness construction landed 2026-08-29 and the measurement runs
are executing as of 2026-08-30 (see the phase status summary's entry for that track). The harness
code exists in-tree and is the direct substrate for the harness-extension sub-stage below. The
slot note is moot.

**What this stage reuses directly, from that plan's own package-set-through-implementation-steps
sections:**

- the WSL-pyscf bridge (`tools/bench/qcx_runner.py`/`pyscf_runner.py`);
- the case-manifest pattern (`tools/bench/cases/*.toml`);
- the fairness protocol — matched molecule/basis/method/thread-count, median+MAD reporting, and
  the slower-run-median thermal-drift rule;
- the claim-labeling taxonomy;
- the package set, pyscf mandatory and psi4 optional, both already DFT-capable, so no new
  package decision is needed.

The claim-labeling taxonomy matters here for a specific reason: it already separates an
algorithm-choice claim from an engine-speed claim. A qcx-versus-pyscf DFT timing comparison has the
exact same ambiguity that the comparative-benchmarking track already worked out for
Hartree-Fock's direct-versus-RI-J case (RI-J is the resolution-of-the-identity approximation to the
Coulomb term): is this a Libxc-versus-hand-rolled-functional claim, or an
engine-speed claim?

### Stage 9's verification harness — the isolated-functional-value half of this stage is already designed

Stage 9's plan already specified two things. The first is `pylibxc`-based point checks for ported
literature functionals: the isolated exchange-correlation energy and potential at a known density,
with no SCF needed. The second is the finite-difference and exact-condition harness for genuinely
novel functionals.

**This stage does not redesign that harness. It consumes it**, and adds the piece Stage 9's own
scope did not cover: full-SCF, whole-molecule validation. Stage 9's harness validates the functional
in isolation. This stage validates the converged RKS/UKS result that functional produces inside an
actual SCF run.

### Stages 10 and 11 already did the end-to-end cross-check once — this stage generalises it

Stage 10's exit checklist already required "an RKS and a UKS run cross-validated against pyscf for
at least one molecule and one functional". Stage 11's required the GPU path to agree with the CPU
path within a certified bound.

**The actual job here is turning "at least one" into a systematic sweep.** Every functional in
Stage 9's coverage list, across a real molecule set, following that track's own curated-set
precedent (see the harness subsection above) rather than an ad hoc list. That is, not just whatever
single test case Stage 10 happened to pick.

### A courtesy correction: Stage 12's benchmark work overlaps with the comparative-benchmarking track — flagged, not fixed here

The comparative-benchmarking plan's own qcx-internal crossover benchmark section already scopes
almost exactly what Stage 12 (QFMM crossover validation) independently designed. It is a new
`benchmarks/d2_crossover_benchmark.cpp` measuring `DirectJkFockBuilder`/`RiJkFockBuilder`/
`QfmmJBuilder` wall time across a molecule family from ~14 to ~840 basis functions, and it carries
the identical warning about far-field-aliveness that Stage 12's plan raised independently. A
crossover is the system size at which one of those builders becomes the better choice, and QFMM is
the fast multipole method, which computes far-field Coulomb interactions cheaply. The warning comes
from the QFMM accuracy-preset record, the Stage 3 QFMM
step that measured the multipole budgets (the error the far-field multipole approximation is
allowed to carry): with the extent-padded octree boxes, a loose theta makes
the far field dead across the chain fixtures in range, so every preset degenerates to the exact
direct build and the ladder stops being an accuracy ladder at all.

**This was not known when Stage 12's plan was written, and it has now partially mooted itself in
the good direction.** The crossover harness landed 2026-08-29 and its measurement runs are
executing. The reconciled Stage 12 plan
(`docs/phase2/phase2-stage12-qfmm-validation-plan.md`, 2026-08-30) consumes that track's harness
rather than duplicating it, with the spatial-extent fixture axis as its genuinely new piece.

This is not this stage's job to fix, because QFMM is orthogonal to DFT, but it is flagged here
because it surfaced during this stage's own research pass. See Stage 15's own cross-reference for
where it gets formally resolved.

---

## Decisions

### Comparison package: pyscf as primary, following that track's precedent

Stage 9 chose niedoida's codegen mechanism over linking Libxc directly, with Libxc consumed only
through `pylibxc` for isolated point-checks. **For whole-SCF, package-level comparison, pyscf is the
natural primary reference.** It is already that track's mandatory package, and already this
project's established validation dependency, the CCCBDB validation track's provenance pins. Since
pyscf itself wraps Libxc internally, a pyscf full-SCF cross-check transitively validates against
Libxc-quality reference functionals even though qcx itself never links Libxc.

This neatly closes the loop Stage 9 opened: Libxc's authority reaches this project's validation
story through pyscf, without ever being a qcx build dependency.

### Grid-integration error gets its own reported budget line

The existing error-budget conventions were designed for Hartree-Fock, which has no grid-quadrature
error source at all. Those conventions are the accuracy presets, plus the convention-gap handling
the CCCBDB validation track worked out for cartesian-versus-spherical basis functions. DFT
introduces a grid-quadrature error: the finite angular and radial grid truncates what should be an
exact integral.

**This error must be reported and tracked as its own line**, separate from basis-set error and
SCF-convergence error. That follows the master plan's own original framing for this stage: grid
integration error is a distinct numerical error source that DFT introduces and Hartree-Fock never
had.

Reconciliation (2026-08-30): the budget *line itself* is already defined. The grid term has its
slot in the precision-and-residency design's budget arithmetic, and the accuracy presets carry a
named per-preset grid-error budget, defined before stages 9–11 started precisely so this stage
measures against it. What remains is the measurement: report energy differences across at least two
grid densities as the grid-error estimate against that line, alongside the pyscf-comparison error,
and **not merged into one undifferentiated number**. The grid densities come from the
accuracy-preset ladder that Stage 9's grid module inherits from Stage 7.2.

### Sweep shape: Stage 9's coverage list crossed with that track's curated set, not a new ad hoc set

Reuse that track's curated molecule set directly, rather than inventing a separate DFT-specific
molecule set from nothing. The manifests now exist in-tree: `tools/bench/cases/*.toml` and the
`tools/bench/molecules.py` generators, landed 2026-08-29. Extend them with whatever DFT-specific
cases are actually needed, for example an open-shell case for UKS, which the Hartree-Fock set may
already cover through its UHF entries. Do not duplicate the small-molecule end of the range.

---

## Sub-stage breakdown

### Confirm that track's harness is either executed or reusable as it stands

**Delivers:** either that track has been executed by the time this stage starts, in which case its
harness code exists and this stage extends it directly, or it has not, in which case the opening
task is confirming the harness *design* in its plan document is still current before building on
it. The first case is already the state as of 2026-08-30, with the construction landed and the
measurement runs executing. Not re-executing that track itself, which is out of this stage's scope
and belongs to whoever owns that track.

**Gated by:** nothing — this is where the stage opens, and it is mostly a status check.

### Extend the comparative harness to RKS/UKS

**Delivers:** the DFT-method equivalent of that track's `qcx_runner.py`/`pyscf_runner.py` pair. Same
fairness protocol, same claim-labeling taxonomy, extended to accept a functional selection on both
the qcx and pyscf sides. That selection is the functional-selection schema field Stage 10 added.

**Gated by:** the harness confirmation above, and Stage 10 — the `MethodType::kRks`/`kUks`
enumerators have to exist to drive it.

### Functional × molecule sweep

**Delivers:** the systematic sweep decided above. Every functional on Stage 9's coverage list,
against the extended molecule set, producing per-case energy agreement against pyscf, and following
the same tiered PASS/WARN/FAIL verdict pattern the CCCBDB validation track's runner already
established.

**Gated by:** the harness extension above.

### Grid-integration error reporting

**Delivers:** the dedicated error-budget line decided above. Energy differences across at least two
grid resolutions, reported and tracked separately from the pyscf-agreement number, for every case
in the sweep above.

**Gated by:** the sweep above (it reuses the same case set).

### The carried-forward item this stage owns: grid pruning (owner ruling 2026-09-13, DATA-GATED)

**Registered here 2026-09-18.** The carried-over grid-pruning item is routed out to **this stage**,
and until 2026-09-18 this plan did not name it. The owner's own words are *"Attach
the item to Phase 2 Stage 14 (DFT validation), which already owns the grid-integration error
budget"*, quoted above as they were given. Its entry in the carried-over register, its ledger entry
and this section are now the three places it can be found.

**What it is.** The matched-label point-count gap. At the **same nominal (75,302)** grid, pyscf
generates **43,760** points, its `nwchem_prune` default, against the nominal 3×75×302 = 67,950.
qcx's grid is **uniform at 67,952**, so qcx evaluates **~55 % more points at the same label**. The
ruling's own reading is that this makes qcx *"the more accurate side of the comparison for exactly
that reason"*. Pruning is planned **nowhere** in the plan set, and the engine has no primitive for
it: `XcGridSettings` (`grid/include/qcx/grid/xc_grid_engine.hpp:25-32`) carries **one global**
`angularPoints` (`:27`), a single Lebedev size for the whole molecule. A per-atom radial/angular
pruning rule therefore has nothing to attach to.

**The schema item travels with it.** The grid had no input path at all until 2026-09-17, so a
pruning knob is unreachable without the same schema work. That input path landed in two commits,
and it is the schema half this item would build on.

**What closes it — the measurement, before any implementation, and it is partly in hand.** The
ruling asks for the measurement rather than an implementation. That measurement is **point counts,
the accuracy delta across grid levels, and what the two mechanisms the engine already has
capture**: `trimWeight = 1e-15` point dropping, and `shell_screening.hpp`'s per-shell density
screening (screening is the practice of skipping contributions whose size a bound proves is
below a chosen threshold). An implementation increment follows **only if the trade prices out**.

Already measured: the point-count gap above, and the grid-level accuracy delta — Stage 10's
end-to-end cross-check floor **+2.609e-06 Ha** at the shipped grid against **+7.276e-07 Ha** at a
common (150,434), with the residual shrinking **3.6×** under refinement. What is not measured is
what the two existing mechanisms already capture, and that is what whoever picks this up owes to
begin with.

**Two constraints travel with it, and both are the owner's own.**

**The enforcement contract's reasonable-defaults rule.** *"reasonable defaults, NOT a revived
precision machinery"*. A pruning rule that becomes a new accuracy dial is the thing that rule
forbids. The item's own framing is that pruning buys **cost at equal accuracy**, not accuracy.

**The data-before-defaults rule.** Every crossover and threshold number stays a **LABELLED
ESTIMATE** until the Phase-3 crossover curves measure it. **A pruning default therefore cannot
land from this item on this item's own numbers.** A default measured only here is an estimate and
must be labelled one.

**The tension, named rather than smoothed, and it is why this section exists at all.** An owner
ruling recorded in the coordinator timetable entry for 2026-09-01 (owner 2026-09-13)
froze **new** Phase 2 routing until the carried-over work closes: *"Nothing new routes to Phase 2
from the intake"*. The grid-pruning ruling is an explicit, knowing, **single-item owner override**
in that direction. It does **not** unfreeze the other frozen items and does **not** re-open the
intake's routing rule.

**Where it sits in this stage's own work.** It rides the grid-error budget line above, the same
measurement surface, and it is **not** a new sub-stage. The ruling's placement is a home, and this
stage is *"needed"* for it only in the sense that Stage 14 reports the number pruning would move.

**The work waits with the rest of Phase 2 until the carried-over work closes.**

### Decision record

**Delivers:** a decision record at the next free slot, and **that slot must be re-derived at
kickoff**, as the exit checklist below already says, rather than trusting any position written
here. The record carries the package and environment pins, the functional × molecule sweep
results, the grid-error budget findings measured against the line the accuracy presets define, and,
per the courtesy correction above, an explicit note on the crossover-benchmark overlap with that
track, pointing at wherever that gets resolved (Stage 15, the close).

**Gated by:** the sweep and the grid-error reporting above.

### Explicitly out of scope

- Executing that track itself — Hartree-Fock only, a different track's job.
- The QFMM crossover benchmark — that track's own territory, not this stage's.
- Performance or wall-clock DFT benchmarking against pyscf.

This stage validates correctness. A DFT performance comparison, if wanted, is its own future track
mirroring that track's own correctness/performance split.

---

## Module bootstrap — concrete edits

```
# tools/bench/ — extend the existing runner pair, not a parallel new directory:
tools/bench/qcx_runner.py       # extended — functional selection param
tools/bench/pyscf_runner.py     # extended — pyscf's own KS driver, functional param
tools/bench/cases/*.toml        # extended — DFT-method case entries alongside
                                  #   the existing HF ones
```

```
# A new grid-error-specific reporting piece — location not fully decided here
# (tools/bench/report.py extended, or a standalone script — a real implementation
# choice for whoever picks up the grid-error reporting, not resolved in this pass):
tools/bench/grid_error_report.py   # new, tentative
```

---

## Stage 14 exit checklist

- [ ] That track's harness status is confirmed before extending it — construction landed 2026-08-29
      and the measurement runs were executing at plan placement, so re-confirm at pickup.
- [ ] `qcx_runner.py`/`pyscf_runner.py` accept a functional-selection parameter on both sides. The
      fairness protocol is unchanged from that track's own.
- [ ] Every functional on Stage 9's coverage list is validated against pyscf across the extended
      molecule set, with tiered PASS/WARN/FAIL verdicts recorded.
- [ ] Grid-integration error is reported as its own line for every sweep case, not merged into the
      pyscf-agreement number.
- [ ] **The carried-forward grid-pruning item:** the pruning measurement is reported — point counts,
      the accuracy delta across grid levels, and what `trimWeight = 1e-15` point dropping and
      `shell_screening.hpp`'s per-shell density screening already capture — with the
      reasonable-defaults rule (*reasonable defaults, not revived precision machinery*) and the
      data-before-defaults rule stated on any default it proposes. An implementation increment lands
      only if the trade prices out.
- [ ] The decision record lands, including the explicit crossover-benchmark overlap note.
- [ ] The phase status summary updated (`docs/phase2/steps_summary.md`).
- [ ] Before this stage is picked up: resolve the crossover-benchmark overlap with whoever is
      implementing Stage 12 and the comparative-benchmarking track. This plan flags it, Stage 15
      (the close) formally resolves it, and the reconciled Stage 12 plan already consumes that
      track's landed harness. Still, do not let the two efforts drift apart in the meantime, since
      that track's measurement runs are executing.

---

## DRAFT — amendments from the validation-gap consults (2026-09-08, pending verification)

**Status: DRAFT, appended only — nothing here overrides the ratified sections above.** Sources: the
consult that mapped this phase's still-owed validation coverage and named a gradients-consistency
requirement among the gaps; the consult that fixed the measurement set for the dense-fallback
threshold; and the document-analysis pass's findings on Stage 14. The verify-first pass applies
before any of it becomes ratified plan text. All threshold numbers below are LABELLED ESTIMATES
until measured — data-before-defaults.

**Verdict integration (2026-09-10).** The verify-first pass over this draft section (recorded in
the lane's own integration record) CONFIRMED the gradients-consistency
requirement itself, the separate-reporting discipline, and the fixture-joining mechanism. It
flagged the "activates the moment any gradient validation enters the matrix" framing as
underspecified on ownership. The bullet below closes that gap: Stage 14 owns the evidence that the
gradient path reused the energy-path thresholds. The gap < 0.05 Ha dense-fallback trigger (Stage 10's
own) and any gradient-consistency tolerance stay measurement-gated, because no gradient path exists
yet to pin one.

### The gradients-consistency requirement

The amendment map carries an item "Gradients consistency → Stage 14 plus the cost-table scope", and
it is missing from this plan. **Add it: the truncation and screening thresholds applied in the SCF
energy path must be REUSED in gradient
evaluation, either identically or explicitly tightened with justification.** Gradients that
re-derive independent thresholds produce forces inconsistent with the
energy's density (the open item's nuclear-derivative noise limit).

- Landing shape: this stage currently has no gradient scope. The requirement lands as an entry in
  the validation matrix that ACTIVATES the moment any gradient validation enters the matrix, and it
  binds the cost-table scope the same way.
- Reporting: a gradient-consistency error line, energy-path density versus gradient-path density,
  reported on its own and not merged into the pyscf-agreement number. That is the same discipline
  the grid error line already applies.
- **Ownership, stated explicitly:** the check that the gradient path REUSED the energy-path
  truncation thresholds — rather than silently re-deriving them, or tightening them without a
  recorded justification — belongs to whoever builds the reporting above: Stage 14. Stage 10's
  post-lean `scf/` increment owns the threshold derivation, and Stage 14 owns the evidence that the
  gradient path consumed it, as a named deliverable of that validation-matrix entry when it
  activates.
- The thresholds themselves stay measured (data-before-defaults); the requirement is about
  CONSISTENCY of reuse, not about pinning numbers here.

### The measurement-set fixtures joining the validation matrix

The fixture set the dense-fallback consult fixed joins this stage's validation matrix: **the acene
ribbons**, the gap sweep, where small HOMO-LUMO gaps probe the gap-estimator dense fallback, and
**the metallic lithium cluster**. They join via the manifest extension (`tools/bench/cases/*.toml` +
`tools/bench/molecules.py`), not as an ad hoc set — the same discipline as the reuse of that
track's landed curated manifests above.

- The gap-estimator dense-fallback threshold is a LABELLED ESTIMATE (gap < 0.05 Ha → dense path)
  until these fixtures measure it.
- Ownership: the fixtures live in this stage's matrix, and the threshold derivation belongs to the
  post-lean `scf/` increment that Stage 10's own draft amendment calls for. This stage supplies the
  fixture coverage; that increment owns the number.

### Also from the document-analysis pass (fold in at pickup)

- Prune the sweep to the ratified minimal set, the coverage overreach that pass flagged: the sweep
  covers Stage 9's coverage list as it actually lands, nothing more. pyscf-primary stands, per the
  external-tools policy.
- Decision-record slot: re-derive at kickoff.
