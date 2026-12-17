# Stage 15 (renumbered back from Stage 16) — Closing Phase 2: Consolidation and Sign-off

**Repo:** `myamlak/bladawiec` (qcx). **Source doc:** not part of the original master
plan's Stage 9-15 list. This stage is new, proposed here because Stage 14 (this
session's own prior document) is the last stage the master plan actually named, and
this whole planning exercise has accumulated a real, specific backlog of unresolved
cross-references, stale doc labels, and unrecorded decisions across Stages 9-14 that
needs a landing place. **Precedent:** Phase 1 closed with its own final closing-checklist
section, headed "Phase-1 closing checklist", embedded in that phase's overall
implementation plan rather than standing as a
separate document. This stage does the equivalent work for Phase 2, as its own document,
since Phase 2's plan is split across many files rather than one. **Audience:** a
coding agent, or more likely a human reviewer working through a checklist. Most of
this stage's items are "record a decision" or "fix a doc," not new implementation.

**Repo-state reconciliation (2026-08-30, plan placement):** authored against
origin/main as it stood then; reconciled against local main 341 commits later.
Four deltas (marked inline below). The naming collision between the master plan and the
old plan-of-plans is ALREADY resolved by the per-phase folder regime: the master plan
lives at `docs/phase2/phase2-master-plan.md`, and the old root-level plan-of-plans is now
the Phase-1 hardening plan-of-plans. The master-plan renumbering
was APPLIED at plan placement on 2026-08-30, and this document's own landing was the
trigger. The SYCL/OpenCL removal landed by the GPU-seam retirement record (2026-08-29,
committed locally). The newest decision record is now the RI-J (resolution-of-identity)
rung driver-reachability routing, where the earlier note had the RHF default starting-guess
rewrite as the newest.

**Renumbering (2026-09-12, the symmetry-parity promotion) — this document's own
rename back.** Earlier on 2026-09-12 a new Stage 15 (symmetry parity across
the builder families) was inserted before this close, which shifted 15 → 16. The file
was `git mv`-ed to a name carrying the new number, the heading carried the old
number, and the sub-stages were renumbered along with it. **The same day the owner
promoted that symmetry work OUT of Phase 2.** Its conditional ("if symmetry turns out
very useful to use in full") was MET by measurement: 3.70x fewer ERI (electron-repulsion
integral) blocks on the grid's own fixture. It now lives in the carried-over post-Phase-1
arc, as its own symmetry plan, reached through the staged post-Phase-1 plan's
symmetry-parity item. Phase 2 therefore has no Stage 15
symmetry item again, and this close reverts to **Stage 15**: the file was `git mv`-ed
back to `phase2-stage15-phase2-close-plan.md`, the sub-stage numbers moved back with
it, and the symmetry-parity backlog section the insertion added is **withdrawn**. The
parity caveat it carried moved with the work, into the symmetry plan's own
symmetry-column and dependencies-and-boundaries sections, because the defaults-campaign
numbers it guards are the arc's, not this phase's. The 2026-08-30 renumbering note above
is the historical record of the *previous* renumbering and its text is unchanged.
Historical records outside this file (the Phase 1 plans, the decision records and the
lane records) that cite the round trip are point-in-time documents and were
deliberately NOT rewritten. The lane report for that rename lists the ones whose referent
is now a different stage.

**Status:** COMPLETE as a coding-agent-executable plan. Every item below traces back
to something a specific prior stage's plan (this session's own output, Stages 9-14)
already flagged as outstanding. This document's job is collecting them into one
place, not discovering new ones.

**Scope widened 2026-09-17 — this close now executes LAST over Stages 16-18 as well.**
Three stages were ADDED to the phase by owner ruling: derivative integral
infrastructure = Stage 16, the DFT derivative layer = Stage 17, and CPHF/CPKS orbital
response (the coupled-perturbed equations solved for perturbed orbitals) = Stage 18. See
`docs/phase2/phase2-master-plan.md`'s added-stages block and
its derivative/response sequencing notes. **No existing stage was renumbered**, so this
close keeps the number **15** and the three new stages carry higher numbers than it.
The *sequence*, which the master plan's sequencing notes state authoritatively, is
**Stage 19** → Stages 9-14 → 16 → 17 → 18 → **this stage**. Two consequences follow for this document.
The re-verification item below, and every sweep that reads "Stages 9-14", now cover **16-18**
too, whose decision records (the orbital-response module-placement decision among them)
and doc ripples are this close's to collect. And the sentence above is unchanged: the
items *below* still trace to Stages 9-14's own flags. The new stages' backlog is
named by the master plan's header (the phase-status generator's own entries for Phase 2,
and the after-Phase-1 plan's start-condition table) rather than discovered here.

---

## Before you start

- **Re-verify state as always** — `git log --oneline -5` first, and re-check which
  of Stages 9-14 **and the added Stages 16-18** have actually landed by this point,
  since this stage's checklist items are only actionable once their source stage has
  shipped.
- **OpenCL/SYCL removal — landed by the GPU-seam retirement record** (2026-08-29,
  the three commits that removed the SYCL stub, the OpenCL/VexCL fallback layer and the
  WSL disk cleanup that followed, committed locally). The Stage 13 backlog entry below
  records the resolution and what remains: the push confirmation when the standing
  push gate opens.

---

## Consolidated backlog, by source stage

### From Stage 9 (`excgrid` foundation; the heading said `dft-xc` until 2026-09-13)

- **Record the Libxc-versus-port decision as a decision record.** Flagged in
  that stage's own plan as a recommended follow-up and never actually done across any
  later stage's plan. **DONE. Corrected 2026-09-13: the note here read "still
  outstanding (re-verified 2026-08-30: no Libxc mention in the decision records)" and
  that is false.** The excgrid re-shape record *is* the
  record that closes it, and a case-insensitive search for Libxc across the decision
  records returns **6** lines. The 2026-08-30 re-verification was true when made and was
  never re-run.
- **~~Fix `architecture.md`'s stale "Treutler-Ahlrichs radial" claim~~ — DONE, and
  this entry was stale when it was written.** Struck 2026-09-12 after a measurement
  rather than a reading. `docs/architecture.md` says "Murray-Handy-Laming radial,
  Lebedev angular — not Treutler-Ahlrichs". It does not merely agree with the
  landed code (`grid/include/qcx/grid/radial_grid.hpp:12-13` cites the MHL paper): it
  explicitly DISCLAIMS the scheme. The excgrid re-shape record
  (an earlier citation of it now falls inside the direct-default flip
  record) records the fix as landed with that record ("Treutler-Ahlrichs →
  Murray-Handy-Laming"). So the deliverable is closed and there is nothing to fix.
  **The correction here is the deletion, not a doc fix.** Worth naming how it hid: this
  file was `git mv`'d and renumbered twice on 2026-09-12, and its content was re-read
  for the NUMBER only. A renamed deliverable list is exactly where a completed item
  survives as open.
- **Resolve the plan-of-plans naming collision** (that plan's own
  naming-collision item) — **RESOLVED at plan placement (2026-08-30)**: the per-phase
  folder regime landed the master as `docs/phase2/phase2-master-plan.md`, and the old
  root-level plan-of-plans was renamed to the Phase-1 hardening plan-of-plans (which
  explicitly scopes DFT out).
  No action remains.

### From Stage 10 (RKS/UKS/ROKS SCF integration)

- **Record the additive-versus-CRTP SCF (self-consistent field) seam decision as a
  decision record.** Flagged as "genuinely disputable, worth a reviewer's explicit
  sign-off" in that stage's own exit checklist, not yet done.

### From Stage 11 (GPU DFT compute path)

- **Resolve the open question that stage's plan left on device-side emission**: does
  Stage 9's committed, Yacas-generated functional C++ need CUDA-specific emission
  changes (`__device__` annotations) to be callable from the device kernel? That
  stage's exit checklist required this be "actually resolved, not left open at this
  stage's completion" — check it landed.

### From Stage 12 (QFMM crossover/preset validation)

- **Reconcile with the comparative-benchmarking track's own crossover-benchmark plan**
  (Stage 14's plan flagged this explicitly: that track's own already-detailed plan,
  in its crossover-benchmark
  and implementation-steps sections, scopes almost exactly the same
  `benchmarks/d2_crossover_benchmark.cpp` work Stage 12's plan independently designed).
  **This stage is where that reconciliation actually happens.** The question has
  partially answered itself since the plan was written. That track's harness construction
  landed (2026-08-29) and its curated-set measurement run is executing, and the
  reconciled Stage 12 plan (`docs/phase2/phase2-stage12-qfmm-validation-plan.md`,
  2026-08-30) already consumes that harness, with the spatial-extent fixtures as its
  genuinely new piece. What remains here is the *formal* resolution:
  - Read both plans side by side. That track's crossover-benchmark section is more
    concretely specified (exact file paths, the mandatory-BLAS-runtime trap
    `qcx_apply_blas_runtime`, the exact molecule range ~14→~840 basis functions
    including C12H26/C24H50). **Recommendation: the comparative-benchmarking track's own
    harness-construction and measurement steps supersede Stage 12's benchmark-harness
    sub-stages as the actual
    implementation steps.** Stage 12's plan is retained only for its stale
    skeleton-label correction and gap analysis (the accuracy-preset gap and the
    crossover-heuristic gap), and for its fixture-set, benchmark-axis and
    crossover-threshold decisions (its fixture-axis reasoning, which that track's own
    far-field-aliveness warning already independently confirms). It is not retained for
    its own benchmark-harness sub-stages.
  - Concretely: Stage 12's benchmark-fixture-set and timing-harness sub-stages are
    replaced by that track's own implementation steps. Stage 12's crossover-threshold
    re-derivation and preset error-budget re-validation remain this project's own work,
    now fed by that track's harness output instead of a duplicate one.
  - That track's own exit path already names the decision slot for this: the N₁ and N₂
    crossover numbers, and whether the QFMM-versus-RI-J crossover heuristic's 500
    placeholder still stands, were meant for **the CCCBDB validation track's record**.
    But the CCCBDB validation track claimed that slot first (confirmed in that record's own "Coordination"
    note). **Whoever executes this reconciled work needs a fresh decision-record slot** —
    the next free one after the RI-J rung driver-reachability routing record as of
    2026-08-30, or later depending on what's landed by then — and not the CCCBDB record,
    which is taken.
- **The phase status summary's stale "QFMM skeleton" label — DONE, and closed here.**
  This was a doc-accuracy fix independent of the comparative-benchmarking reconciliation
  question above, and it did not wait for it. The phase status summary no longer carries
  the label, so nothing is owed on it. It was recorded as outstanding at reconciliation,
  2026-08-30, when the global entry read "Stage 3: QFMM skeleton", citing the Stage 3
  QFMM decision records beside it.

### From Stage 13 (MPI-distributed Fock build)

- **Record the `ExecutionContext` minimal-scope decision and the static-first
  sequencing decision as decision records.** Both were flagged as disputable calls
  needing a reviewer's sign-off in that stage's own exit checklist.
- **This is the formal resolution point for the OpenCL/SYCL removal**, promised in
  Stage 10's and Stage 11's own opening notes and in Stage 12/13's own headers.
  Resolution state at plan placement (2026-08-30): the removal LANDED by the GPU-seam
  retirement record (2026-08-29, the same three commits, committed locally — push
  state per the standing gate). The master plan's Stage 12 entry is a dated drop note for
  that record. The renumbering (13→12, 14→13, 15→14, plus the new Stage 15 that was
  then the close, whose 2026-09-12 round trip through Stage 16 and back is recorded in the
  header) IS reflected in the landed master plan document, not just chat output. **What
  remains:** recording the push confirmation when the standing push gate opens, and a
  re-sweep for any surviving pre-removal stale references.

### From Stage 14 (DFT validation & benchmarking)

- **Record that stage's decisions** (pyscf-as-primary-reference, grid-error-budget
  treatment, molecule/functional sweep shape) alongside that stage's own
  decision-record sub-stage. If that sub-stage already covers this, this item is closed
  by reference, not duplicated.

### Withdrawn 2026-09-12 — the symmetry-parity backlog section

The symmetry-parity insertion added a backlog section here ("From Stage 15, symmetry
parity across the builder families", carrying the audit's carry-over, the parity caveat
for the phase's closing numbers, and the rule that the close's own symmetry checklist
entry is a finding rather than a merge). The work it described was promoted out of Phase 2
the same day, so the section is withdrawn. The symmetry plan now owns all three items:
its composability, remaining-paths-audit
and symmetry-column sections, plus its dependencies-and-boundaries section, where the
caveat moved with the numbers it guards (the arc's defaults campaign's, not this
phase's). Nothing here verifies that work at phase close. The pointer is kept only so a
reader of this backlog does not re-derive it.

---

### From the ladder's own selection (no source stage; parked 2026-09-18)

- **The automatic disk fallback is unreachable at every memory cap. The disk rung is
  reachable only when asked for by name.** This is a **design question, not a bug**:
  nothing misbehaves at any cap, and the rung engages exactly when the estimate genuinely
  cannot fit the budget. The decision this section asked for is **taken** (see the block
  below): the surface stays nominal on purpose, and what gets corrected is the telling
  rather than the behaviour. Recorded here so it is not re-derived.

  **The measured state, both paths.** Under `[method] ri_tensor_mode = "disk"` the knob
  **needs the budget path**. `memory_cap_gib = 0` keeps the legacy null-budget path, and
  that path's engine ladder **never refuses**. Since the disk rung is the ladder's LAST
  rung, a refusal is the only thing that can engage it, so a zero cap makes the knob
  inert rather than effective (`docs/qcx-run-schema.md`, the family's own
  refusal text). At a **positive** cap the estimate fits at benchmark tiers, so the
  ladder never refuses either. Both paths therefore end in the same place: the disk
  rung is reached by **naming it**, never by the ladder falling to it.

  **This is already recorded as a deliberate interim state, not as an accident.**
  The adaptive-memory plan (the disk rung's trigger-surface
  paragraph) puts v1 engagement at **EXPLICIT OPT-IN**, a driver knob routed through
  the resource-caps work, with automatic selection **deferred until the
  measured crossover** (the stage-2 production-remainder plan's selection section, and
  the RI-J streaming-versus-recompute crossover measurement that plan owns): *"the disk
  rung's engagement is opt-in-then-measured."* What that paragraph left implicit is the
  finding above. The deferral did not merely postpone automatic selection. It made the
  automatic path **unreachable at every settable cap**, so "deferred" and "absent" are
  the same state from a user's seat.

  **What exists today, and why.** The force is a key of its own,
  `[diagnostics] force_disk_ri = true`, and it exists precisely so a disk cell's record
  is not a lie. Under the old shape a `disk` request at a benchmark tier silently ran
  the in-memory builder under a `disk` label. That silent substitution is one member of
  the class the decision records list when they forbid label-without-behaviour: the
  `gpu_split` catch-all, the disk rung swapped for the in-memory path, and the cached-ERI
  "disk full" path with no request path at all. The force key is that class's fix.
  It makes the driver skip the composed in-memory ladder entirely and construct the
  storage-module disk-backed builder directly, at any size and under any cap. It is a
  measurement and diagnostic override, not a rung selector and not the production path.
  The ladder's own semantics are untouched and disk stays its last rung. Its record is
  the forced-disk lane record (2026-09-12). The shape it replaced is retired: the rung
  key takes `auto` and `disk` only, the word that used to spell the force there is
  refused by name with the force key as the remedy, and a force is never read as a rung
  choice. The run record states the override, so a forced cell is never read as a plain
  disk cell.

  **The decision, taken — keep opt-in-only, and correct the telling.** The three shapes
  were weighed and the first was chosen. The automatic fallback stays absent, and what
  changes is a sentence. Where the ladder is described, it should say plainly that the
  disk rung is entered only when a run asks for it. The implication that a fallback
  exists is what misleads, not the behaviour, and **nothing about the selection
  changes**. Any answer had to respect the **disk-algorithms principle** (direct
  screened → batched/blocked → recompute → **disk LAST**) and the direct-default flip's
  explicit-opt-in model, which already moved selection policy in this direction. Keeping
  opt-in-only and that default flip are the coherent pair. The second shape, **make the
  fallback real** (a designed refusal boundary at which the ladder actually
  falls to disk), was not taken, because it needs a named reason the ladder should
  choose disk that opt-in does not already cover, and no such reason was offered. The
  third shape, **leave both** and record that the automatic rung is unreachable by
  construction, is what this section does anyway. What the decision adds is that the
  ladder's own description stops implying otherwise.

  **Why the close, not a stage.** No stage in this phase owns `storage/`'s disk rung,
  and the question is about the **selection policy across the ladder**, which is
  phase-level. It is parked here because this section is this phase's consolidated
  backlog and a reader of the phase plan must find it without a lane record.

  **What this section also carries: the same lane's four measured, unfixed defects.** The
  reachability observation above is a design question. These four are not. The lane
  recorded each one with a measurement and left it (the ri-rung-reachability lane
  record, its verdict section: **NOT fixed**). The reserve repair
  that lane did land — guarded by a companion regression test — is the other half of its
  work.
  None of the four has a hit under `docs/`. `0.0085`, `0.030 GiB`, `0.035 GiB`,
  `0.040 GiB` and `48.3 MB` each return zero files across this phase's plan directory and
  the carried-over work's own directory, so this section is the first destination any of
  them reaches.

  - **The tiny-cap hang.** 0.0085 GiB hangs for `direct`, `ri_j` AND `ri_j_disk`, so it is
    not disk-specific. A bounded `timeout -k 10 90` killed it at 101 s with no marker, no
    stdout and no refusal, the main thread in `Wait:UserRequest` and CPU moving 0.17 →
    0.22 s over 40 s. **`OMP_NUM_THREADS=1` completes the same case in 1 s.** The mechanism
    is named in the source: the MSVC OpenMP runtime cannot allocate its pool under the
    job-object commit cap and retries forever
    (`backend/include/qcx/backend/cpu_backend.hpp:43-56`). The admission arm cannot refuse
    it as ordered. `CheckPreGateSetupAdmission` (`driver/src/run_driver.cpp:7358`) runs
    AFTER the hang, and its charge is ~6x too small here, so no constant is never-under
    (completing floors 32.2 vs 48.3 MB). Repairing it needs (molecule, basis, aux), which
    exist only after the parse, so the run-baseline concept must be DESIGNED rather than
    composed from what the arm already holds.
  - **The fast-fail band.** 0.030 / 0.035 / 0.040 GiB under `ri_j_disk` exits `0xC0000409`
    in 1-2 s, silently. Reporting trap: git-bash's `timeout` reports this as exit 127. Read
    it with PowerShell `Start-Process -PassThru` / `$p.ExitCode`, or the next reader looks
    in the wrong place.
  - **The ERI cache grant — recorded UNREPRODUCED.** The lane's citation for this one is not
    usable: the file it names, `integrals/src/internal/ri_engine.cpp`, does not exist. The
    engine's own file is `integrals/src/ri_engine.cpp`. The symbol is real and is the
    driver's, and its body IS the un-subtracted form. `DirectFamilyCacheBytes`
    (`driver/src/run_driver.cpp:4028`, called at `:4515`) grants `(memoryCapGiB - 1.0) / 3`
    held at 8 GiB (`:4032-4039`), where the deleted model subtracted the peak and the
    `nShellPairs² x 8B` entry map before dividing. Its builder-side consumer is the clamp
    that spends it, `effectiveOptions.maxCacheBytes = std::min(effectiveOptions.maxCacheBytes,
    remaining / 3);` at `integrals/src/fock_build.cpp:2349`, against `remaining =
    budget.Remaining()` taken at `:2326`. Both feed `DirectFootprint::cacheBytes`
    (`integrals/include/qcx/integrals/fock_build.hpp:766`), whose observable is the
    `cache_bytes` field of a mode record (`docs/qcx-run-schema.md`). **No run
    backs the finding**: it is the lane's arithmetic alone. What would settle it is
    `cache_bytes` in a UHF direct run's mode record at a cap just above 1.0 GiB.
  - **The disk tier's cap is not corrected.** Its window needs this fixture's measured
    reserve (≤ 48.3 MB), which is unreadable from the driver because the admission arm sits
    above the crash band. The ladder's own refusal edge for the rung is 9,895,696 B against
    a `predicted_bytes` of 6,452,346,640 and 12 x `max_batch_bytes`.

  **Re-stage: the memory-ladder defect closure.** Both halves belong to that sub-stage:
  the reachability decision above, and these four defects, each either fixed or handed to
  a named destination with the measurement carried intact.

---

### From the lean member's own model (no source stage; parked 2026-09-19)

- **The window accumulators run in generations — this was proposed as open work and is
  LANDED, not owed.** The lean-memory lane record recorded it as NOT LANDED,
  with the two numbers the bound was decided on: **1.84 GiB at G = 10** and **0.74 GiB at
  G = 8**, against the one-wave form's 40 x 8n² = **7.37 GiB** at n = 4,974 (team 5). The
  landing is the lean-residency lane record (2026-09-15).
  The code carries it today. `PlanWaveWidth`
  (`integrals/src/lean_fock_build.cpp:552`) plans the wave width from the new
  `LeanFockBuildOptions::windowWaveCount`, where 0 means auto and auto means
  `kWindowWaveFactor`, or 2 x the region's team, clamped to the window count
  (`kWindowWaveFactor = 2` at `:174`). `workerFocks` is wave-width-sized (`:1234`). Each
  window's accumulator is MOVED into its slot as the wave joins (`:1912`), and the wave
  folds into the running Fock in window order (`:1943`, `fock += workerFocks[slot]` at
  `:1980`). The auto width is 2 x team = 10,
  so the landed residency is the proposal's G = 10 case rather than its G = 8 alternative.

  **What closes it.** Nothing. It is landed and pinned
  (`WaveGroupingIsBitIdenticalToTheOneWaveReduction`: the Fock and the converged energy are
  `memcmp`-identical across widths {15, 1, 4, auto}). It is also measured rather than
  modelled. `PrintsTheWaveResidencyLadder` runs under an external 20 ms PSAPI sampler,
  C48H98/STO-3G at n = 338 with an auto plan of 40 windows and team 5. It reads peak working
  set 222.8 against 246.5 MiB and peak commit 218.6 against 241.9 MiB, which is **23.7 and
  23.3 MiB lower**, against the 26.15 MiB the estimate charges for the same two plans.
  `diag_sum` and `pair_builds` (8,807,900) are identical across legs. The entry is kept only so
  a reader of this backlog does not re-derive closed work as open, which is how the struck
  entries under Stage 9 were born.

  **One correction to the lane record's own follow-up list.** That record leaves
  the carried-over work's own status summary, at its entry for the lean member, as an open
  doc fix, on the reading that it "still claims `8 x team` accumulators". Re-read at the
  current revision, that entry claims
  `min(8 x team, nPairs)` **windows** and that is
  still the window rule: `kWindowOversubscription = 8` at
  `integrals/src/lean_fock_build.cpp:161`, applied at `:517`. The wave moved the
  ACCUMULATOR count, not the window count, so that entry is correct and there is no doc fix
  here to make.

---

## What this stage does NOT cover

**Any actual new implementation work belonging to Stages 9-14 themselves.** This
stage is exclusively: recording decisions that were made but not written down,
fixing docs that fell behind the code or the plan, resolving one genuine duplication
between two independently-produced plans (the QFMM-crossover reconciliation above), and
formally landing this session's renumbering. If any of Stages 9-14 haven't actually
shipped by the time this stage is picked up, their own backlog items above simply aren't
actionable yet. This stage doesn't pull their implementation forward.

---

## Sub-stage breakdown

### Decision-record sweep

**Delivers:** every decision record flagged across the backlog above, actually
written, at the next free slot(s) after whatever's landed by this point. One entry
per decision, following this project's own established decision-record format (the
CCCBDB-validation, ERI-cache-tier and starting-guess entries this whole planning
exercise has repeatedly cited as the style template). The ladder-selection item is the
backlog's newest member (added 2026-09-18) and the reason the sweep's range now reaches
it. **The lean-member item is outside the range deliberately, and the reason is
stated rather than left to inference:** it was added 2026-09-19 and lists **no
decision**. Its one entry is CLOSED work, recorded so that nobody re-derives it as
open. Widening the range to swallow it would sweep an empty set. The note exists because
of how the previous widening went wrong: the ladder-selection item sat outside the
checklist for a day, which is the defect the exit checklist now
records.

**Gated by:** each source stage having actually landed. Partial execution is fine
(record what's ready, leave a note for what isn't).

### Doc-accuracy sweep

**Delivers:** a check for any other doc/code mismatch surfaced across Stages 9-14's
plans but not explicitly listed above (a re-read of each plan's own "load-bearing
prerequisite" section is the fastest way to catch anything missed here). **The phase
status summary's "QFMM skeleton" label fix was this sub-stage's other half and is
already done.** The label is gone from the summary, so what is left here is the check,
and nothing else.

**Removed from this list 2026-09-12: the `architecture.md` Treutler-Ahlrichs fix.** It
is not a deliverable. The excgrid re-shape record landed it (see the Stage 9 entry
above, where the item is struck with the evidence). It sat here as open work because
this file was renamed and renumbered twice that day and its content was re-read only for
the number.

**Gated by:** nothing — can run independent of the decision-record sweep.

### Master-plan reconciliation

**Delivers:** **DONE at plan placement (2026-08-30).** The master plan is landed
at `docs/phase2/phase2-master-plan.md`, where the folder regime applied the naming
fix above. The non-CUDA Stage 12 entry is a dated drop note for the GPU-seam
retirement record. The renumbering is written into that document itself, alongside
pointers to the six per-stage plans: old 13→12, 14→13, 15→14, plus the new Stage 15
that was then the close. Its 2026-09-12 round trip through Stage 16 was reversed the
same day; see the header. What remains for this sub-stage is a verification
pass confirming the landed master plan, the six per-stage plans, and
`docs/phase2/steps_summary.md` agree (numbers, names, pointers), plus the
push-confirmation record the Stage 13 backlog entry calls for.

**Gated by:** the OpenCL/SYCL removal landed locally by the GPU-seam retirement record
(2026-08-29) and the renumbering is already landed on that basis, so the original gate
is satisfied. Only the eventual push confirmation (when the standing push gate opens)
remains, as a record, not a re-do.

### QFMM-benchmark reconciliation

**Delivers:** the comparative-benchmarking reconciliation above:
- That track's own harness-construction and measurement steps adopted as the implementation
  path.
- Stage 12's plan's own benchmark-harness sub-stages marked superseded, not deleted. Its
  skeleton-label correction, its gap analysis and its fixture-axis reasoning are still worth
  keeping as context.
- A fresh decision-record slot claimed, not the CCCBDB record.

**Gated by:** the "before either starts" window has already partially closed. That track's
harness construction landed and its curated-set measurement run is executing (2026-08-30),
and the reconciled Stage 12 plan consumes that harness. So this sub-stage is
the "reconcile what's already partially built" variant named below, worth flagging to
whoever picks this up.

### Phase 2 closing checklist

**Delivers:** a final checklist mirroring Phase 1's own closing-checklist pattern,
confirming:
- Stages 9-14 (or whichever subset was actually pursued) each meet their own exit
  checklists.
- DFT is genuinely usable end-to-end: RKS/UKS with at least the functional set Stage 9's
  coverage list names, on CPU and — if Stage 11 landed — GPU.
- QFMM has a measured (not placeholder) crossover.
- MPI distribution (if Stage 13 landed) is validated.
- Every compared family's symmetry column reads `engaged` or carries its caveat forward.
  The parity work itself is a carried-over post-Phase-1 item since 2026-09-12 (the
  symmetry plan's own symmetry-column section), so this item carries the caveat, not the
  work.

This is the Phase 2 equivalent of Phase 1's
own "Definition of Done."

**Gated by:** the decision-record sweep, the doc-accuracy sweep, the master-plan
reconciliation and the QFMM-benchmark reconciliation.

### Memory-ladder defect closure

**Delivers:** the ladder-selection backlog item's two halves, the first of them taken
by decision rather than left ambiguous. **The reachability decision is taken — keep
opt-in-only, with the telling corrected.** So what is left of that half is writing it
where the ladder is described, so that "deferred" and "absent" stop being the same state from
a user's seat. And for each of
that item's four measured defects, either a landed fix or a hand-off to a named
destination (an intake item or a decision record) that carries the
measurement intact: the 0.0085 GiB hang, the 0.030/0.035/0.040 GiB `0xC0000409` band, the
un-subtracted `DirectFamilyCacheBytes` grant (UNREPRODUCED, so its first deliverable is
the run that settles it), and the disk tier's uncorrected cap. Both defects that
reproduce from this repo alone are the hang and the band.

**Gated by:** nothing — it reads the ladder-selection item and the ladder's code, and
does not depend on the other sub-stages.

### Fock-builder symmetry-precondition closure

**Delivers:** the Release-live density-symmetry refusal in the three entry points that
still enforce their documented precondition in Debug only. The precedent is landed and is
the shape to follow: `DiskRiFockBuilder::BuildExchangeOnly`
(`storage/src/disk_ri_fock_build.cpp:564`) refuses at `:575-583` through
`DensityIsSymmetric` (`:60`) at the nested builder's own criterion,
`kDensitySymmetryTolerance = 1e-12` (`:58`), landed on 2026-09-18 (the
fock-debug-assert lane record), which left the assertion itself alone.
`assert(d.isApprox(d.transpose()));` is CORRECT: the caller broke the precondition. The
three that keep Debug-only enforcement:

- `RiJkFockBuilder::BuildExchangeOnly` (`integrals/src/ri_engine.cpp:2520-2530`) — no check
  of its own, forwarding to `_state->_exchange.BuildFock` at `:2529`.
- `QfmmHfFockBuilder::BuildExchangeOnly` (`integrals/src/qfmm_hf_build.cpp:124-130`) — the
  same shape, forwarding to `_state->_kBuilder.BuildFock` at `:129`.
- `LeanDirectFockBuilder::BuildFock` (`integrals/src/lean_fock_build.cpp:1126`) — the assert
  is inline at `:1184`.

**What they do NOT lack — the bound on this item.** The SHAPE check is already Release-live
in all three entry points. The nested `DirectJkFockBuilder::BuildFock` returns `kInvalidArgument` /
"density shape mismatch" (`integrals/src/fock_build.cpp:3330-3334`), and
`LeanDirectFockBuilder::BuildFock` carries the same guard inline
(`integrals/src/lean_fock_build.cpp:1132-1136`). The Debug-only part is the symmetry assert
alone (`integrals/src/fock_build.cpp:3342`), and there is no `QCX_ASSERT` macro in this tree
to route it through (the token has zero occurrences over all tracked files).

**Gated by:** nothing — independent of the backlog and of the other sub-stages.

---

## Stage 15 exit checklist

- [ ] Decision-record sweep: every decision listed in the backlog has a decision record,
      or an explicit note explaining why its source stage hasn't landed yet.
      (The sweep's range widened on 2026-09-19: the ladder-selection item was added
      2026-09-18 and the checklist had not been widened with it.) **The lean-member
      item (added 2026-09-19) is outside the range by design.** It lists no decision,
      only closed work.
- [ ] Doc-accuracy sweep: a fresh re-read of Stages 9-14's own prerequisite sections
      confirms nothing else was missed. Both fixes this entry used to name are already
      done: the `architecture.md` change landed with the excgrid re-shape, and the
      phase status summary no longer carries the stale "QFMM skeleton" label.
- [ ] Master-plan reconciliation: the master plan landed at
      `docs/phase2/phase2-master-plan.md` with the renumbering applied (done at plan
      placement, 2026-08-30; the 2026-09-12 symmetry-parity round trip reversed on top).
      Verify the landed master, the six per-stage plans, and
      `docs/phase2/steps_summary.md` agree.
- [ ] QFMM-benchmark reconciliation: the QFMM-crossover-benchmark duplication is
      resolved one way, not left as two live, independently-progressing plans.
- [ ] Phase 2 closing checklist: it exists, mirroring Phase 1's own Definition
      of Done, and is actually checked off against real landed state, not filled
      in optimistically ahead of what's shipped.
- [ ] Memory-ladder defect closure: the reachability decision is taken (keep opt-in
      only, with the telling corrected), so what is left of that half is writing it
      where the ladder is described. Each of the item's four measured defects is
      either fixed
      or handed to a named destination with its measurement carried intact: 0.0085 GiB
      (the hang), 0.030/0.035/0.040 GiB (the `0xC0000409` band), the un-subtracted
      `DirectFamilyCacheBytes` grant (`run_driver.cpp:4028`, UNREPRODUCED, so a run is
      owed before a fix), and the disk tier's uncorrected cap.
- [ ] Fock-builder symmetry-precondition closure: the three Debug-assert-only symmetry
      sites (`ri_engine.cpp:2520`, `qfmm_hf_build.cpp:125`, `lean_fock_build.cpp:1184`)
      either refuse in Release the way `DiskRiFockBuilder::BuildExchangeOnly` does
      (`storage/src/disk_ri_fock_build.cpp:575`), or carry a recorded reason they do not.
- [ ] This document itself, once executed, should probably be retired the same
      way the phase status summary's own entry noted Stage 3's QFMM plan file being
      "dropped as stale" once its work was done: a closing plan that's been closed
      doesn't need to stay live in `docs/`, though whether to keep it as a historical
      record or actually delete it is a call for whoever finishes this stage, not
      decided here.
