# Stage 19 (added 2026-09-19) — The Post-Phase-1 Close's Remaining Items: Staging Record

**Status:** STAGING RECORD — **not** a coding-agent-executable plan. Phase 2's Stages 9–14 set the
pattern that an executing lane writes the detailed plan at kickoff. This file is that lane's input and
the phase's record of *why the stage exists and what it unblocks*. The algorithm decisions are not taken
here. For four of the five items below they are already taken, because the work is a wiring, a
record or a ruling rather than an open design question.

**Owner ruling:** 2026-09-19 — *"every close row not at DONE is re-homed to a NEW Phase 2 stage, and
that stage becomes the first thing Phase 2 does."* The ruling applies once CI is green and the
documentation is done. Its own limit is that **it does not declare the close**. The post-phase-1 close
is a dated event over a green revision, and this stage exists precisely because that close could not be
declared while its own requirements were still open.

**Origin:** the post-phase-1 close's own re-derivation, which read every one of that close's
requirements against the tree. At that arc's final revision **five** of them are **not at DONE**: the
timed profiler-candidate acceptance, the knob-conformance family, the `eri_store` seam increment, the
build/route reproducibility item with its CI-blocking defects, and the timing-protocol amendments with
the tournament's residue. A close that is a dated event over a green revision cannot hold a requirement
still owing work. The five are moved rather than dropped. Each keeps its own entry in the record that
tracks its status, and its evidence.

**Numbering:** this stage is **added, and no existing stage is renumbered** (the owner's no-renumber
rule, the same one Stage 16/17/18 were added under). **It carries the highest number in the phase and
executes before every other stage in it.** The authoritative order is in the master plan's sequencing
notes: `Stage 19 → 9 → 10 → 11 → 12 → 13 → 14 → 16 → 17 → 18 → Stage 15`. Its precedent is Phase
4's added Stage 8, which says it plainly: *"Stage 8 is a prerequisite, and its number is not its
order."* A later renumber that makes this Stage 15 and moves the close to 16 is recorded there as an
owner option, and is not taken here.

**Repo-state:** authored 2026-09-19 against local main as it stood that day. **Every status claim below was
re-derived from the tree at that revision and cites the file and line it was read at.** Where a claim
contradicts what the status record said at the time, this file says so and gives the reading it found.

**Citation anchor:** every `file:line` below was read at **that revision**. Some of the files cited
are edited in the same commit that adds this one, so their line numbers move with the move; **the
quoted text beside each citation is the stable identifier.**

---

## Why this stage exists

The post-phase-1 close's rule is that it is a **dated event over a green revision**. Its own
re-derivation reads each of that close's requirements against the tree, not against the status word
the tracking record gives it. At that revision five of them fail that reading. A close that declares
itself over five unfinished items would be a date over a to-do list. The ruling therefore re-homes
those items into this phase, and makes the stage that carries them run ahead of the rest of the phase.

**The five, and what each one's evidence says** (this phase's worklist carries the same readings in
its own form; the status record remains each item's home for its class and its window):

| Item | Class | The reading at that revision | Where the evidence lives |
|---|---|---|---|
| **The timed profiler-candidate acceptance** | `measurement` | **NOT DONE — the machine gate is gone, the acceptance record is what is missing.** | `build/wsl-gcc-release/CMakeCache.txt:453` (`QCX_BUILD_BENCHMARKS:BOOL=ON`), the built harness in that tree, the target at `benchmarks/CMakeLists.txt:163`, and the absence of the timed candidate-acceptance record from the profiler-candidates track plan and the phase status summary |
| **The knob-conformance family** | `code-defect` | **NOT DONE — four items and one owner call stand.** | the tracked lane record for that remainder (the per-item disposition table), `io/src/parse_input.cpp`, `driver/src/run_driver.cpp:8685` |
| **The `eri_store` seam increment** | `code-defect` | **NOT DONE — and the board read it backwards: the designed refusal IS in the tree.** | `driver/src/run_driver.cpp:9554` and its message at `:9562-9564`; the call site at `:7654`/`:7676`; the schema constant at `io/include/qcx/io/result_json.hpp:1446` |
| **Build/route reproducibility and the CI-blocking defects** | `code-defect` | **NOT DONE — one limb closed, a live test and an owner decision standing.** | the reproducibility change, `integrals/tests/footprint_test.cpp:1870`, the provisional-data-mine lane record, `.github/workflows/ci-windows-release.yml:92-99` |
| **The timing-protocol amendments and the tournament's residue** | `instrument/process` | **NOT DONE — and the amendment clause itself is discharged; the residue is what stands.** | the pre-registered thresholds document (the variance amendment of 2026-09-18, the superseded floors, and the void-protocol exclusion), `tools/bench/fire-window/run_ladder_sweep.py:527` |

**Two of the five correct a record, and that is a second reason the stage is worth its position.** The
`eri_store` seam increment was carried in the close's own board as *"the refusal appears nowhere"*. The
refusal has in fact been in `run_driver.cpp` since the seam's landing. It is split across two adjacent
string literals, where a single-line grep cannot see it. The knob-conformance family carried a list of
open items that the tracked lane record had already narrowed. `method.functional` and
`screening_tolerance` are closed by the input validation's own refusals. The preference-key items — the
disk tensor mode, the chunk-size key, the QFMM tuning keys — were disposed per key by the split-by-key
ruling. A stage that starts by reading the tree is a stage whose opening lane does not do finished work
twice.

## Scope

**In scope (this stage, Phase 2):** the five unfinished items above, brought to DONE on the evidence
each item's own entry names.

| Item | What closes it | Shape |
|---|---|---|
| **The timed profiler-candidate acceptance** | The timed clean-machine run under the profiler-candidates selection protocol, with the acceptance record written down. | A window, not an implementation: it needs the close's clean-machine conditions (REFUSE_BUSY; free RAM ≥ 12 GiB; available commit ≥ 28 GiB; a 2.5–3 h quiet stretch) and nothing else. |
| **The knob-conformance family** | Resolution points, refusals by name and record fields for the four remaining items — the `guess.type` record field, the device-identity input path, the in-memory ERI (electron-repulsion integral) cache's input key, and the `enforce_certified_bound` demotion — plus **two owner calls**: whether a device selector is needed at all, and the `"disk"`-versus-`"forced_disk"` force posture. | Hours of edit, plus two decisions that are not a lane's to take. |
| **The `eri_store` seam increment** | **Landed** (2026-11-01): UHF honoured through the seam on the grant path, with its record payload at schema 33 (schema 38 for the unrestricted legs) and its tests. | A closed row; the record block is documented in `docs/qcx-run-schema.md` §3.10. |
| **Build/route reproducibility and the CI-blocking defects** | The gcc-Release failure fixed, the Clang rebuild leg green, and the **owner's** CUDA-tree rebuild decision. | A defect lane for the failure; a decision for the limb that is not work. |
| **The timing-protocol amendments and the tournament's residue** | The registry and record residue: the machine-state record set, the quartet-count denominator and its 4 µs/quartet conversion, the machinery-family column, the unfired T0svp pass, the dry-run walkthrough, and a **disposition** for the 5 MB of void-protocol window data — with any timed reading riding the same clean-machine queue as the profiler-candidate acceptance. | Records and dispositions, window-bound where timing is involved. |

## Decisions taken (owner, 2026-09-20)

The three calls this stage was waiting on are answered. Each is recorded with what it changes.

- **The run input gains a device key.** The builder kind already implies where a run executes:
  `gpu` and `gpu_split` name the device path, `direct`, `ri_jk` and `qfmm` the host one. The
  key is added anyway, so a run can *state* what it requires rather than leave it to be inferred.
  **The two name different things and the difference is the point.** The builder kind says how the
  Fock build is done; the device key says where the run requires it to happen. When a combination
  cannot honour the requirement the run is **refused by name**, never quietly executed elsewhere.
  That is the rule the builder whitelist and the unwired-combination checks already follow, and it is
  the reason a second surface for the same fact is safe here rather than contradictory.
- **Disk stays opt-in only, and the telling is corrected.** Nothing about the selection changes.
  What changes is a sentence. The ladder's description implies an automatic fallback to disk that
  does not exist, and it should say plainly that disk is entered only when a run asks for it. This
  is the coherent pair with the direct-default flip, which moved selection policy the same way. It
  also keeps faith with the recorded principle that disk sits last in the ladder.
- **The CUDA build tree is rebuilt**, of the order of 101 GB. This is what allows the freshness
  tool over that tree to stop being a reporter and become a gate. Until the drift reaches zero, the
  tool's own docstring keeps it a reporter. The promotion is the reason to spend the disk.

**What this leaves open for the stage: nothing that is an owner call.** The knob-conformance
family's four items are lane work against `driver/` and `io/`. The `eri_store` wiring is a code
change on landed machinery. The two timed items book slots in the close's clean-machine queue
rather than starting work.

**Explicitly deferred:** nothing, to a later phase. The ruling moves these items *into* Phase 2 rather
than parking them. Two things are explicitly **not** taken on by this stage:

- **The post-phase-1 close's instruments.** The clean-machine queue, the fire windows and the gate
  scripts are that arc's, and they stay there. This stage **books windows in them**, the way the close's
  own items did, and does not own or modify them. The items moved; the queue did not.
- **Any re-scope of the items themselves.** Where an item's text has been overtaken by the tree (the
  timing items' amendment), the entry above states the reading and leaves the status entry in the
  tracking record to its owner. Moving a status token belongs to that record alone, and it is one
  commit with every restatement its gate enforces — **not this stage's work and not a docs pass's.**

## What it unblocks

- **The post-phase-1 close's declaration** — a dated event over a green revision, which cannot be
  declared while any of that close's own requirements is open. This is the whole of the unblock.
- **Nothing in Phase 2 gates on it.** The phase's own stages (9–14, 16–18) do not consume these items,
  and this stage does not gate them either. Its position ahead of them is about the *order work is
  taken up in*, not about a dependency edge. **Stated because a stage numbered 19 that runs before
  everything invites the opposite reading.**
- **One shared instrument, named:** the green tag that discharges the push gate's own CI limb is also
  where the build/route-reproducibility item's CI evidence now lives (see the scope section above). The
  tag is read once and answers both.

## Owning files

The file each item's own text names, carried so a lane reads the owner rather than this plan's
paraphrase of it.

| Item | Owning file |
|---|---|
| **The timed profiler-candidate acceptance** | the launcher lane record; the clean-machine-queue lane record |
| **The knob-conformance family** | `driver/src/run_driver.cpp`; the enforcement-audit lane record |
| **The `eri_store` seam increment** | the `eri_store` seam design note, its driver-wiring, record and ruling sections |
| **Build/route reproducibility and the CI-blocking defects** | the mp2-vrr-scatter lane record; the provisional-data-mine lane record, its live-state section; the cuda-tree-freshness-reporter lane record, its recommendation section |
| **The timing-protocol amendments and the tournament's residue** | the pre-registered thresholds document, the reps-and-medians section carrying the timing-protocol amendment; the timing-cell protocol answer |

## Dependencies

- **The close's clean-machine queue** — the profiler-candidate acceptance and any timed reading in the
  timing-protocol residue are gated on the same serial queue (never two fires at once; the same
  free-RAM and idle checks). **This stage's opening scheduling question is a window, not a file.**
- **The green tag** — the build/route-reproducibility item's CI half is read off it, and it is produced
  by the close's own push-gate sequence.
- **Owner decisions: the two knob calls are taken and landed** (2026-11-01) — the device selector is
  not needed, and the force posture is the opt-in sentence; the `guess.type` and `eri_cache` keys are
  wired, so the knob-conformance family is closed. **The one owner decision still open is the
  CUDA-tree rebuild**, named in the scope section.
- **The `io/` schema number** — the seam increment's payload takes the next free number at execution;
  at that revision that is `36 → 37` (`io/include/qcx/io/result_json.hpp:1446` reads `kSchemaVersion = 36`).
  The number it waits on has moved twice since it was first written, always by another item's landing, so
  **read it at the tree, not from this file.**
- **No Phase 2 stage gates it, and it gates no Phase 2 stage** (see the unblock section above).

## First action and order of magnitude

**First commit (current):** **the timed profiler-candidate acceptance and the gcc-Release run** — the
seam the old first action named has landed (schema 38; `driver/tests/eri_store_record_test.cpp`). The
cheapest end-to-end slice that remains is a clean-machine window for the profiler-candidate
acceptance and a gcc-Release run of `integrals/tests/footprint_test.cpp`; both are runs, not designs.

**Opened in parallel:** the CUDA-tree rebuild decision. **Parked on a window, because no lane can
create it:** the profiler-candidate acceptance and the timing-protocol residue. Both are on the
close's clean machine, and both book slots rather than start work. The knob-conformance family's two
owner calls — whether a device selector is needed at all, and the `"disk"`-versus-`"forced_disk"`
force posture — are taken and landed (schema 39; `driver/src/internal/cli_help_text.hpp:149`).

**What remains after that is file-bound and small:** the timed profiler-candidate acceptance (a
window), the gcc-Release failure at `integrals/tests/footprint_test.cpp:1870` (the ~4.2 MB shortfall
is recorded in the provisional-data-mine lane record), the timing-protocol record set, and the
CUDA-tree rebuild.

**Size:** order **days of work, and a window schedule** — one to two weeks of calendar if the clean
machine is contended, less if it is free. The estimate is bounded above by the queue rather than by the
edits. That is why the dependencies section names the queue first.

**First thing the executing lane should read:** this phase's worklist —
`docs/phase2/carried-forward-from-post-phase-1.md`, its Stage 19 section — where each item's evidence
is written in the form the close's own re-derivation used. **Then the tree.** The status entries for
these five items were **not** moved by this stage, so a lane that reads the status record first will
read a word this stage exists to correct.
