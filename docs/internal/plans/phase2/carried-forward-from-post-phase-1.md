# Carried forward from the post-Phase-1 arc — the Phase 2 worklist

> **Status refreshed 2026-09-21, against the tree.** The first Phase 2 pull request closed **two of
> these entries** and no document recorded it, which is why this note exists:
>
> - **The `eri_store` seam increment — CLOSED.** The presence rule widened and the seam is wired on
>   the direct family's per-spin halves; the schema moved to 38 for it, and it carries its own test.
> - **The device-identity input path — the owner call was taken and the lane work LANDED.** The
>   builder device axis is in the parser, the driver and the record; the schema moved to 39 for it.
>
> **Still open from Stage 19 at this 2026-09-21 reading:** the timed profiler-candidate acceptance,
> which needs a window rather than an implementation; the remaining knob-conformance items; the
> standing gcc-Release failure; the timing-protocol residue; and the CUDA-tree rebuild. **The
> knob-conformance, gcc-Release and CUDA entries in that list are superseded by the 2026-10-24 note
> below:** knob-conformance is closed, gcc-Release is unverified and not evidently standing, and the
> CUDA tree is absent here with the rebuild the owner's act.
>
> **Everything else in this file is unchanged and still owed.** *Superseded — that sentence is true
> only at this 2026-09-21 reading; the 2026-10-24 note below carries the current state.* Where an
> entry says it waits on the clean-machine queue, it still does.

> **Status re-read against the tree, 2026-09-22 — and this note is what the 2026-09-21 one could not
> reach.** The 2026-09-21 refresh was written into this head note; **the entries' own bodies below it
> were left as they were**, so two of them read OPEN for work their own head note already called
> closed. This pass fixed the bodies and re-derived the rest:
>
> - **`eri_store` seam increment** — body corrected to **CLOSED**, with the tree's own evidence
>   (the two per-spin install sites, the narrowed refusal, schema 38, its test).
> - **The knob-conformance family** — **two of its four bullets were CLOSED at this reading:**
>   `guess.type` (`ResolveGuess` now exists and is called) and the **device-identity key**
>   (`builder.device`). **Two stood:** the in-memory ERI cache's input key, and
>   `enforce_certified_bound`'s demotion. **Both closed on 2026-10-24** — see the note below and the
>   Stage 19 section.
> - **The Stage 9 section's submodule pin was stale** — it read `3c551d8`/`v0.1.2`; the pin is
>   `440f97d`. Both Stage 9 defects were re-read at the new pin and **both stay OPEN**, with the
>   readings corrected where the regeneration had moved them.
> - **Every other entry was re-read and stands as written.** The vrhoB and vsigma mechanisms are
>   both still in the regenerated source; the QFMM, memory-model, timeline and validation items are
>   untouched by the first pull request and by the nine commits after it.
> - **Two of the items' own citations cannot be checked from a clone**, and the entries say so
>   themselves: several of the documents they point at (the retired arc records, the stage-19 plan,
>   `docs/architecture.md`) are **excluded from version control on this machine** by
>   `.git/info/exclude`. That is a reading caveat for whoever takes these items, not a defect in
>   them.

> **Status re-derived against the tree, 2026-10-24 (`23b7f156`).** This note supersedes the open-state
> lines in the two notes above, which are kept as history. **The knob-conformance family is CLOSED for
> its four conformance items**; only the force posture's telling sentence remains. **The gcc-Release
> failure is UNVERIFIED, and not evidently standing** — the missing piece is a recorded local run, not
> an implementation. **The CUDA tree is absent here**: no lane and no local tree in this checkout, and
> the rebuild is the owner's act. **Still open from Stage 19:** the timed profiler-candidate acceptance,
> the timing-protocol residue, and the recorded local build-route runs (gcc-Release and Clang).

**What this file is.** Eighteen entries of owed work that Phase 2 carries. Each entry states, on its own,
what the work is, where it stands on the tree at this revision, what would close it and what it waits
on. Nothing below needs another document to be read first.

**Where these entries came from, and why they read the way they do.** Seventeen of the eighteen were
defect and measurement items on the post-Phase-1 arc. The eighteenth came from the memory model's
removal ruling of 2026-09-17, and was never an item on that arc's list. The documents that once held
these items' defect classes, windows and dispositions **were retired from the tree in commit
`bf3b34fa` and are gone.** They were the arc's own list of records and the plan that staged them. So
are the several lane records that held the per-item dispositions: version control excludes those
records by the `.claude/*` rule in the repository's `.gitignore`, so they exist on the machine that
wrote them and in no clone.

**What that means for reading an entry.** Each entry below points at the tree at HEAD — at files that
are in the repository and that a reader can open. Where a fact's only provenance was one of those
retired documents or an untracked lane record, the entry says so and says what the tree shows instead.
Where nothing in the tree corroborates a fact, the entry says the provenance is gone rather than
dressing the claim up as verified. One entry carries a **CLOSED** status: the tree closed it, and it is kept with its
closing evidence rather than deleted.

**How the entries are ordered.** The sections are the Phase 2 stages that own the work, and they appear
in the phase's **execution** order rather than the stages' numeric order: Stage 19 runs ahead of every
other stage in the phase. The authoritative order is stated in one line in
`docs/phase2/phase2-master-plan.md` — `Stage 19 → 9 → 10 → 11 → 12 → 13 → 14 → 16 → 17 → 18 →
Stage 15`. The same file gives the reasoning that a stage's number is not its order.

**How the work was routed here.** The owner's ruling of 2026-09-16 is *"nearest Phase possible, make a
separate stage in such Phase if needed"*. So an entry lands in the earliest phase that can genuinely
take it, and inside that phase in the stage whose plan already declares the entry's own machinery in
scope. Phase 2 is that phase for every entry here. The five in Stage 19 arrived later, by the owner's
re-homing ruling of 2026-09-19: *"every close row not at DONE is re-homed to a NEW Phase 2 stage, and
that stage becomes the first thing Phase 2 does"* — where DONE is the arc's status for a closed item.
Stage 19's own staging record is `docs/phase2/phase2-stage19-close-remainder-plan.md`. That document
runs first, and carries the same five items in its own form.

**What is not here.**
Phases 3–7 carry no carried-forward entry: every live entry's nearest capable phase is Phase 2, and a
later phase would be a thematic match rather than the place the work can start soonest.

---

## Stage 19 — the post-Phase-1 close's remaining items (**runs before every other stage in this phase**)

Re-derived at 23b7f156 on 2026-10-24; see .claude/lane-status/stage19-status.md.

**The stage:** `docs/phase2/phase2-stage19-close-remainder-plan.md`. It was added on 2026-09-19 by the
owner ruling quoted above. It is a **staging record** rather than an executable plan: the lane that
opens it writes the detailed plan at kickoff. It carries the five post-Phase-1 requirement items that
tree evidence at that arc's final revision showed **not at DONE**. Those items were moved here rather
than dropped, so that a close defined as a dated event over a green revision is not left holding open
items.

**Their windows did not move with them.** The two entries below that need timed readings are the
profiler acceptance and the timing-protocol amendments. Both run in the post-Phase-1 close's
clean-machine queue, which is that arc's instrument and stays there.

### The timed profiler acceptance — `measurement`

**What it is.** The timed acceptance run for the B2 profiling candidates. A profiling candidate is a
piece of the code picked out to be profiled before any optimization work. The run attaches a real
profiler to the production-sized harness, takes the reading the candidate-selection protocol prescribes,
and writes the acceptance record down. Only the acceptance is owed. The machine-side gate that once
blocked it is gone.

**Status: OPEN.** The target exists. `benchmarks/CMakeLists.txt` declares
`add_executable(qcx-bench-profile profile_harness.cpp)`. That is a plain `main()` harness rather than a
google-benchmark run, and the same file describes it as the program to attach a profiler to before
picking any optimization candidate. **No tracked document carries an acceptance record for it.** One
tracked document says so in the positive: `docs/architecture.md` records that the
profiler-candidates selection landed, with the harness flags and banner, the WSL profiling bring-up, the
per-candidate statuses and the sizing recommendation all recorded. The same passage records that **the
timed candidate acceptance was deferred to a clean-machine slot**. That deferral is the item: what was
deferred has not since been done and written down. The same passage also points at the track plan that
carried the follow-up protocol, and that document is one of those retired from the tree.

**The evidence the earlier citation used does not hold in this checkout, and the reading is
superseded.** The earlier text described `build/wsl-gcc-release/CMakeCache.txt` and a former-named
binary under it. **That build tree does not exist here** — the only `CMakeCache.txt` under `build/` is
`build/windows-msvc/`'s — and a **current-named** binary does:
`build/windows-msvc/benchmarks/Release/qcx-bench-profile.exe`, the target under its present name in
this host's MSVC tree. The `/build/` rule in the repository's `.gitignore` still keeps the tree out of a
clone, so a reader who clones the repository cannot open it. **The acceptance itself remains
unrecorded**: a built binary is not the timed run, and no acceptance record has been written.

*Superseded — the 2026-09-22 reading, kept as history:* **The evidence the earlier citation used is not
checkable from a clone, and one piece of it was stale.** The build tree does hold an enabled benchmarks
flag, `QCX_BUILD_BENCHMARKS:BOOL=ON` in `build/wsl-gcc-release/CMakeCache.txt`, and it holds a built
profiler harness. But the binary present is `build/wsl-gcc-release/benchmarks/qcx-bench-b2-profile`
(1,659,520 B, mtime 2026-09-18 17:05), which is the target's **former** name. No binary named
`qcx-bench-profile` has been produced in that tree. The whole build tree is excluded by the `/build/`
rule in the repository's `.gitignore`, so a reader who clones this repository can open neither the cache
reading nor the binary. Treat the acceptance as unrecorded, not as recorded somewhere inaccessible.

**What closes it.** The timed profiling run under the candidate-selection protocol, plus the acceptance
record written into a tracked document.

**What it waits on.** A machine slot, not an implementation. The slot needs REFUSE_BUSY, free RAM
≥ 12 GiB, available commit ≥ 28 GiB and a 2.5–3 h quiet stretch. That window is the post-Phase-1
close's clean-machine queue, which did not move with the item. So the binding dependency here is a
**slot**.

### The knob-conformance family — `code-defect`

**What it is.** Input knobs whose behaviour does not match their documentation: a knob a user can write
that the code neither honours, refuses by name, nor demotes with a disclosure. The family's per-item
dispositions were recorded in a lane record that is **not in the tree**. It sits under the path the
repository's `.gitignore` excludes, so each item below is re-derived from the code. Every entry that
could be checked against the tree is given with the file that carries it.

**Status: the four conformance items are CLOSED as of 2026-10-24; the force posture's telling
sentence remains.** *The 2026-09-22 status line, "two of its four items CLOSED ... the two that stand
are marked STILL OPEN", is superseded: the last two closed after that reading, and each bullet now
carries its correction marked **CLOSED**, with the superseded reading kept beneath it.* The two owner
calls were both taken on 2026-09-20, so no item here waits on the owner.

- **`guess.type` — CLOSED 2026-09-22.** The resolution point exists now: `ResolveGuess` is defined in
  `driver/src/run_driver.cpp` and **called** from the same file, so the parsed value is turned into a
  behaviour rather than stored and ignored, and a `guess.restart_path` beside a non-`restart`
  `guess.type` is refused by name. **The 2026-09-21 reading kept below is superseded on exactly that
  point** — its "`ResolveGuess` has 0 hits tree-wide" was true at `217ecbd4` and is not true now — and
  it stands everywhere else. The key is read
  and validated in `io/src/parse_input.cpp`, where `ParseGuess` maps one word to the `io` enum and
  refuses an unknown word with the accepted set named (`core | gwh | sad | restart`). The parsed value
  lands in `input.guess` (`input.guess = *guessKind;`). The run-record member the item
  wanted belongs to `io/` and is still absent. A comment in the same
  source file also records that the driver ignores `guess.restart_path` on paths that do not read it.
- **Device identity — CLOSED 2026-09-22.** The key landed: `builder.device` is parsed by
  `ParseDeviceSelector` in `io/src/parse_input.cpp` as `host` or `cuda:<index>`, its axis-table entry
  is in `io/include/qcx/io/run_input.hpp`, and it is a **requirement**, not a selection — honoured
  where it can be and **refused by name** where it cannot, on the parser side and against the
  resolved builder. **The 2026-09-21 reading kept below is superseded on exactly that point** — its
  "There is no `device` or `cuda` input key" was true at `217ecbd4` and is not true now — and it
  stands everywhere else. The device axis is
  `builder.execution_backend`, read in `io/src/parse_input.cpp` and documented in the axis table in
  `io/include/qcx/io/run_input.hpp` as `cpu, gpu, gpu_split`. `gpu_split` is refused by name rather
  than resolved. So a user can ask for the GPU **class** and cannot name **which** device.
  **This is no longer an open question:** the owner's call of 2026-09-20 is that **the run input gains a
  device key**, so a run can state what it requires rather than leave it inferred. The builder kind
  says how the build is done, and the device key says where the run requires it to happen. A
  combination that cannot honour the requirement is **refused by name** rather than quietly executed
  elsewhere. That call is recorded in `docs/phase2/phase2-stage19-close-remainder-plan.md`. What
  remains is the lane work: adding the key and its refusal.
- **The in-memory ERI cache — CLOSED 2026-10-24.** *Re-derived at `23b7f156`: the input key landed as
  `method.eri_cache_bytes`, schema 43, with its run-record member. The key is read and its `>= 1`
  floor refused by name in `io/src/parse_input.cpp:1769-1785`; its contract, including the routes on
  which the driver refuses it, is at `io/include/qcx/io/run_input.hpp:503-521`. The resolution point
  is `driver/src/run_driver.cpp:10220-10275`: it refuses a route that owns no cache knob by name
  (`kUnimplemented`, `:10253-10261`) and a request at `memory_cap_gib <= 0` (`kInvalidArgument`,
  `:10266-10273`). `:4771` keeps `DirectFamilyCacheBytes` as the default and lets the key override
  it; `:9440-9442` installs it on the restricted leg. The record member is `RunEriCache` at
  `io/include/qcx/io/result_json.hpp:1116-1135`, with the schema-43 note at `:1902-1912`.*
  **The 2026-09-22 reading kept below is superseded on exactly those points** — its finding that
  `io/` has no cache input key, and its conclusion that the open half is that key plus a schema bump,
  were true when the reading was taken and are not true now — and it stands as history everywhere
  else:
  **The in-memory ERI cache — STILL OPEN.** *Re-read 2026-09-22: still open. The audit that checked it
  found no cache input key in `io/` — only the disk-path `method.eri_cache_store` — with
  `cacheBudgetBytes` at zero hits tree-wide and the grant still `DirectFamilyCacheBytes`.*
  The grant exists; the input key does not. An ERI is an electron
  repulsion integral, the two-electron integral this cache holds. `cacheBudgetBytes`, the predictive
  memory model's term, has **0 hits anywhere in the tree**: it was deleted with the memory model. What
  replaced it is live and readable. `DirectFamilyCacheBytes`, in `driver/src/run_driver.cpp`, derives a
  grant from the memory cap, `min((cap − 1 GiB) / 3, 8 GiB)`, with the reserve and the 8 GiB hold
  explained in the same file. The same file applies it as `coulombOptions.maxCacheBytes` /
  `exchangeOptions.maxCacheBytes`. The reported value is that real one, not a zero:
  `record.cacheBytes = info->cacheBytes;`. The asymmetry that remains is on the unrestricted path, and
  it is **stated in code** in that file: *"The ERI cache gets no cap-derived grant: maxCacheBytes stays
  at its default 0 (cache off)"*, with the engine's Create-time clamp named as the sure-fit gate for an
  explicit grant. So the open half is an **input key** that would let a user request the cache
  explicitly, and it is `io/`'s: a run-record member plus a schema bump.
- **`enforce_certified_bound` — CLOSED 2026-10-24.** *Re-derived at `23b7f156`: the demotion landed.
  `integrals/src/fock_build.cpp:3379-3387` demotes the LightPath chunk loop and `:3389-3396` demotes
  an engaged precision ladder, each with its reason recorded, under the convention stated at
  `:3365-3376` ("DEMOTED, not refused"). The record carries the outcome as schema 44:
  `io/include/qcx/io/result_json.hpp:1448-1477` for the `demoted` and `demoted_reason` members, and
  `:1914-1919` for the schema note.*
  **The 2026-09-22 reading kept below is superseded, and the mechanism it named is corrected.** Its
  two `kUnimplemented` refusals are not the budget key's: they are the precision ladder's own
  composition gates at `integrals/src/fock_build.cpp:3351-3363` — the ladder × LightPath and the
  ladder × class-aware-reduction pairs — keyed on `ladderEngaged` alone and independent of the budget
  option. The budget's two non-composing rungs now demote (above); the ladder's gates still refuse
  their own compositions, which is not this item. The old text is kept as history:
  **`enforce_certified_bound` — STILL OPEN, and handed forward.** *Re-read 2026-09-22:
  `integrals/src/fock_build.cpp` still returns a named `kUnimplemented` for the LightPath chunk loop
  and for an engaged precision ladder rather than demoting.* The enforcement is landed; the
  *demotion* is not. The key is read in
  `io/src/parse_input.cpp` and wired to the machinery member in `driver/src/run_driver.cpp`
  (`directOptions.enforceCertifiedBoundBudget = …`). The field is enforced in
  `integrals/src/fock_build.cpp`, with tests in `integrals/tests/certified_budget_test.cpp`. What
  stands is the two rungs that **cannot** compose with the enforcement: each returns a named
  `kUnimplemented` refusal rather than demoting. Those two are the LightPath chunk loop and an engaged
  precision ladder, both in `integrals/src/fock_build.cpp`. The family's convention is that a request a
  path cannot honour is *demoted with the disclosure*, never silently substituted. So turning those two
  refusals into recorded demotions is the open half, and it needs an **interface change** (a record
  field for the demotion), not just a message.
- **The force posture — decided, and it stays a refusal.** `method.ri_tensor_mode` is parsed in
  `io/src/parse_input.cpp`, and the word `"forced_disk"` is **refused by name** in the same file, with
  the reason written out. The owner's call of 2026-09-20 leaves the selection unchanged: **disk stays
  opt-in only**. It corrects the *telling* instead. The ladder's description implied an automatic
  fallback to disk that does not exist. The telling is to say plainly that disk is entered only when a
  run asks for it. That call is recorded in
  `docs/phase2/phase2-stage19-close-remainder-plan.md`. The remaining work is that sentence, not a
  behaviour change.

**What closes it.** The four conformance items are closed above: their resolution points, refusals by
name and record fields all landed on the current driver and `io` surface. What is left in this family
is the force posture's telling sentence, not a behaviour change. **Neither owner call is still owed** —
both were taken on 2026-09-20.

**Already discharged, and not re-opened here.** These were closed before the arc's end:

- the `ri_tensor_mode = "disk"` disclosure
- the size-hint drop
- the four QFMM (fast-multipole method) mechanism keys refused by name
- the `method.functional` and screening-tolerance resolution points, visible as `XcKeyPolicyFor` in
  `io/src/validate_input.cpp`
- the two record mislabels

The lane record that listed them is not in the tree, so this list is carried as a statement rather than
re-verified line by line.

**What it waits on.** **Nothing that is an owner call — both were taken on 2026-09-20**: the device key
is added, and disk stays opt-in. The plan's closing sentence, *"What this leaves open for the stage:
nothing that is an owner call"*, still holds; its statement that what is left is lane work against
`driver/` and `io/` is superseded — what remains is the force posture's telling sentence.

### The `eri_store` seam increment — `code-defect` — **CLOSED 2026-09-22**

**What it is.** The second increment of the in-memory ERI store seam. The seam is the point where the
store is installed into the Fock build. On the unrestricted (UHF/UKS) path — the open-shell paths that
treat the two spins separately — it should honour `method.eri_cache_store` through the grant path, with
tests. A second piece is the `io/` schema half that a new record payload needs.

**Status: CLOSED, and it closed inside the first Phase 2 pull request (`217ecbd4`).** The head note of
this file has said so since 2026-09-21; **this entry's own body was left reading OPEN and is corrected
here**, which is the drift the head note could not reach.

- **The wiring landed.** `MakeEriStoreFactory` is called at **two** sites in
  `driver/src/run_driver.cpp` — the per-spin halves — over **one shared handle**.
- **The refusal narrowed rather than vanished.** `UnrestrictedEriStoreRefusalText(storePath, kind, isKs)`
  now takes the resolved selection's kind, so the refusal is the combination that genuinely cannot be
  honoured and not the whole unrestricted family. That is what the earlier text's "wired on the UHF path"
  gap was.
- **The schema half landed at 38:** schema 38 **widens the presence rule** of
  `resources_resolved.eri_store` rather than adding a key — the payload existed and was unreachable
  before serialization on an unrestricted run.
- **It carries its own test** (`driver/tests/eri_store_record_test.cpp`), and the reference build's
  footprint cases were re-run green for the lane that did it.

**The schema number, corrected again.** This entry read `kSchemaVersion = 37` and an earlier text read
`36`; at `23b7f156` the tree reads **`kSchemaVersion = 45`**
(`io/include/qcx/io/result_json.hpp:1940`), 38 for this item, 39 for the device-identity axis, 40 for
`properties.xc_gradient`, 43 for the `eri_cache` block and 44 for the certified-bound demotion. The
2026-09-22 figure of **40 is superseded** — it was true at the revision that read it and is not true
now, 45 adding `properties.total_gradient`.

**What closes it.** Nothing left — see above.

**What it waits on.** Nothing.

### Build/route reproducibility and the CI-blocking defects — `code-defect`

**What it is.** Two things bundled because they were blocked together: whether a build of the direct Fock
path is bit-reproducible, and the defects that blocked CI legs.

**Status: OPEN — reproducibility closed; the gcc-Release failure unverified but not evidently
standing; the Clang legs present in CI; CUDA has no lane and no local tree.** *The 2026-09-22 status
line, "one limb closed, two standing", is superseded by this re-derivation and is kept as history.
Across all four limbs the missing piece is the recorded run, not the implementation.*

- **Reproducibility: CLOSED.** The change that made the direct Fock reduction join in block order is an
  ancestor of this revision. The string *"the direct build is not bit-reproducible"* **no longer appears
  in `integrals/include/qcx/integrals/fock_build.hpp`**. The surviving mentions of non-reproducibility
  in the tree are about a *different* thing, the certified fp32 (single-precision) lane's comparison
  floor: `docs/qcx-run-schema.md`, `scf/tests/energy_leg_test.cpp` and
  `tools/bench/probes/four_config_probe.cpp`. The header now speaks of bit-identity instead.
- **The gcc-Release failure: UNVERIFIED, and not evidently standing.** The test is
  `TEST(Footprint, RiFirstIterationRefusesTheLightRung)` in `integrals/tests/footprint_test.cpp`
  (`:1868`); it is live and unskipped, and it sits in the routine selection — the large manifest names
  only its three sibling footprint cases (`integrals/CMakeLists.txt:459-504`). It is team-adaptive:
  `:1929` reads `DefaultOmpTeamSize()`, and the razor budget is built from that same `threadCount`, so
  a different core count moves both sides of the inequality together. The required check
  `linux-x86 gcc Release` runs the `wsl-gcc-release` preset with `ctest -LE large` on
  `ubuntu-latest`; that is a Release run of the routine selection, but on a runner that is not this
  host, and no local run is recorded here. **The 2026-09-22 "STANDING" reading is superseded**: the
  failure is a run-only claim and no run was charged to it during this re-derivation, while the
  mechanism reads as team-adaptive rather than as a fixed defect. The neighbouring gcc-Release
  team-size failure accommodated in `integrals/tests/fock_build_test.cpp:1778-1818` is a different
  test.
- **The WSL Clang rebuild: STANDING, and the leg exists in the tree.** **The 2026-09-22 sentence "It
  is not verifiable from the tree" is superseded**: both legs are there, `wsl-clang` and
  `wsl-clang-release` at `CMakePresets.json:57` and `:79`, with their matrix entries at
  `.github/workflows/ci.yml:272-280`. What is missing is a **recorded result**, not the leg. It is a
  build-leg state that no run in this checkout has been charged to.
- **The CUDA-tree rebuild: DECIDED, and there is no lane here and no local tree.** The owner's call
  of 2026-09-20 is that the CUDA build tree **is** rebuilt, of the order of 101 GB. That is what lets
  the freshness tool over that tree stop being a reporter and become a gate. Until the drift reaches
  zero the tool's own docstring keeps it a reporter, and the promotion is the stated reason to spend
  the disk. That call is recorded in `docs/phase2/phase2-stage19-close-remainder-plan.md`. **The
  2026-09-22 reading "the tree is rebuilt" is superseded**: `ci.yml:207` records that there is no GPU
  runner and no configuration in that workflow enables CUDA, and the only `CMakeCache.txt` under
  `build/` in this checkout is `build/windows-msvc/`'s. What that leaves is the rebuild and the drift
  work, not a decision; the rebuild is the owner's act, not a lane here.

**The CI half of this item no longer says what the earlier text said it said.** The earlier citation
held that `.github/workflows/ci-windows-release.yml` reads *"TESTS WERE REMOVED FROM CI BY RULING
(owner, 2026-09-16)"*, and concluded that the CI leg the item wanted had been removed. **That string is
not in the tree.** The workflow is now titled *CI Large* and contains exactly one job, `large-tests`,
which configures with `QCX_ENABLE_LARGE_TESTS=ON` and runs that category on Linux and Windows. The
per-push matrix in `.github/workflows/ci.yml` states the policy plainly: *"EVERY LEG RUNS TESTS."* So
tests are **in** CI, not out of it, and this item's CI limb reads inverted relative to the tree.

**What closes it.** The recorded runs: the gcc-Release footprint run and its ctest summary, the two
Clang preset runs and their summaries, and the CUDA-tree state — written into a tracked record. **The
missing piece is the recorded run, not the implementation**: no code defect is visible in the four
limbs. If the local WSL Release run fails, this reopens as a code lane. For the verification half, the
run that carries it is the green tag; the arc's relaxation of its closing condition moved that
evidence onto the tag, and a tag's green run is where it lives.

**What it waits on.** A build slot for the local Release legs (the gcc-Release footprint run and the
two Clang preset runs). The CUDA limb has no lane here and no local tree; the rebuild is the owner's
act, and the decision behind it is **taken**, so no owner call is owed — only the recorded run.

### The timing-protocol amendments — `instrument/process`

**What it is.** The timing protocol's own written amendments: parts of the protocol that were
pre-registered, later amended, and the residue the amendment does not reach.

**Status: OPEN, with the amendment clause itself already discharged and two provenance gaps.** The
variance amendment of 2026-09-18 landed and superseded the clean-band, serial-median and tier-rep-floor
parts of the protocol. **The pre-registration that carried the protocol and the amendment is not in
the tree, but it has a tracked successor**: `docs/phase2/stage19-l1-closing-record.md`, the Stage 19
closing record, restates the timing-protocol residue. "Not in the tree" is true only of the five
launcher citations, not of the record itself. The launcher names the pre-registration, as frozen
2026-09-04, in `tools/bench/fire-window/run_ladder_sweep.py`. The directory that held the Phase 1
corpus was retired with the arc's documents, so **the launcher still points at a path that does not
exist.** The void-protocol registry at `tools/bench/fire-window/voided_protocol_data.json` records
that retirement in its `authority.document` field — it cites the tracked restatement and names the
retired pre-registration beside it — and carries the exclusion rule: data collected under the voided
protocol is *"excluded from confirmatory analysis"* and usable only as pilot material. **That registry
is tracked and readable at 4,502 B at `23b7f156`**, so the exclusion landed and the file is present.

*Superseded — the 2026-09-22 reading, kept as history:* **The document that carried the protocol and
the amendment is not in the tree.** The launcher names it, as frozen 2026-09-04, in
`tools/bench/fire-window/run_ladder_sweep.py`. The directory that held the Phase 1 corpus was retired
with the arc's documents, so **the launcher still points at a path that does not exist.** The
void-protocol registry at `tools/bench/fire-window/voided_protocol_data.json` cites that same absent
document for its authority, in its `authority.document` field, and carries the exclusion rule: data
collected under the voided protocol is *"excluded from confirmatory analysis"* and usable only as
pilot material. **That registry is tracked and readable at 3,355 B**, so the exclusion landed and the
file is present. What is missing is any *disposition* for the larger body of window data the earlier
text described as untracked.

**What survives, and is checkable.** `tools/bench/fire-window/run_ladder_sweep.py` reads
`TIMING_MIN_CLEAN_REPS = 3`, and that constant still governs the clean single-call reps a timing row
must have, with the refusal written out in the same file. The unfired T0svp pass is likewise visible in
that file: the cell is not staged and the launcher says so, with the cost-floor reasoning written out
there too.

**The residue, stated plainly.** The amendment's remaining items are:

- the machine-state record set
- the quartet-count denominator and its 4 µs/quartet conversion — **supplied; no longer owed** (see
  the provenance paragraph below: the denominator is restated in the tracked closing record, and the
  per-quartet rate is computed and gated in `run_lean_gate.py`). *The earlier "remaining item"
  reading is superseded.*
- the machinery-family column for a one-call timing row
- the unfired T0svp pass
- the dry-run walkthrough
- a disposition for the void-protocol window data — **supplied 2026-10-19; no longer owed.** The
  registry's own `disposition` block records the larger body's state: the roots are absent from this
  checkout (`roots_present_here: false`), both entries carry `tracked: false`, and the deletion
  condition is not met (`deletion_condition_met: false`). *The earlier "still owed" reading is
  superseded.*

**The denominator's provenance is supplied, not gone.** No quartet-count denominator or 4 µs/quartet
conversion appears in `run_ladder_sweep.py` — that is the surviving true part of the earlier reading —
but the denominator is restated in `docs/phase2/stage19-l1-closing-record.md:47-93`, the per-quartet
rate is recorded in `tools/bench/fire-window/run_lean_gate.py:1465` and `:1591`, and the ratio at
`:2117`. The ~5 MB untracked window-data body is likewise absent from this checkout, which the
registry's `disposition` block records.

*Superseded — the 2026-09-22 reading, kept as history:* **Two of these I could not corroborate from
the tree**: no quartet-count denominator or 4 µs/quartet conversion appears in `run_ladder_sweep.py`,
and no ~5 MB untracked window-data body appears anywhere I searched. The records that held them were
retired with the arc's documents, so the provenance is gone. They are carried here as owed work, not
as verified findings.

**What closes it.** The registry and record items above. *Superseded — the earlier closing line, "The
registry and record items above, plus a disposition for the void-protocol window data", is kept as
history: the registry's `disposition` block (2026-10-19) supplies that disposition, so it is no
longer owed.*

**What it waits on.** Any timed reading at the end of it rides the **same clean-machine queue as the
profiler acceptance**: the same shared instrument, the same slot dependency.

---

## Stage 9 — the `excgrid` foundation repo

**Note on paths.** The kernels these two entries concern live in the **`external/excgrid` submodule**
(the `.gitmodules` entry `external/excgrid`), not in a top-level `excgrid/` directory. That directory
does not exist in this repository. The generated kernels are at `external/excgrid/generated/*.cpp`,
**at that submodule pin**. A reader of this repository alone will not see them without fetching the
submodule.

**The pin moved under this section, added 2026-09-22.** Both entries used to cite the pin as
`3c551d8`, tag `v0.1.2`. **The pin is now `440f97d`** — `external/excgrid`'s own pull request #1
(*"Add the functional contract, meta-GGA tier, grid derivatives and dispersion"*), the same change
the first Phase 2 pull request (`217ecbd4`) bumped it to. The contract PR regenerated the kernels, so
**every enumeration below was read at a pin that no longer holds, and the two entries now say which
of their readings survive it.** Nothing here claims either defect is closed: only a run settles that,
and no run has been charged to it.

### The `vsigma` NaN at zero gradient — `code-defect`

**What it is.** The generated GGA (generalized-gradient-approximation) kernels return a quiet NaN for
`vsigma` when the gradient is exactly zero, for a **bit-exact** `0.0` sigma and not merely a small one.
`vsigma` is the kernel's derivative output with respect to sigma, the squared density gradient. `lyp` is
the control and stays finite.

**Status: OPEN, with the mechanism visible in the generated source and the enumeration only partly
corroborated.** The kernels take `std::pow(std::sqrt(4. * sigmaAa) / …, 2)`, so differentiating at a zero
sigma differentiates a square root at its branch point. **Six exchange kernels were named as carrying
that form**, and it is visible in each of these files under `external/excgrid/generated/`:
`becke88_exchange.cpp`, `mpw91_exchange.cpp`, `pbe_exchange.cpp`, `pbesol_exchange.cpp`,
`revpbe_exchange.cpp` and `rpbe_exchange.cpp`. In `pbe_exchange.cpp` it appears in the enhancement
factor and in the potential.
The entry also named the three correlation kernels `pbe_c`, `pw91_c` and `p86` as affected in all three
spin slots. **Those three carry `vsigma` outputs**, for example in
`external/excgrid/generated/pbe_correlation.cpp`, but **I did not re-derive each one's expression**. So
the correlation half of the enumeration rests on a record that is no longer in the tree rather than on a
reading I can show.

**Re-read at the new pin `440f97d`, 2026-09-22 — the enumeration moved, and the reading is a count and
not a run.** Counting the named expression `std::pow(std::sqrt`:

- **Four of the six exchange kernels still carry it verbatim:** `pbe`, `pbesol`, `revpbe` and `rpbe`,
  four occurrences each.
- **Two no longer do:** `becke88` and `mpw91` carry **zero** occurrences of that form. They do carry
  `std::sqrt(sigmaAa)` (four each), which is the same **branch point** written differently — so the
  mechanism is not obviously gone, and **a reading cannot tell whether the derivative still evaluates
  to NaN there.** Stated as a reading, not as a fix.- **The three correlation kernels carry neither form**: zero occurrences of `std::pow(std::sqrt` and
  zero of `std::sqrt(sigma…` in `pbe_correlation.cpp`, `pw91_correlation.cpp` and `p86_correlation.cpp`
  at this pin. **So the correlation half of the enumeration is not corroborated at the new pin at
  all** — it needs re-deriving from the regenerated source, which is the first half of what closes
  this entry.

**What closes it.** A symbolic `sqrt(sigma)` cancellation in the codegen, then regeneration of the
affected `external/excgrid/generated/*.cpp` files, then a full re-run of the point checks. Regeneration
reorders the common-subexpression elimination, so the checks are not optional. **A clamp is not that
fix**: the limit is a specific value the shipped expression already computes, and the enforcement
contract forbids substituting a different one. The reachability question, whether a real run reaches
exactly zero gradient, rides the same change and needs a test added on the qcx side, in `grid/tests/` or
`driver/tests/`.

**What it waits on.** Nothing but the codegen change. It is confined to the `excgrid` repo.

### The `vrhoB` NaN at zero spin density — `code-defect`

**What it is.** The GGA exchange kernels return a NaN for `vrhoB` — the derivative output with respect
to the beta spin density — when that density is exactly zero. `rhoB = 0.0` NaNs `vrhoB` in `pbe`,
`revpbe`, `pbesol` and `pw91`, through `std::pow(0, -2/3) = +inf` multiplied by `rhoB = 0`. `becke88`
and `mpw91` stay finite.

**Status: OPEN.** It is a **second site**, not a restatement of the zero-gradient NaN above. This one
attaches to the density, not to sigma, so a fully spin-polarized run can hit it without ever reaching a
zero gradient. The four affected kernels and the two controls are the entry's own enumeration, and its
record is no longer in the tree. **What the tree shows is the `vsigma`/`vrhoB` output surface itself**,
which each of the named kernels carries.

**Re-read at the new pin `440f97d`, 2026-09-22 — the mechanism is still in the source, and it is
readable if you follow the constants.** The exponent is factored, which is why a grep for the
literal finds nothing:

- `pbe_exchange.cpp` carries `const double C80 = -2. / 3.;` … `const double C83 = std::pow(C53, C80);`
  with `C53` a spin density, and `result.vrhoB` is then built from `rhoB * … * C83`. **So the
  `pow(0, -2/3) * rhoB` product this entry names is in the file, one constant removed from the
  literal form.**
- `revpbe`, `pbesol` and `pw91` each publish one `result.vrhoB` and each carries the same factored
  exponent. `becke88` and `mpw91` publish one each and are the entry's two stated controls.
- **All five of those files are identical at the committed pin and in the submodule's working tree**,
  so the in-flight second-derivative work does not move this reading either way.

**What that does and does not settle.** It settles that the enumeration's mechanism is present at
this pin, which the literal-grep reading could not. **It does not settle the NaN itself** — whether
the derivative expression evaluates to NaN at exactly `rhoB = 0.0` is a run, and no run has been
charged to it. It stays OPEN on a stronger reading than it had.

**What closes it.** The same codegen-owner change as the zero-gradient site: one change, two sites, one
regeneration set. The reachability measurement named for that site settles this one too, and settles it
first, since this site needs no sigma condition.

**What it waits on.** The same codegen change, in the same repository, with the same regeneration set.

---

## Stage 11 — GPU DFT compute path

### The cross-architecture parallelization measurements — `measurement`

**What it is.** The remaining measurement family for CPU+GPU co-execution: the larger-fixture run whose
`(d,d,d,d)` self-quartet sat at the timing floor, and the corrected-method decomposition. The
`gpu_split` co-execution measurement is the piece that is blocked. It is blocked on a decision rather
than on code.

**Status: OPEN for the blocked piece.** The `gpu_split` axis value exists in the vocabulary and is
**refused by name** rather than implemented. `io/src/parse_input.cpp` refuses
`builder.execution_backend = "gpu_split"` with *"has no run path in v1"* written out, and
`io/include/qcx/io/run_input.hpp` records the same contract. So the current tree's answer to a
`gpu_split` request is a named refusal, which is conformant. What is missing is the decision about
whether to pursue it.

**What closes it.** An owner disposition on `gpu_split` non-pursuit, then a clean-slot co-tenant for the
measurement family with the co-execution implementation taken ahead of the rest of the family.

**What it waits on.** **The owner**, for the non-pursuit call. **The owner's three decisions of
2026-09-20 do not include this one**. They answer the device key, the disk posture and the CUDA tree,
all of them Stage 19's items (`docs/phase2/phase2-stage19-close-remainder-plan.md`). So this remains the
one entry in this file that still waits on an owner ruling. The measurement itself rides the
post-Phase-1 close's clean slot.

---

## Stage 12 — QFMM completion: full linear scaling

### The QFMM production increments — `measurement`

**What it is.** Two production measurements: the QFMM accuracy/performance crossover, and the benchmark
at 5000+ basis functions.

**Status: OPEN.** No tracked document carries either measurement.

**What closes it.** A clean-slot co-tenant for the crossover run, and the memory audit's path for the
5000+ run.

**What it waits on.** The clean-machine queue for the runs. Stage 12's own scope is the
benchmark-backed replacement of the QFMM crossover heuristic's unmeasured placeholder and the accuracy
presets' single-fixture budgets. The runs ride the close's queue, while the work and its decision rule
belong to this stage.

### The cost-table constant's provenance — `model/provenance`

**What it is.** Four constants in the automatic path-selection cost table that were left without
recorded provenance after the direct seed's re-anchoring landed. A constant that decides which Fock
build path a run takes, with no recorded basis for its value, is a number that gets trusted without
being earned.

**Status: OPEN.** The cost-table machinery is in the tree as a module family under `tools/bench/`
(`cost_table_backbone.py`, `cost_table_fit.py`, `cost_table_registry.py` and their siblings). The
analytic structure the constants calibrate is documented in `cost_table_backbone.py`'s module
docstring. The four constants' provenance is not recoverable from the tree. **Note:** that file's own
docstring cites a consult answer that lives under the path the repository's `.gitignore` excludes, so
the module's stated authority is not readable from a clone either.

**What closes it.** The cost-table owner's edit recording each constant's derivation, plus the Phase-2
calibration the entry's window named: an HF run-cost calibration. The item that named that calibration
was itself closed by owner disposition. The calibration it named is what remains.

**What it waits on.** The calibration is Phase 2 work. Stage 12 is the stage that feeds the QFMM row of
the auto-selection cost table.

### The QFMM silent-loss family — `code-defect`

**What it is.** A QFMM builder that does not wire its counters makes its own measurement impossible. It
does that silently, so the absence looks like a zero rather than like a missing instrument.

**Status: OPEN.** The counter surface exists in the tree:
`integrals/include/qcx/integrals/qfmm_fock_build.hpp` carries
`qcx::memory::WorkspaceBudget* workspaceBudget`, with the reservation-order contract spelled out in the
same header, and `integrals/include/qcx/integrals/qfmm_hf_build.hpp` records the shared-counter
arrangement. Whether every QFMM builder wires them is **not verified here**. The entry's original
per-builder detail lived in a lane record that is not in the tree.

**What closes it.** A QFMM engine lane that wires the counters. The production crossover and benchmark
measurements depend on them, which is why this entry is a prerequisite of the stage's own deliverable
rather than a separate concern.

**What it waits on.** Stage 12's own lane, and nothing external.

### The bench-corpus landmines and the ladder's modelling residues — `model/provenance`

**What it is.** Three residues in the benchmark corpus and the memory ladder's modelling: a `BF^2.784`
scaling law refuted at its own interior point, two spellings of a calibrated bar that disagree by 22 %,
and an unmeasured placeholder whose direction no data supports.

**Status: OPEN, with thin provenance.** The `BF^2.784` claim appears **only in this file's earlier
version**. No other file in the tree carries it, so that residue's derivation is not checkable from the
tree, and the record that held it is one of those retired in `bf3b34fa`.

**What closes it.** The bench-corpus owner's pass plus the Phase-2 calibration the entry's window named.
**The corpus is deliberately NOT changed for the ladder.** That is a decision, not an omission.

**What it waits on.** The corpus owner. Then Stage 12's measurement, which runs on that corpus and
consumes exactly these residues.

### The predictive memory model — `model/provenance` (not an item on the arc's list)

**What it is.** The predictive memory model was **REMOVED on 2026-09-17** and must be **REINTRODUCED in
Phase 2 as a fit over observed real runs**, never again as a hand-derived formula. What went with the
removal: the driver's admission layer (`MemoryModelTerms`, `CheckMemoryFit`, the modelled peak and the
cache-budget term), the run record's `resources_resolved.memory_model` block, and the tests that pinned
the formula.

**What enforces the limit today, and what decides a rung.** The memory limit is enforced by the
operating-system job-object cap. The rung is decided by the engine's own Create-time estimate. That
pair is the whole of the current mechanism: there is no prediction in it.

**Status: OPEN, gated. This entry is not a defect report**: it was created by the removal ruling rather
than by an item on the arc's list, and it is the only entry here with no such item behind it.

**What closes it.** The owner's recorded confirmation, **before any reintroduction work starts**. The
gate is a declaration, not a date, and it is checkable. The owner declares the algorithm surfaces
**FINAL** — the SCF (self-consistent field) iteration and DIIS (its convergence accelerator) machinery,
the DFT functional and grid paths, and the integrals engine's kernels and batch/blocking machinery —
meaning no algorithm change that moves the peak is in flight or planned, **and that declaration lands
as a dated decision record.** Only then does the fit start. It then carries three obligations:
observations collected silently on real runs, the provenance of each observation recorded, and a
refusal to predict outside the span actually observed.

**Why the gate exists, stated once.** A number fitted to a non-final state has **negative worth**. An
algorithm change moves the peak, so a fit taken before the surfaces stop moving describes a superseded
state. That is worse than no number at all, because it gets trusted. The retired formula had drifted
from the allocator by construction. It was caught wrong by 5×, 15× and 81 % across its own terms, and it
extrapolated nine times beyond the span it was fitted on. **This paragraph's figures are carried as the
reason the gate exists. Their measurement record is not in the tree.**

**Where it lands, and what it waits on.** It lands in **Stage 12**, the phase's measurement stage. That
stage's scope is the benchmark-backed replacement of unmeasured constants and single-fixture preset
budgets through the same harness: the same act on the same machinery, in the stage where the phase's
provenance-family entries already sit. It waits on **the owner's declaration**. The surfaces it must fit
cannot be final before Phase 2 builds them: the `excgrid` DFT paths, the GPU compute path, the QFMM
completion, the DFT validation. So no earlier phase can pass the gate.

---

## Stage 14 — DFT validation and benchmarking

### The `b3p86` P86 correlation variant question — `measurement`

**What it is.** A 0.146 Ha disagreement between this project's `b3p86` total energy and libxc's, which
the registry-folding fix did not remove. It is **unattributed**: no code site is blamed for it. The
honest description is a hypothesis, that P86 correlation is variant-sensitive inside libxc, and not a
finding.

**Status: OPEN, and corroborated in the tree.** The residual is named with its value in
`docs/phase2/phase2-stage10-rks-uks-integration-plan.md`: *"`b3p86` keeps a 0.146 Ha residual against
libxc 403 with no attribution to a code site"*. The same plan's table carries the functional's own
entry. The residual is recorded as a **named open defect** rather than an omission.

**What closes it.** A reference act, not a build lane and not a clean-machine slot: pin the P86 variant
against libxc's ids and the published definition, then re-reference. **No build lane is warranted until
the variant is settled**, because building a fix against an unattributed gap would be exactly the guess
the record refused.

**What it waits on.** The reference determination. Stage 14's declared channel is cross-checking the
functional evaluation itself against pylibxc/pyscf, separate from a whole-SCF cross-check.

### `mpw1pw91`'s reference — `measurement` — **CLOSED**

**What it is.** `mpw1pw91` had no verified reference energy: the functional was unverified rather than
known-wrong, so there was no gap to close and nothing to fix. The obstacle was that pyscf's *name*
lookup for MPW1PW91 fails in the libxc build used here, so no reference could be obtained by naming the
functional.

**What closed it: the measurement was made and the value is pinned in the tree.** The reference is
carried in `scf/tests/rks_convergence_probe_test.cpp`:
`{"mpw1pw91", "hybrid c_HF=0.25, mPW91 x + pw91_c, no LSDA base", -75.306794097420, 0.0}`. The comment
above it states both how and when: the reference is **not** the functional's name but the recipe's
explicit primitives, *"0.25\*HF + 0.75\*GGA_X_MPW91 + GGA_C_PW91"*, read against the recipe's own
definition rather than against a name, **measured 2026-09-18**. The probe's own row loop prints that
value as the reference and computes `dE` against it. That is the entry's named cheapest measurement,
done.

**The earlier text called this reference missing.** It was wrong: the value it quoted as the measurement
to obtain is the value the tree carries, obtained. **No further work is owed on this entry.**

---

## Stage 15 — the ladder's own selection (the phase close's consolidated backlog)

**Why these three land in a backlog section.** The stage that closes the phase carries a consolidated
backlog section (`docs/phase2/phase2-stage15-phase2-close-plan.md`). None of this phase's stages owns
the memory ladder itself, so the questions about *selecting across* it are phase-level and are parked
here rather than given stages of their own. The principle that moved them: a blocker belonging to a
carried entry does not vanish, it moves.

### The direct-Fock streaming rung — `code-defect`

**What it is.** A streaming rung for the direct Fock build: a build mode that streams the quartet set
rather than holding it, with a **sub-GiB c60 milestone** as its acceptance bar.

**Status: OPEN, with one target already refuted and one partial already landed.** The refuted target is
the `k × perBatchMetadataBytes` form, refuted at its own specification on 2026-09-03 by the
`O(nQuartets)` audit. That audit's record is **not in the tree**. The landed partial is the in-place
canonical sort plus per-batch weight transport, in three commits. The item's own conclusion is that the
rung is reachable only by **relaxing the canonical-order contract**, and that the
compressed-metadata-first partial is the step ahead of it.

**What closes it.** An engine lane on the canonical-order relaxation, reaching the sub-GiB c60 bar. The
bar is a measurement, and the item's own text fixes it.

**What it waits on.** The engine track. It is a member of the memory ladder this phase's batched/blocked
work builds.

### The 5000+ basis-function HF memory audit — `measurement`

**What it is.** A memory audit at 5000+ basis functions, whose headline output is a **gap list**: which
families have a batched/blocked rung in the tree, which have one only as a design, and which have
neither.

**Status: OPEN, with the blocker visible in the tree as a missing producer.** The audit runner exists as
`tools/bench/memory_audit_runner.py`, and it consumes an optional estimates document (`--estimates`).
**No producer of that document exists.** The runner says so itself, in a tracked file: *"omit
--estimates to run with every row marked UNCOMPARED (no producer of that document exists in this
tree)"*. A second tracked statement of the same fact is in `tools/falsifier_exemptions.txt`, registered
as an absence so that the never-under claim cannot be read as having run. The gap list itself landed in
a memory-audit lane record, which is **not in the tree**.

**What closes it.** The **batched/blocked rungs**, not a window and not a cap raise. The binding ruling
is the owner's own: *"no window and no cap raise unlocks this item: the batched rungs do, or nothing
does."* Two things follow. First, a path over the cap at ~5,000 basis functions is recorded as
**EXCLUDED BY DESIGN**, a verdict and not a failure. Second, the two admission refusals of 2026-09-05
were the gate catching a **dense intermediate**, the wrong algorithm, which is why this is a defect
report about the rungs and not about the cap.

**What it waits on.** The batched rungs. Its instrument is the post-Phase-1 close's clean-machine queue,
which is now Phase 2's.

### The flat-parallelism increment — `measurement`

**What it is.** The measurement half of the flat-parallelism work: a profiler-protocol wall measurement
at `k = 1` versus `k = 2`, plus a `k = 2` high-water fit-check.

**Status: OPEN — the code is landed, the measurement is not.** The landed code is in the tree and
visible. The per-slot machinery for `k > 1` runs through `integrals/src/fock_build.cpp`: the
bounded-concurrency seam, the `max(1, team/k)` per-slot split, the merge/wall accounting, the slots
running only at `k > 1`, and the FIFO worker pull. The measurement the entry owes is the one above.

**The binding constraint, which is the owner's:** **NO NESTED PARALLELISM**, flat parallelism only. The
per-batch chunked contraction's `k = 1` bit pin stays absolute. That constraint is stated in the tree in
`docs/phase2/phase2-master-plan.md`.

**What closes it.** The `k = 1`-versus-`k = 2` measurement and the fit-check, on a clean machine.

**What it waits on.** The same clean slot as the memory audit, and that slot exists only because the
memory audit belongs to Phase 2. The two are taken on by the Phase 2 engine track together.

**An artefact note that travels with this entry.** `benchmarks/data/r35-kwall-foldin.csv` carries a
`modeled_peak_gib` column sourced from the deleted predictive memory model. The column is listed in the
header, and the file's own note says it is **NOT REPRODUCIBLE FROM THIS TREE** and tells a reader who
fails to reproduce it to read the note rather than conclude the file is corrupt. **A reader is not to
try to reproduce that column.** It is a dead reference. The wall and fit-check readings are unaffected
by the deletion and remain the file's substance.
