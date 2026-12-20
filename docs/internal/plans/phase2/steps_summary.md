# Steps Summary — Phase 2 (DFT + GPU Integrals + QFMM Completion)

This is the phase status summary. It gives one planning status per stage, for Phase 2 only. The
Phase-1-era tracks had a separate global summary.

The status vocabulary is `done`, `partial`, `planned`, `planning`, `not planned` and `dropped`.
*(Added 2026-09-22: Stage 16/17/18 carried the off-vocabulary words "partly landed" and
"substantially landed" until this revision. They now read `partial`, which is the vocabulary's word
for what they are, and each entry's body carries the nuance instead.)*

The master plan is `docs/phase2/phase2-master-plan.md`. Every stage records its own decisions at
kickoff, and landings are recorded the same way.

This file was generator-owned until 2026-09-20. A generator rendered it, and a check script failed
any commit where the two disagreed, so the generator was edited and never this file. Both tools
have since been removed from the tree, so this file is now edited directly.

**The entries are in the phase's execution order, not the stages' numeric order** — Stage 19 runs
first, and the close runs last despite carrying a lower number. The authoritative line is the master
plan's: `Stage 19 → 9 → 10 → 11 → 12 → 13 → 14 → 16 → 17 → 18 → Stage 15 (close)`.

- **partial** — Stage 19: the post-Phase-1 close's remaining items. Added 2026-09-19.
  **Recorded here for the first time on 2026-09-22** — the stage has been in the master plan and in
  the worklist since 2026-09-19 and had no entry in this summary, so a reader of this file alone
  could not tell it existed.

  **What it is.** The five post-Phase-1 requirement items that were not at DONE on tree evidence at
  that arc's final revision, re-homed by the owner's ruling of 2026-09-19: the timed
  profiler-candidate acceptance; the knob-conformance family; the `eri_store` seam increment;
  build/route reproducibility with the CI-blocking defects; and the timing-protocol amendments. It
  runs **before every other stage in this phase**. Its plan is
  `docs/phase2/phase2-stage19-close-remainder-plan.md`, a staging record.

  **Standing:** two items closed inside the first Phase 2 pull request — the **`eri_store` seam
  increment** (the presence rule widened, the seam wired on the direct family's per-spin halves,
  schema 38, with its own test) and the **device-identity input path** (the owner call was taken and
  the lane work landed; schema 39). **Open:** the timed profiler-candidate acceptance, which needs a
  clean-machine window rather than an implementation; the standing gcc-Release failure (unverified
  in this checkout; the Release footprint test settles it); the timing-protocol residue; and the
  CUDA-tree rebuild (unverified here; the owner's rebuild plus the freshness tool's reading over
  that tree settles it). The per-item evidence is
  `docs/phase2/carried-forward-from-post-phase-1.md`'s Stage 19 section.

- **planned** — Stage 20: a symmetry-adapted angular grid for the exchange-correlation quadrature.
  Added 2026-09-22. **Recorded here for the first time, and its placement is a proposal, not a
  ruling** — read its entry in the master plan's sequencing notes before scheduling anything against
  it. **Its placement is not ruled**: the stage's own header proposes the position and says so, while
  its *Decisions taken* section records **one call taken inside the stage — TD1, the wedge orbits out
  under the detected full group rather than the Abelian computational group — and D4 ruled
  2026-11-01 (reserve now, stage unstarted); D2, D3 and D5 remain open.** Its
  own proposed position is after Stage 19 and after Stage 9, and before Stage 17, for a reason that
  is real — Stage 17 differentiates the grid, so a grid whose shape changes afterwards invalidates
  what the derivative layer was written against — but that reason has already been overtaken in
  practice, because **Stage 17's contract is written and its derivative layer has landed.**
  Its plan is `docs/phase2/phase2-stage20-symmetry-adapted-grid-plan.md`, a staging record, and
  **that file is authoritative for the stage's scope, blocks, measurements and dependencies.**

- **partial** — Stage 9: the excgrid foundation repo. This is the standalone repository that holds
  the quadrature grid, the exchange-correlation functionals and the D3 dispersion.

  Two terms, since the rest of this entry leans on them. **XC** is short for exchange-correlation,
  the part of a density-functional calculation that a fitted functional approximates instead of
  computing exactly. The **grid** is the set of points in space where that functional is evaluated.

  **What the stage is.** The plan was re-shaped on 2026-09-08, by the owner's rulings of that day.
  The re-shape settled these properties:
  - The standalone `excgrid` is one repository with grid and XC unified.
  - The D3 dispersion lives repo-side.
  - It carries the full §2.10 functional set, with order-1 kernels.
  - It follows boys-style conventions.
  - It has no DAG entry and no PCH. The DAG is the project's directed graph of module
    dependencies, and a PCH is a precompiled header.

  It sits in-tree at the monorepo root, which is where that ruling placed it, and it has been the
  submodule `external/excgrid` since the pin moved it there on 2026-09-17.

  The other decisions of that day:
  - niedoida codegen is the implementation source, and Libxc is the verification and definitions
    source, reached through pylibxc and pyscf on the Python side.
  - The Yacas smoke test PASSED, byte-identical, on 1.8.0-win64.
  - Sub-stages 9.1–9.7 were re-shaped per the plan's §A.
  - The qcx-side §9.3 and §9.5 land in `grid/` post-fire.
  - Full plan: `docs/phase2/phase2-stage9-dft-xc-foundation-plan.md`.

  **Landed 2026-09-10, under the excgrid-consumption ruling, which superseded §A.3 in part.** The
  repository was WIRED into the qcx build graph:
  - the dual-path `add_subdirectory(${EXCGRID_ROOT} external/excgrid)` in the root `CMakeLists.txt`,
  - `EXCGRID_BUILD_TESTS` forced off,
  - and a `FATAL_ERROR` branch for a missing tree.

  The FIRST qcx-side consumer landed with it: §9.5's `qcx::grid::XcGridEngine`, plus the
  translation from `Molecule` to `excgrid::Geometry`. `qcx-grid` links `excgrid::excgrid` PUBLIC.
  `grid/tests/xc_assembly_test.cpp` is green, the grid module is 48/48, and the docs gate reports
  zero warnings.

  Still open at that moment: §9.3, which is the density assembly, the screening and the batch API;
  the ASAN leg; and the stage-10 composition.

  **§9.3 CLOSED 2026-09-13.** The still-open list immediately above is the 2026-09-10 snapshot, and
  this paragraph supersedes it. All four §9.3 deliverables landed 2026-09-11:
  - the values-and-gradients AO tier,
  - the density-weighted screening and the shell-blocked assembly,
  - the batch and block pass,
  - the counted cover and scaling gates.

  A further gate change extends the counted `O(nGrid × nSig)` bound to an 8x chain ladder at 24,
  48, 96 and 192 atoms. On that ladder the kept-AO count is FLAT at 12, while the dense
  anti-template grows 506x and the coverage slack stays positive at every rung. Across the union of
  both ladders, 24/48/96/192 and 48/96/192/384, which is five sizes spanning 16x, the count never
  leaves 12.

  The ASAN leg was never open, and it is clean at the new count. The whole `qcx-grid-tests` binary
  is 69/69, 600.8 s, exit 0, with no sanitizer report, in `build/windows-msvc-p2-asan`. It was
  re-run 2026-09-13; it was 68/68 until that change added the 69th test.

  Still open in-stage at that point: the 5000-class rung and the stage-10 composition, which is a
  different stage. The 5000-class rung was MEASURED to be blocked by `excgrid`'s per-point Becke
  partition, NOT by the screening. The grid BUILD times were 1.1 / 2.9 / 12.5 / 78.3 s at 48 / 96 /
  192 / 384 atoms, a local exponent of 2.65, so 384 to 5000 is about 3.7 h at N^2 or about 19 h at
  that exponent.

  **Why the token is still `partial`, stated so that it is not read as staleness.** Stage 9's own
  exit checklist, §A.11, which replaces §6, still carried 8 of its 9 boxes unticked. The 2026-09-12
  verdict block declined those boxes rather than losing them. Most are repo-side CI legs that cannot
  run from this monorepo's root, but two are un-demonstrated work: `excgrid/tools/verify_pyscf.py`
  had no recorded green run, and the §4.5 add-a-functional procedure had never been exercised
  end-to-end. The qcx-side half is the one ticked box, and §9.3 is closed above.

  **SUPERSEDED 2026-09-15.** Every one of the four claims immediately above is stale, and the box
  count it states was already wrong when it was written. The record for this is the Stage 9 close
  lane's own record. §A.11 has TWO ticked boxes, not one, so the open count is **7 of 9**.

  1. `excgrid/tools/verify_pyscf.py` is not "no recorded green run". It runs, and its state is a
     NAMED red: re-measured on the tree of 2026-09-15, it reports 114 mismatches, 90 of them from
     `p86` and 24 from `pw91_c`, with the other **16 of 18 zero**, the worst being `pw92` at
     8.24e-09, and exit 1. The two that were red when that sentence was written, `rpbe` and
     `mpw91`, were ruled to full precision and re-measured green.
  2. The §4.5 add-a-functional procedure HAS been exercised end-to-end: `rpbe`, on 2026-09-13, in
     the change that ticked §A.11's own box. The guide's corrected text was then walked by a
     NON-AUTHOR on `pw86`, on 2026-09-15, which found five divergences. Four were guide wording: no
     branch for "source unreachable, numeric oracle reachable"; the `tools/verify_pyscf.py`
     `FUNCTIONALS` table missing from the complete list; the CMakeLists ordering; and
     `kernel_test.cpp`'s size-pinned array as a second edit. All four were corrected in
     `excgrid/docs/maintainer-guide.md`. The fifth was a REAL CODE DEFECT rather than a
     documentation one. `generate_one()` piped yacas' stdout straight into the kernel and trusted
     only the exit status, so an expansion error REPLACED a committed kernel and then blessed
     `xc_defs/freshness.json`. Yacas prints those errors to stdout and exits 0, measured at 472 and
     1087 bytes. `inspect_expansion()` now refuses before either of those happens.
     `excgrid/tools/regenerate_test.py` drives both reproduced failures: 4/4 green on the fix, and 2
     of its checks RED against the pre-fix code, which is the regression proof. Three regenerated
     kernels are byte-identical through the guarded path.
  3. The 5000-class rung is NOT blocked. The "≈3.7 h at N^2 or ≈19 h" above extrapolates a
     different fixture and is about 70-450x off a DIRECT measurement of the partition itself. That
     measurement was taken on the `excgrid/src/block_grid.cpp` revision named here. The fixture was
     an H chain at 1.4 Bohr, radial 30 and angular 50, minimum of 3. The TOTAL build times were
     713.0 ms / 2.23 s / 4.67 s / 9.65 s / 24.7 s / 72.3 s at 96 / 192 / 384 / 768 / 1536 / 3072
     atoms, with doubling ratios of 3.13 / 2.09 / 2.07 / 2.56 / 2.93 and a whole-span exponent of
     1.33. That puts 3072 to 5000 at **2.31 min** at that exponent, 2.56 at the last-pair ratio and
     3.19 at pure N^2. Peak RSS was 337.5 MiB at 3072. Its scope is the TOTAL build only, since the
     split belongs to other lanes' instrumentation. It is a chain fixture on one loaded laptop,
     which makes it a local number and not a hardware-general claim.

  **What held the token at `partial` at the 2026-09-15 reading was the box list, not the rung.** What
  that list named is the verification box's `pw91_c` named variant, which the 2026-09-20 ruling made
  a pass condition rather than a red. The repo-side CI legs are recorded closed on the library's own
  CI run, and the D3 reference box is closed by the landed test; the stage plan's §A.11 carries both
  records.
  *(Corrected 2026-10-19: this paragraph said `p86` and `pw91_c` "are red by decision". `p86` was
  fixed on 2026-09-17 — three transcription defects, recorded in the excgrid lane record and
  visible in `external/excgrid/tools/verify_pyscf.py`, where `p86` is a normal `FUNCTIONALS`
  entry rather than a variant — and now reproduces Libxc to 4.07e-15, taking the run total from
  114 mismatches to 0 (not re-run here; `external/excgrid/tools/verify_pyscf.py` against a probe
  built from `7e5bcce` settles it). `pw91_c` is the sole
  `VARIANT_ORACLES` entry: its 24 deviations print and count as named variants, reported and never
  a pass.)*

  **RE-DERIVED 2026-11-01 against the tree: all NINE §A.11 boxes are ticked and none is open.**
  At the audit revision SEVEN were ticked and TWO were open by checkbox state — the D3 box and the
  verification box. Both are now ticked on the evidence in their own entries: the D3 reference test
  has landed (an energy reference; the coordinate-gradient half remains finite-difference-internal),
  and the verification box is ticked under the 2026-09-20 ruling's wording, with `pw91_c` as the
  sole named variant. The 2026-09-15 reading above — FOUR ticked and FIVE open at that date — is
  the state it was taken at, not the current count. **The token `partial` no longer follows from
  the box list it cites.**

  Box 2, the frozen kernel-API contract written before either side codes, is ticked on artifact
  order re-read today with `git log --diff-filter=A`. The four public seam headers and
  `excgrid/docs/kernel-api.md` first landed together in the scaffold change, every implementation
  file of both sides landed in the next change 41 s later on the same date, and the qcx-side
  consumer did not land until the excgrid-consumption ruling. The limit is stated in the box rather
  than hidden: commit order is not authorship order.

  Box 9, the excgrid re-shape plus the phase-status row plus the three documents' stale fixes, is
  ticked with all five halves re-verified against the tree: the decision record and its own fix
  list; the Stage 9 row here; `architecture.md`; the after-Phase-1 parallelization proposal's
  start-condition rows; and `phase2-master-plan.md`. Its scope limit is recorded rather than
  implied. `dft-xc`-as-a-module wording survives in the Stage 10 plan's header and in the Phase 3
  and Phase 4 master plans. Those are named as findings and left alone, because those files are not
  this box's and not this lane's.

  **The box list that held the token at `partial` was narrower but not empty.** Boxes 1 and 3's
  repo-side CI clauses and box 4's freshness-in-CI clause are recorded closed 2026-09-20 on the
  library's own CI run `35517610500`; that run is on `myamlak/excgrid`, not in this checkout, so it
  is unverified here. *(Corrected 2026-10-19: this paragraph said the freshness property IS enforced at
  commit time, with `.githooks/pre-commit` invoking `excgrid/tools/check_freshness.py` on 20
  codegen inputs. The tree says otherwise: the hook carries no `check_freshness.py` call and no
  `excgrid` reference. The gate that does run is `excgrid`'s own CI `codegen-freshness` job,
  `tools/regenerate.py --check`, which the Stage 9 plan already names at
  `phase2-stage9-dft-xc-foundation-plan.md:433-435`. That is a real gate, but it is NOT the one the
  box names, and its scope is narrower than `regenerate.py --check`.)*

  Box 5, the D3 dispersion's "vs a known reference value" check, has landed:
  `external/excgrid/tests/d3_test.cpp:111-119` carries the reference (`dftd3 V3.2 Rev 1 …
  Edisp = -0.00000634 au`), wired at `external/excgrid/CMakeLists.txt:101`. The external value is
  an **energy** reference; the coordinate gradient remains finite-difference-internal
  (`d3_test.cpp:46-93`). The test's green is unverified here; building and running `excgrid-tests`
  (`ctest -R D3Test`) settles it.

  The in-tree halves were re-measured in this tree on 2026-09-15 rather than inherited. The
  standalone suite is 39/39 in 8 suites, 1389 ms, exit 0 — the 2026-09-15 reading, not a current
  count — from a binary newer than every excgrid input. The Doxygen
  gate exits 0 with zero warnings. `verify_pyscf.py` was re-run against a probe built from HEAD's
  sources, and it reproduced the reading it was handed: 114 mismatches, 90 `p86` and 24 `pw91_c`,
  with the other 16 of 18 at zero.

  **Updated 2026-09-17 (the excgrid re-shape's wording).** The clause above that the
  `dft-xc`-as-a-module wording "survives in the Stage 10 plan" is the 2026-09-15 reading,
  and it is superseded here. That instance, which is the plan's header plus its §2.2, §10.1 and
  §10.3 uses, and the Phase 4 Stage 5 plan's entry criterion are FIXED to `excgrid` wording. The
  Phase 3 and Phase 4 master plans' instances STILL STAND. At edit time both files carried another
  lane's uncommitted hunks, so they are reported rather than edited.

  agent: strong

- **done** — Stage 10: RKS/UKS/ROKS SCF integration. This is the stage that lets a
  density-functional calculation run through the SCF driver.

  Three terms first. **SCF** is the self-consistent field loop, which keeps refining the electron
  density until it stops changing. **RKS** and **UKS** are the restricted and unrestricted
  density-functional forms of that loop; they differ in whether the two spin channels share one set
  of orbitals. **ROKS** is the restricted open-shell form.

  **The plan.** A COMPLETE coding-agent-executable plan. Its §1 carries a load-bearing architectural
  finding against the master outline, and the GPU-seam retirement's local-vs-origin note was added
  to it. Full plan: `docs/phase2/phase2-stage10-rks-uks-integration-plan.md`.

  **Landed 2026-09-13: §10.3, the driver-side RKS/UKS composition.** The refusal lifting followed in
  its own change the same day. `driver/src/internal/ks_composition.hpp` composes the direct family's
  `buildCoulombOnly` and `buildExchangeOnly` halves with Stage 9's `qcx::grid::XcGridEngine` into
  §10.1's seam triple, which is the Fock matrix, the Coulomb part and the energy contribution. It is
  wired through all four builder arms, which are RHF and UHF crossed with lean and machinery, and
  §2.4's direct-family-only whitelist landed beside it.

  The `ResolveScfPath` refusal of `rks` and `uks` was removed LAST. That refusal was the only thing
  keeping a DFT-labelled request from running as plain Hartree-Fock. It was removed after 12
  `KsCompositionTest` run-layer tests and the end-to-end driver pairs went green.

  Measured: RKS = UKS = `slater` on H2/STO-3G at 1.4 bohr, -1.025009958088 Ha, 2 iterations,
  converged, identical across both builder members and both grid tolerances. The same fixture's RHF
  is -1.1167143252. This is a PIN, not a cross-package validation.

  Still open in-stage at that moment: 10.4 and 10.5, ROKS, and the §2.1 additive-vs-CRTP decision
  entry, which is §5's own checklist item and which the peer session owns. §10.5 was NOT blocked on
  the oracle. pyscf 2.14.0, the version `excgrid/requirements-verif.txt` pins, is present in WSL and
  absent on Windows because pyscf ships no Windows wheels. It was blocked on the qcx side of the
  cross-check, which is the same build slot §10.4 needs. ROKS is blocked because no `MethodType`
  enumerator exists.

  **Closed 2026-09-13: §10.4, §10.5 and that §2.1 entry.** The still-open list immediately above is
  the §10.3-moment snapshot, and this paragraph supersedes it.

  §10.4 is CONFIRMED with **no DIIS/CDIIS change**. DIIS is the standard convergence accelerator for
  an SCF loop, and CDIIS is its commutator-based variant. `scf/tests/rks_convergence_probe_test.cpp`
  is 8/8 green and measures, on H2O/STO-3G:

  - At the SCF convergence defaults, which are a user directive re-pinned on 2026-08-30 at energy
    1e-8 and density 1e-6, `svwn` stops on the **DENSITY** leg. It achieves dE ~3.9e-12 (0.000)
    against the 1e-8 energy leg, and rms dD 6.904e-07 against the 1e-6 density leg.
  - The density leg binds in **8 of the 9** tolerance arrangements. The energy leg binds at exactly
    one of them, which is 1e-10 energy against a loosened 1e-4 density.
  - The (75,302) to (150,434) refinement moves the energy **1.669e-06 Ha**, while moving the
    density-leg crossing only **~3.8e-12**, which is 0.000 of the density tolerance.

  The finding: grid noise enters the ENERGY, and because the energy leg does not bind it can reach
  the stop only through the DENSITY leg, by moving Vxc and hence D. That is structural, since near
  the fixed point E is quadratic in D, so 1e-8 on energy is ~1e-4 on density.

  §10.5's cross-check closed the same day, in the §10.5 cross-check lane record: RKS = UKS =
  -74.731860216318 against pyscf's -74.731862824900, a difference of +2.609e-06 attributed to the
  grid by measurement. The §2.1 additive-vs-CRTP call is **recorded as its own dated decision**.

  **A separate `excgrid` defect landed alongside them, and it is named here rather than folded in.**
  The hybrid registry stored **full** kernels while its weights came from published
  **correction**-form formulas, which is recorded as its own dated decision. As a result `b3lyp`
  carried a double-counted LSDA exchange, wrong by **5.953 Ha** at -81.228233582343. It was fixed in
  the change that folded the weight, taking the Slater weight from 0.80 to 0.08, which is the folded
  value libxc writes for the same recipe. The probe's pyscf-anchored pin was added in the same day's
  follow-up at 1e-05 (`scf/tests/rks_convergence_probe_test.cpp:749`), a tolerance derived from a
  floor measured in-run, the largest correct-functional gap being 2.829e-06.

  The two line-level values above are run-dependent in their third digit. They are carried as a
  spread, with both observations cited in the plan's own record. After the fix: `b3lyp`
  -75.275063845848 with a gap of +2.580e-06, `bhandhlyp` +1.782e-06, and `pbe0` bit-identical.

  **Two residuals are NOT fixed, and they are named as open defects rather than omissions:**
  - `b3p86`, at 0.146 Ha against libxc 403, unattributed to a code site, because P86 correlation is
    variant-sensitive inside libxc.
  - `mpw1pw91`, unverified, because no reference is obtainable.

  Both are carried as NAMED OPEN DEFECTS on the post-Phase-1 arc's own worklist, which is another
  lane's, filed by the registry-residuals lane.

  Every box in the plan's §5 exit checklist is now ticked except its phase-status-summary line. That
  line's global half is another lane's and still carries the pre-close reading; the Phase-2 artifact
  carrying this stage's row is this file, round-trip-verified. The §0.2 pre-pickup check is ticked
  with a scoped re-verification.

  **ROKS alone is unlanded.** §2.5 puts it outside Stage 10's deliverable by decision, because the
  actual deliverable is RKS + UKS and no `MethodType` enumerator exists. The row's status token was
  therefore left for the coordinator to rule on, and that ruling is recorded here: the token is
  `done`, ruled 2026-09-13. This is what reconciles the token with the paragraph above it. Unlanded
  ROKS does not hold the token back, because it is out of the deliverable by the plan's own §2.5,
  and not by an omission here.

  agent: strong
- **planned** — Stage 11: GPU DFT compute path. This is the plan to move the
  exchange-correlation grid evaluation onto the graphics card.

  Glossary: **GPU** is the graphics processor, and **CUDA** is NVIDIA's programming interface for
  it. **AO** means atomic orbital, the basis functions the calculation is expressed in.

  **The plan.** A COMPLETE coding-agent-executable plan. It puts a GPU-resident XC grid evaluation in
  front of `GpuJkFockBuilder`, which is a CUDA port of the landed tiered AO evaluator. GPU
  traversal of the QFMM, the fast multipole method used for far-field Coulomb work, is removed from
  the scope. The stage has a hard dependency on Stages 9 and 10, and it is CUDA-only, per the
  GPU-seam retirement's portability policy. Full plan:
  `docs/phase2/phase2-stage11-gpu-dft-compute-plan.md`.

  agent: strong
- **planned** — Stage 12: QFMM crossover and preset validation at scale. This stage was renumbered
  from 13.

  Glossary: **QFMM** is the fast multipole method, which computes far-field Coulomb interactions
  cheaply. **RI-J** is the resolution-of-the-identity approximation to the same Coulomb term. A
  **crossover** is the system size at which one of the two becomes the better choice.

  **The plan.** A COMPLETE coding-agent-executable plan, with no new QFMM algorithmic work. It
  measures a replacement for the placeholder constant in the QFMM-versus-RI-J crossover heuristic. It
  also re-validates the accuracy presets' measured multipole budgets. Both run through the
  comparative-benchmarking track's LANDED harness, its Steps 1-5 with Step 6 executing, extended
  with the spatial-extent axis.

  The stage feeds the QFMM row of the driver's builder-selection cost table, and it overlaps the
  Phase-1 QFMM production track's measurement slice.

  The earlier, non-CUDA Stage 12 was dropped by the GPU-seam retirement on 2026-08-29, and the slot
  was renumbered. Full plan: `docs/phase2/phase2-stage12-qfmm-validation-plan.md`.

  agent: strong
- **planned** — Stage 13: MPI-distributed Fock build. This stage was renumbered from 14.

  Glossary: **MPI** is the message-passing standard that lets one calculation run across several
  machines. A **Fock build** is the assembly of the Fock matrix, the operator the SCF loop
  diagonalises.

  **The plan.** A COMPLETE coding-agent-executable plan. It adds a minimal ExecutionContext, which
  owns the MPI communicator, plus Boost.MPI vendoring, both under the up-front
  dependency-resolution policy. Static dispatch comes first and dynamic dispatch is deferred, which
  follows niedoida's `#ifndef _WIN32` finding. The first target is DirectJkFockBuilder's
  shell-quartet batches. Full plan: `docs/phase2/phase2-stage13-mpi-distributed-fock-plan.md`.

  agent: strong
- **planned** — Stage 14: DFT validation and benchmarking. This stage was renumbered from 15.

  **The plan.** A COMPLETE coding-agent-executable plan. It extends the comparative-benchmarking
  track's landed harness to RKS and UKS. The work is a sweep over functionals and molecules against
  pyscf, which is the reference implementation the project validates against. It also measures the
  grid-error budget against the per-preset grid-error line that the scaling-audit re-scope defined.
  Full plan: `docs/phase2/phase2-stage14-dft-validation-plan.md`.

  agent: strong
- **partial** — Stage 16: derivative integral infrastructure. Added 2026-09-17.
  **Updated 2026-09-22.**

  **Landed:** the one-electron derivative tier — overlap, kinetic and nuclear attraction, orders
  one and two, all three operator centres, verified against central differences at 1e-8 — and the
  four-index ERI derivative path, verified at **3.294e-12** first order and **4.889e-10** second
  against the stage's pre-agreed 1e-7. (The two deviations are the lane record's, not re-run here;
  `two_electron_derivative_test` and `md_derivative_test` with gtest XML and their
  `worst_deviation` properties settle them.) The derivative-aware screening and its quartet-level
  companion landed with them. The **pair-bound producer** the screen multiplies **has since
  closed** (`ComputeTwoElectronPairBounds`), so the product rule, the filter and the pair numbers
  are all in the tree now.

  **Open, and it is two rows:** the **second-derivative integral increment** (the Hessian arc) and
  the **funded RI-K derivative lane**. The public S/T/V and ERI derivative surfaces have landed:
  `ComputeOneElectronGradient` and `ComputeOneElectronFockDerivative` in
  `integrals/include/qcx/integrals/one_electron.hpp`, and `ComputeEriGradient` and
  `ComputeTwoElectronFockDerivative` in `two_electron.hpp`. The RI-J derivative through the fitting
  coefficients has landed at orders 1–2 (`ComputeRiCoulombDerivative`,
  `integrals/include/qcx/integrals/ri_gradient.hpp:192,214`). RI-K's exchange contraction is the
  funded next Stage 16 work item (PR4 §9).

  This is a STAGING RECORD, not a coding-agent-executable plan. The executing lane writes the
  detailed plan at kickoff, following the Stages 9-14 pattern.

  Glossary: a **derivative integral** is an integral differentiated with respect to nuclear
  positions, which is what a geometry gradient needs. **ERI** is an electron-repulsion integral, and
  **RI** is the resolution-of-the-identity approximation that avoids computing it exactly.

  **Scope.** The analytic nuclear-coordinate derivatives of the classes an energy gradient needs:
  overlap, kinetic, nuclear attraction, the 4-index ERI, and the 3-center RI integral `(μν|P)`. The
  RI path therefore never materializes a 4-index derivative. These go on a public `integrals` surface
  that the module's headers do not expose today, measured at the revision this staging record was
  written against on 2026-09-17. The stage reuses the existing shell-pair and class screening rather
  than adding a second path.

  **Explicitly deferred:** derivatives through QFMM; the GPU derivative path; and solvent effects.
  **Second and higher derivatives are no longer deferred** (stage plan amended 2026-09-20; recorded
  here 2026-10-19): the analytic-Hessian and frequency tier that Phase 6 Stage 6.5 consumes is in
  the phase's scope, and the surface takes a derivative order from the start.

  **Modules:** `integrals`, with no DAG change.

  **Validation:** against finite differences, at the donor plan's own thresholds, which are 1e-8 for
  S/T/V and 1e-7 for ERI and RI.

  **What it unblocks:** the re-homed work item in Phase 3 Stage 3.5, Phase 4 Stage 4.2's
  nuclear-displacement right-hand side, and Phase 6's HF and DFT gradients, analytic Hessians,
  frequencies and reaction paths.

  Estimate: 2-4 weeks. Full plan: `docs/phase2/phase2-stage16-derivative-integrals-plan.md`.

  agent: strong
- **partial** — Stage 17: DFT derivative layer, covering grid and functional
  derivatives. Added 2026-09-17. **Updated 2026-09-22.**

  **Landed:** the grid's coordinate derivatives, computed and exposed through a public door for
  the first time; the contract growth that carries them; and the exchange-correlation gradient
  assembled end to end and accepted at **2.362e-10 Ha/Bohr against a 1e-8 bar**, with its net
  force at 3.005e-15 and its energy-path-versus-gradient-path consistency line **exactly zero**
  (recorded at `.claude/lane-status/lane-xc-gradient-driver.md:29`; `xc_gradient_test` and
  `xc_gradient_hessian_test` at HEAD settle it).
  **The gradient is now reachable from a run**, which it was not at the 2026-09-21 reading:
  `properties.xc_gradient` is an input key, the Kohn-Sham composition assembles the gradient when a
  run asks for it, an unhonourable request is refused by name, and the lane is exercised from an
  input file on disk. Two documentation corrections landed beside it, recording the gradient in the
  molecule's canonical atom order.

  **Closed 2026-11-01:** the functional second-derivative tier is complete for all
  **twenty-four** shipped functionals. `external/excgrid` at `7e5bcce` (PR #3, "Complete the
  second-derivative tier") tiers the remaining seventeen and fixes the zero-gradient and
  zero-spin-density kernel corners, so every name in `kRegistry`
  (`std::array<const XcFunctional*, 24>`) carries a tier that spans its required mask. The
  seven-wide state this entry recorded on 2026-10-19 was the state after excgrid PR #2
  (`075b97e`).

  This is a STAGING RECORD.

  **The contract grows first.** The frozen kernel-API contract grows to carry per-point derivative
  quantities and the grid's own coordinate derivatives. This follows Stage 9's seam-freeze pattern,
  which fixes the interface before either side is coded.

  **Scope.**
  - The grid's coordinate derivatives, ∂(grid point)/∂R and ∂(weight)/∂R, in `external/excgrid`. A
    Becke quadrature is centred on the atoms, so it is defined relative to the nuclei and the grid
    moves with them. That is the channel a DFT gradient has and an HF gradient does not.
  - The functional's second-derivative tier, which the kernel API's own documentation already names
    as a documented mechanical generator extension. See `external/excgrid/docs/kernel-api.md`.
  - The qcx-side XC gradient assembly on the Stage 9 and 10 `grid` and `scf` consumer path.

  **Modules:** `external/excgrid`, which sits outside the DAG, plus `grid` and `scf` with no DAG
  change.

  **Explicitly deferred:** meta-GGA and range-separated derivative tiers; the GPU derivative path;
  TDDFT and TDA excited-state XC gradients, which are Phase 4 Stage 4.4's and consume this stage,
  where TDDFT is time-dependent density-functional theory and TDA is the Tamm-Dancoff approximation
  to it; and dispersion derivative work.

  The kernel half has NO dependency on Stage 16, so the two axes do not serialise.

  **What it unblocks:** Phase 3 Stage 3.5's DFT half; Phase 6 Stage 6.2's `DftGradient` and, through
  it, DFT geometry optimisation; Phase 6 Stages 6.5 and 6.6 on the DFT side; and Phase 4 Stage 4.2's
  CPKS extension together with Stage 4.4.

  Estimate: 3-5 weeks, the largest of the three. Full plan:
  `docs/phase2/phase2-stage17-dft-derivative-layer-plan.md`.

  agent: strong
- **partial** — Stage 18: CPHF and CPKS orbital response. Added 2026-09-17.
  **Updated 2026-09-22.**

  **Landed:** the orbital-Hessian operator in its Hartree-Fock form, matrix-free, with the
  diagonal preconditioner and an iterative solver that keeps its previous answers — in a module of
  its own, which settles the module-boundary decision this record owed at kickoff. The operator
  also reserves the seam a density-functional kernel will use (`HessianExtraTermFn`), with the
  reason it belongs on the left of the equation written beside it.

  **Closed by 2026-11-01:** the density-functional kernel form (`response_kernel.hpp:24-27,41`, with
  exchange fraction and kernel term, and finite-difference tests at `response_kernel_test.cpp:739-751`),
  the medium explicit-CSR solver band (`response_band.hpp:40-135`; tests `response_band_test.cpp:241-621`),
  the perturbed-density state surface with warm-start evidence (`response_state.hpp:97-115,138`; tests
  `response_state_test.cpp:579-1200`), and the total gradient assembly
  (`properties/include/qcx/properties/gradient.hpp:109`; tests `gradient_test.cpp:626-1379`).
  **The nuclear-displacement right-hand side is landed**: `response_gradient.hpp`,
  `response_gradient.cpp` and their test are tracked in the `response` module since `8361b216`.
  What remains is Stage 14's validation (its own stage), the Phase 4 Stage 4.2 CPKS extension
  (Phase 4, not this phase), and the two seamless reservations recorded in the roadmap. *(The "second pull request's plan" this entry used to point
  at for the shape and the four validation invariants does not exist in this folder at this
  revision. The derivative chain's own record is `plans-functional-derivative-device.md`, and the
  stage's acceptance shape is in the master plan's Stage 18 section. Unverified: naming the file
  the sentence means and then listing `docs/phase2` is what settles the absence.)*

  Glossary: **CPHF** is the coupled-perturbed Hartree-Fock procedure, and **CPKS** is its
  density-functional counterpart. Both solve for how the orbitals respond when the molecule is
  perturbed.

  This is a STAGING RECORD.

  **Scope.** The orbital-Hessian operator, which is the sigma, or A·x, matrix-vector product, in its
  HF and KS forms. The coupled-perturbed Z-vector and CPHF solve, with the `(ε_a − ε_i)`
  preconditioner and the solver-band ladder the response plan already names: small dense, medium
  explicit-CSR through the vendored amgcl sparse-solver seam, and large matrix-free conjugate
  gradients. The nuclear-displacement right-hand side, which is what makes a gradient as distinct
  from the electric-field right-hand side that makes a polarizability. The CPKS extension, which
  consumes Stage 17's second-derivative tier. And the perturbed-density and `ResponseState` surface.

  **This decision is settled:** the `response` module owns the orbital response. Phase 3's donor
  puts the solver under a `Linalg` developer with `linalg`-module infrastructure, while Phase 4's
  master plan produces a `response` module; the tree follows the latter, and the DAG edge that
  `tools/check_dag.py` and `architecture.md` §3 and §14 require was followed when the module
  landed.

  **Explicitly deferred:** dynamic and frequency-dependent response; user-facing polarizabilities and
  the `[response]` input block, which are Phase 4 Stage 4.2's and now consume this stage;
  magnetic-field and GIAO perturbations, where GIAO is the gauge-including atomic orbital scheme used
  for magnetic properties; TDA and TDDFT eigenvalues and vectors, which are Phase 4 Stage 4.1's and
  run on this stage's operator; and MPI distribution of the response solve.

  **What it unblocks:** the re-homed work item in Phase 3 Stage 3.5; Phase 4 Stages 4.1, 4.2 and
  4.4; and Phase 6 Stages 6.1 and 6.2, plus the analytic path of 6.5 and 6.6.

  Estimate: 4-5 weeks. Full plan: `docs/phase2/phase2-stage18-orbital-response-plan.md`.

  agent: strong
- **planned** — Stage 15: Phase 2 close, consolidation and sign-off. This stage is new.

  **The plan.** A COMPLETE coding-agent-executable plan. It covers a decision-record sweep, a
  doc-accuracy sweep, a master-plan reconciliation, a QFMM-benchmark reconciliation, and the Phase 2
  closing checklist. Two items in the doc-accuracy sweep are named in the plan: the QFMM skeleton
  label, and the Treutler-Ahlrichs item struck on 2026-09-12 as already landed. The renumbering was
  applied at placement on 2026-08-30.

  **The symmetry-parity work moved out.** This phase briefly carried the symmetry-parity work as a
  new Stage 15, on 2026-09-12. It was PROMOTED OUT of it the same day, because the measured
  conditional was met at 3.70x fewer ERI blocks. It went to the post-Phase-1 arc, as the symmetry
  plan and its own worklist item there. The close's round trip, 15 to 16 and back to 15, and the
  withdrawn §1.7, are recorded in its own header.

  **Scope widened 2026-09-17 with the derivative and response stages above.** The close now trails
  Stages 16, 17 and 18 and executes LAST despite carrying a lower number. Its §1 backlog sweep and
  its exit checklist therefore cover those three stages' decision records, including the
  orbital-response module placement, their documentation ripples, and the two out-of-folder
  follow-ups the master plan's header names: the phase-status summary's Phase 2 rows and the
  start-condition table in the after-Phase-1 parallelization proposal. Its header sentence that
  Stage 14 is the last stage the master plan actually named is retained there as a dated statement.
  Full plan: `docs/phase2/phase2-stage15-phase2-close-plan.md`.

  agent: strong
