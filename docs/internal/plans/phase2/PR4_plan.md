# PR4 — closing the analytic gradient slice

**Status:** EXECUTING 2026-10-19. **The PR3-merge gate is withdrawn by the owner:** PR4 lanes run
now, while the excgrid generation runs, and their changes go under the **same umbrella pull request
as PR3** (`myamlak/phase2-pr3`, PR #4). The single version bump stays **0.2.0**; no second bump is made
inside the PR. This plan assumes every PR3 deliverable has landed in the tree: the public S/T/V and
ERI derivative surfaces, the complete tau path, the dispersion module and its run path, the excgrid
second-derivative tier at 24 of 24 after D1, and the RKS/NOCV named refusal.

*Status update 2026-11-01: the umbrella landed. The tree is at version 0.6.0, commit `5194f1c8`,
through PR #9. The public S/T/V and ERI derivative surfaces, the excgrid second-derivative tier at
24 of 24 (`external/excgrid` `7e5bcce`), the tau path, the dispersion module and the RKS/NOCV
closure are in the tree; the strong-form Fock work (#8, #9) landed after this plan. The next
umbrella is the sigma/tau fixed-density Hessian extension, whose design and acceptance are in
`.claude/lane-status/sigma-tau-hessian-derivation.md`. The 0.2.0 statements below are the
2026-10-19 record.*

**Owner order:** the master plan's authoritative line
(`Stage 19 → 9 → 10 → 11 → 12 → 13 → 14 → 16 → 17 → 18 → Stage 15`,
`phase2-master-plan.md:1116`). Stage 19 runs first. The stage documents remain authoritative for
scope; this file decides order, parallelism, ownership, windows and the pull request.

## 1. What is open after PR3

| Stage | State after PR3 | Evidence |
| --- | --- | --- |
| 9 | `partial` by token only: re-derive the boxes; on the tree the D3 reference test and the CI/freshness closures leave at most the `pw91_c` named variant | `steps_summary.md:163-224` |
| 10 | `done` | `steps_summary.md:235-325` |
| 11 | `planned` — complete executable plan, no work started | `steps_summary.md:326-339` |
| 12 | `planned` — measurement-only, complete plan | `steps_summary.md:340-359` |
| 13 | `planned` with a **DEFERRED (user ruling 2026-09-08)** header; the master plan records the inconsistency | `phase2-master-plan.md:702`; `phase2-stage13-mpi-distributed-fock-plan.md:3` |
| 14 | `planned` — validation harness, trails what it validates | `steps_summary.md:373-381` |
| 16 | `partial`: open = the second-derivative integral increment and the funded RI-K derivative lane; the RI-J fitted-coefficient path has landed | `steps_summary.md:395-403`; `phase2-stage16-derivative-integrals-plan.md:62-64` |
| 17 | `partial` — PR3's D1 closes the tier breadth to 24/24. Open: the sigma/tau **fixed-density** Hessian extension (in flight in the working tree), the tier's acceptance question (unverified here: landing the untracked `grid/tests/xc_hessian_exactness_test.cpp` settles the qcx-side reading; the excgrid tier is evidenced at `7e5bcce`), and the validation leg (L7). The grid coordinate derivatives are landed. Meta-GGA beyond `tau_x` is a separate open family | `steps_summary.md:438-456`; `phase2-stage17-dft-derivative-layer-plan.md:95-108` |
| 18 | `closed` (2026-11-01); what remains is Stage 14 validation and the Phase 4 CPKS extension | `steps_summary.md:499-512`; survey rows S18-1…S18-6 |
| 19 | `partial` — open: the timed profiler-candidate acceptance, the gcc-Release failure (with the Clang and CUDA-tree limbs), the timing-protocol residue, the CUDA-tree rebuild. The knob-conformance family is closed, as are the `eri_store` seam, the device-identity path, `guess.type` and the reproducibility limb | `steps_summary.md:34-42`; survey row 12 |
| 20 | `planned` — D4 ruled 2026-11-01: reserve the reduced-grid fields now; the stage stays unstarted. The reservation is **not yet in the tree**. D2, D3 and D5 open. Blocks 0 (count report) and 1 (labelling audit) are independent of the placement and can start | `steps_summary.md:44-57`; survey row 13 |

**Resolved in Part 0 (2026-10-19):** `steps_summary.md` now states that second and higher
derivatives are no longer deferred (`steps_summary.md:419`), matching the stage plan's 2026-09-20
amendment (`phase2-stage16-derivative-integrals-plan.md:79-104`) and its order-N surface.

## 2. The arc: the analytic gradient, end to end

PR3 landed the pieces of the analytic gradient that did not need orbital response. PR4 closes the
slice: the response solver's missing half, the RI derivative path, the total gradient assembly, and
the Stage 19 debt that must clear first.

The Hessian slice (second-derivative integrals, harmonic frequencies) is **not** in PR4. It follows
the same chain after the gradient slice is accepted.

### 2.1 Lanes

Six code lanes at most, plus the clean-machine windows. Each lane owns its files exclusively;
no lane runs git; the coordinator reviews and commits.

| Lane | Owns | Delivers | Depends on | Acceptance |
| --- | --- | --- | --- | --- |
| **L0 — doc corrections** | `docs/phase2/` only (local, untracked) | The stale master-plan Stage 16/17/18 rows, the Stage 9 box count, the ROKS and Stage 13 contradictions, and the Stage 16 second-derivative sentence | — | Every corrected statement matches the tree and the later stage amendments; no source file is touched |
| **L1 — Stage 19** | `driver/src/run_driver.cpp` (sole writer), `driver/include/qcx/driver/selection_resolution.hpp`, `driver/src/selection_resolution.cpp`, `driver/src/internal/cli_help_text.hpp`, `driver/tests/`, `driver/CMakeLists.txt`, `io/` (schema owner for PR4), `docs/qcx-run-schema.md`, `integrals/{include/qcx/integrals/fock_build.hpp,src/fock_build.cpp,tests/footprint_test.cpp}`, `tools/bench/fire-window/` and `tools/check_binary_freshness.py` | The `guess` record (schema 42); the in-memory ERI cache key and record (schema 43) with two stale telling statements corrected; the `enforce_certified_bound` demotion at the driver family level and the two engine rungs (schema 44); **the force-posture sentence**; the gcc-Release footprint **evidence** (the failing assertion is already retired in code, so this is a run, not a fix); the Clang rebuild leg; the timing-residue record and the void-protocol disposition; the large-category failures (the 40-minute LeanWord timeout and the C24 far-pair record). The CUDA-tree rebuild is the owner's act | PR3's driver/io commits are landed; L1 takes ownership of `run_driver.cpp` on the same branch | Each item's own recorded evidence; the schema tests and the named refusals; the footprint test green in Release; the walkthrough output in the tracked record; the large-category fixes verified in their own dispatch |
| **L2 — Stage 16 RI + derivative Fock blocks** | `integrals/` RI derivative files, the new derivative-block entries, and their tests | The order-N **RI-J** derivative tier by the fitting-coefficient route; **and the two derivative Fock-block entries L5 consumes** — `C^T S' C` with `H'_ov`, and `J'_ov`/`K'_ov` with their skeletons. RI-K's derivative is named debt (its exchange contraction is not the settled route) and its total-gradient path must refuse by name | PR3's ERI tier and public surface; the landed `ri_gradient.*` one-off | Central FD at 1e-7 on the low-symmetry fixture; exact-fit H2 at 1e-10; order-2 FD of the order-1 gradient; `J'_ov`/`K'_ov` at 1e-7; the Coulomb skeleton equals PR3's ERI gradient at 1e-12 |
| **L3 — Stage 18 CPKS kernel + kernel surfaces** | `grid/` kernel-action files and `response/` kernel-form files; owner of `response/CMakeLists.txt` | The KS orbital-Hessian action (`XcKernelAction`, `KohnShamOrbitalHessian`) with the exchange-fraction parameter; **the RHS XC potential derivative `EvaluateXcKernelDerivativeBlock`** (assigned here by the coordinator: L3's plan scoped it out, L5 cannot build it without grid internals); the additive response-report entry | PR3's D1 tier | CPKS against finite differences of the DFT energy (svwn, pbe0, tau_x); the HF operator's anchors bit-identical; a functional without a tier refuses by name; the RHS block against displaced-geometry potentials at 1e-7 |
| **L4 — Stage 18 solver band** | `linalg/` sparse seam, `response/` band files | The medium explicit-CSR band and the representational band selector beside the dense and matrix-free bands; the multi-RHS amgcl seam. The CSR band is cold by design; warm starts stay on the matrix-free band | — | Multi-RHS against a dense reference; band boundaries at 128/129, 5000/5001 and the nnz cap; the same small-gap physics solved through all three bands |
| **L5a — ResponseState + dispersion gradient + SCF reference** | `response/` state surface, the `dispersion/` gradient entry, `scf/gradient_reference.hpp` | The perturbed-density/`ResponseState` with one solver per displacement ordinal and the warm-start evidence; the D3 coordinate gradient (D4 refused by name); the converged-reference extraction | — (landed response/scf/integrals surfaces) | The state owns the previous solution vectors and reports reuse; D3 FD at 1e-6; non-converged and stale-screening refusals |
| **L5b — total gradient assembly** | `properties/` gradient assembly; driver exposure requested through L1 | The total HF/DFT gradient (S/T/V + ERI Coulomb/exchange + XC with tau + response + dispersion), with the stationarity and energy-reconstruction gates and the named refusals | L2's derivative blocks, L3's kernel surfaces, L5a | Total gradient vs central FD for HF, `pbe` and `tau_x` on the low-symmetry fixture at 1e-7; terms equal the landed surfaces at 1e-12; dispersion separable |
| **L6 — Stage 9 boxes** | the excgrid clone (D1's tree) and the D3 generator/table | **Closed except the `pw91_c` named variant:** the D3 reference test and the four fixes are in `7e5bcce`; the CI/freshness boxes are recorded closed on the excgrid CI run. **Box 5 exposed four verified D3 defects** — the coordination-number radius is halved, the Angstrom-to-Bohr conversion is inverted, the flat r0 index is wrong, and the C6 generator's tuple typo leaves the table truncated and contaminated. The reference run (`dftd3 water.coord -zero -func b3-lyp`) prints **−6.34e-6 Ha**, and an independent transcription matches it to 1.5e-9 only with all four fixes. The D3 work joined the **excgrid umbrella under PR3** (landed as #3), because PR3 ships the dispersion consumer and must not pin a wrong kernel | — | Each box's own closing path; the D3 reference test green on every excgrid leg; the regenerated table dense and byte-checked |
| **L7 — Stage 14 validation** | `tests/` validation files only | The derivative-layer validation legs: gradient, tau, dispersion and NOCV against pyscf/reference | L2, L3, L5 | The stage's own budget line; no figure ships from a provisional canary |

Ownership guards:

- `driver/src/run_driver.cpp` has one writer, **L1**; L5b requests its exposure edit.
- **`io/` schema numbers are L1's** in PR4 because its bumps land first: `guess` 42, ERI cache 43,
  certified-bound demotion 44. The total-gradient and blocking blocks took 45–47; the next free
  number is 48.
- The `response` module has three writers by file: **L3** (operator and kernel files), **L4**
  (solver-selection files) and **L5a** (`response_state.*`). If the module cannot be split cleanly,
  L3 lands first and the others rebase. **`response/CMakeLists.txt` is L3's single-writer file**;
  L4 and L5a hand their stanzas to the coordinator after L3's commit.
- `integrals/` has two writers on disjoint files: **L2** and **L1**'s test fix.
- `dispersion/` has one writer, **L5a**; `scf/gradient_reference.hpp` is L5a's; `properties/` is
  L5b's.
- `external/excgrid` has one umbrella: **L6** plus D1's pending work. No qcx lane edits the submodule.

Cross-cutting items the stage plans do not own, and their disposition:

- **The RKS orbital-interaction analysis returning the HF decomposition** is the same defect PR3's
  E1 refusal closes; it is not open after PR3.
- **The double-hybrid provider seam** was scoped to join the excgrid umbrella with L6. Only the
  status enum value `kRefusedMissingProvider` landed; the provider interface itself is not in the
  tree.
- **Property coverage and the wavefunction view, and ROKS**, are independent `properties/`/`scf`
  lanes. ROKS was ruled **in** on 2026-11-01, overturning the Stage-10 §2.5 reading; it is a
  funded Phase 2 item (`phase2-funded-program.md`).
- **The Fock-build planner** is a later arc. Its first half is unblocked, but its device-aware half
  shares the resource seam with Stage 13's deferral.
- Sweep checkpointing, geometry optimisation and harmonic/anharmonic frequencies follow the Hessian
  arc; the meta-GGA family beyond `tau_x` is a separate functional-family increment; the
  after-Phase-1 start-condition table entry is a docs line.

### 2.2 Waves

| Wave | Runs | Why |
| --- | --- | --- |
| 0 | L0, L1, L2, L3, L4, L5a, L6 | Five qcx code lanes plus L0 and the excgrid lane; L5a's three pieces need no L2/L3 surface |
| 1 | L5b | Needs L2's derivative blocks and L3's kernel surfaces, read from their records |
| 2 | L7 | Needs the artifacts it validates |
| held | Stage 11 (GPU), Stage 12 (QFMM), Stage 20 | Each needs an owner decision on when; Stage 20's D4 is ruled, and the stage stays unstarted by that decision |

**Stage 11** is independent and has a complete executable plan, but it is a separate execution target
and a heavy CUDA build. It starts as its own branch and PR either in parallel with this arc, if a lane
is free, or after it. **Stage 12** is measurement-only; it books its clean-machine windows and runs after
them in priority. **Stage 20** stays unstarted by the 2026-11-01 decision (D4 ruled: reserve the
reduced-grid fields now); it is not held by an unruled placement.

## 3. Pull-request shape

**The bladawiec work shares PR3's umbrella pull request** (`myamlak/phase2-pr3`, PR #4). No second
bladawiec branch or PR is opened; the PR's scope grows to the whole derivative arc, and its single
version bump stays **0.2.0**. The excgrid work (D1 plus L6) is one excgrid umbrella with its own
bump: 0.4.0. Stage 11, if started, remains a separate branch and PR with its own bump, because
mixing a second execution target into the gradient arc would hold the gradient behind a CUDA port.

`driver/src/run_driver.cpp` remains L1's single-writer file inside the same branch; L5b requests its
exposure edit. The `io/` schema numbers 42/43/44 landed; 45–47 were taken by the total-gradient and
blocking blocks; the next free number is 48.

## 4. Windows and measurement

The owner's low-activity windows (03:00–06:00 and 08:00–12:00 local) carry every figure. One heavy job
owns a window; a build never runs beside a timing run.

Priority inside the next windows:

5. Stage 19's timed profiler-candidate acceptance (2.5–3 h quiet, ≥12 GiB free, ≥28 GiB commit).
6. Stage 12's QFMM crossover sweep and preset re-validation.
7. Stage 14's validation sweeps (correctness ones may run outside a window; any timed one may not).

## 5. Cross-repo coordination

- **Excgrid:** D1's tier generation is PR3's; L6's five boxes join the same umbrella, one version
  bump, one PR. Deferred fixes found during D1 join it too.
- **Boys:** no remaining Phase 2 item needs a Boys change. A change needed by a measurement campaign goes to the single
  Boys umbrella, with a tag and a re-derivation of every affected figure.
- The coordinator reviews every subagent commit. The
  portfolio decision (two, three or four) follows C's sweep and D's probe.
- **Consults:** no T1 until roughly 08:00 on 2026-10-20. T2 Q-255 (meta-GGA exact conditions) is out.

## 6. Verification

Per PR: Release and Debug builds; `ctest -LE large`; the `large` subset in Release; ASan; WSL gcc and
clang parity; clang-tidy; the commit hook; the CI rollup including the macOS and windows-msvc
matrices once the workflow fix is pushed. A green rollup is not read as coverage of a matrix that was
never created.

Per item:

- **L1:** the gcc-Release footprint test in Release; each knob's refusal and record field; the CUDA
  tree's freshness reading before and after the owner's rebuild.
- **L2:** central FD at 1e-7 on the low-symmetry fixture; the RI energy's gradient through the fitting
  coefficients, not a second integral path.
- **L3:** CPKS against finite differences of the DFT energy; the HF operator's existing anchors
  unchanged; the kernel term absent, not zero, when a functional has no tier.
- **L4:** a synthetic small-gap system exercises the band choice; the dense and matrix-free bands keep
  their anchors.
- **L5:** the total gradient against central FD for HF and DFT; the dispersion term separately
  differentiated; the translational sum zero.
- **L6:** each box's own closing evidence, read from the excgrid tree.

## 7. Risks and owner decisions

| Risk | Trigger | Response |
| --- | --- | --- |
| `response` module contention | L3, L4, L5 need the same files | Split by file before dispatch; if not separable, L3 first, the others rebase |
| `run_driver.cpp` contention | L1 and L5 both need it | L1 is the single writer; L5 requests the edit |
| Same-branch CI cost | the umbrella now carries both arcs | One push per verdict; no second bladawiec PR is opened |
| Stage 11 starts too early | CUDA build competes for windows and memory | Owner decision; if started, a separate branch, never sharing a window with a timing run |
| Stage 20 placement | It changes the grid Stage 17 differentiates | D4 ruled 2026-11-01: reserve the reduced-grid fields now, the stage unstarted; the reservation's placement is the open item |
| Measurement starvation | Stage 19 and Stage 12 all want windows | Fixed priority above; one job per window; a wide canary never ships |

**The PR shape is settled by the owner's instruction of 2026-10-19:** the bladawiec work runs now,
under PR3's existing umbrella pull request, with the single bump 0.2.0.

Decisions this plan needs from the owner:

1. **Stage 11:** start in parallel as its own PR, or hold until the gradient arc merges.
   Recommendation: hold.
2. **Stage 20 placement (taken 2026-11-01):** reserve the reduced-grid fields in Stage 17's frozen
   contract now; the stage stays unstarted. The reservation is not yet in the tree.
3. **Stage 13:** confirm its DEFERRED status stands.
4. **ROKS (settled):** unlanded and out of the deliverable by the plan's §2.5; it does not hold the
   token back (`steps_summary.md:318-322`). The older `phase2-work-plan.md:240-243` reading is
   superseded.
5. **RI-K derivative and the non-direct gradient families:** the settled fitting-coefficient route
   covers RI-J only; RI-K's exchange contraction is different. Fund an RI-K derivative lane in PR4,
   or record it as named debt with the RI-JK total-gradient path refusing by name. The same
   disposition covers RI/QFMM/GPU total gradients in PR4: only the direct and lean families get the
   total gradient; the others refuse by name, and the paths are recorded as debt, not boundaries.
   Recommendation: record as named debt unless a consumer needs them in this arc; L5b's acceptance
   is on the direct path.
6. **Void-protocol window data:** the registry's cited authority documents are retired and the data
   roots are absent from this checkout. Repoint the registry to the new tracked record (recommended),
   and rule whether any surviving copy outside the repository is deleted now or only after the T0svp
   grid produces its own Amendment-2 numbers.

## 8. First actions after the gate opens

1. **The gate is open** (owner, 2026-10-19): the existing umbrella branch is the target; the PR3-merge
   condition is withdrawn.
2. Dispatch L2, L3 and L5a now; L4 as soon as a lane frees; L1 starts on the driver/io work while
   keeping `run_driver.cpp` its single-writer file. No lane runs a heavy build while D1's generation
   sentinel is absent.
3. Dispatch L5b after L2 and L3 report; L7 after L5b.
4. Take the owner decisions above at the wave-0 boundary, not later.
1. Keep the window priority: the timed measurement waves, then Stage 19's timed item and Stage 12.

## 9. Roadmap update — 2026-11-01

Entered from a planning consult and verified against the tree before entry. Where the consult and
the tree disagree, the tree wins and the correction is stated.

**What remains, verified 2026-11-01.**

- **Stage 19 (partial):** timed profiler-candidate acceptance (clean-machine window), the
  gcc-Release failure, timing-protocol residue, the CUDA-tree rebuild. The knob-conformance family
  is closed.
- **Stage 9 (partial):** at most the `pw91_c` named-variant wording remains; re-derive the box list
  before calling the token `partial`. The CI/freshness boxes are recorded closed and the D3
  reference test is in the tree.
- **Stage 16 (partial, corrected 2026-11-01):** the public S/T/V and ERI first-derivative surfaces
  have landed (`ComputeOneElectronGradient`, `ComputeEriGradient`), and the fitted Coulomb
  derivative is landed at orders 1 and 2 (`ri_gradient.hpp`, `ComputeRiCoulombDerivative`). What
  remains is the second-derivative integral increment (Work Item 1) and the funded RI-K derivative
  lane (Work Item 2), which the Q-344 adjudication records; the consult's "grid-motion Hessian" is
  out of this stage's scope and its "three-centre derivative" is already covered for RI-J. See
  `.claude/lane-status/q344-plan-adjudication.md`.
- **Stage 17 (partial, corrected):** the functional second-derivative tier is complete at 24 of 24
  (`external/excgrid` `7e5bcce`), not seven-wide as the consult said. Open: the sigma/tau
  **fixed-density** Hessian extension (in flight in the working tree), the tier's acceptance
  question (unverified here: the untracked `grid/tests/xc_hessian_exactness_test.cpp` and the
  excgrid evidence at `7e5bcce` settle it), and the validation leg. The grid coordinate
  derivatives are landed.
- **Stage 18 (closed by 2026-11-01):** all four former open rows are landed and tested — the
  CPKS kernel form (`response_kernel.hpp`, `response_kernel_test.cpp:739-751`), the explicit-CSR
  band (`response_band.hpp`, `response_band_test.cpp:241-621`), the `ResponseState` warm-start
  surface (`response_state.hpp`, `response_state_test.cpp:579-1200`) and the total gradient
  assembly (`properties/gradient.hpp`, `gradient_test.cpp:626-1379`). What remains is Stage 14's
  validation and the Phase 4 CPKS extension; see `.claude/lane-status/q343-plan-adjudication.md`.
- **Stages 11, 12, 13, 14, 15:** planned; 13 is deferred by owner ruling (2026-09-08).

**Order and parallelism.** Stage 19 → Stage 9 → Stage 16 and Stage 17 in parallel → Stage 18 →
Stages 11/12/13/14 as resources allow → Stage 15 last. Stage 9 is a foundation for Stages 10, 11,
14 and 17. Stage 18 depends on Stage 17's second-derivative tier.

**The next block.** The sigma/tau fixed-density XC Hessian extends the existing
`EvaluateXcGridMotionHessian` walk. It does not add the consult's proposed `ao_response_third.*`
and `xc_hessian.*` files: the derivation, assembly, acceptance pins and seven-stage plan are in
`.claude/lane-status/sigma-tau-hessian-derivation.md`, and the implementation runs against it. The
refusal text is corrected to name the real cause. A functional with no registered
second-derivative tier in the excgrid registry, or a tier that does not span its mask, is refused
by name. The AO third tier is available and is no longer a reason to refuse. The version bump is
decided at PR time under `CONTRIBUTING.md`; the derivation note proposes 0.7.0 (MINOR), not the
consult's 0.6.1.

**Cheap seams for later phases (price: no per-call cost).**

- Phase 4 Stage 4.4 (TDDFT/TDA excited-state gradients): reserve a `third_functional_derivative`
  entry in the excgrid kernel contract as an empty stub with a named refusal.
- Phase 6 Stage 6.6 (VPT2): ensure `ResponseState` can carry third-order perturbed densities by
  reserving the third-order terms in `response_state.hpp`.

Both are seams, not unbuilt tiers; neither is built in this block.

**Owner decisions taken (2026-11-01).**

1. **Stage 11:** HOLD until the gradient arc merges.
2. **Stage 20 placement:** RESERVE the reduced-grid fields in Stage 17's frozen contract now; the
   stage itself stays unstarted. The reservation is an open action item, not a landed change.
3. **RI-K derivative and the non-direct gradient families:** FUND an RI-K derivative lane in the
   gradient arc. RI-JK and the other non-direct total-gradient paths stay refused by name until
   that lane lands; the funded lane is the next Stage 16 work item after the Hessian block.
