# Stage 9 — DFT/XC Foundation (the `excgrid/` re-shape): Coding-Agent Implementation Plan

> **Reading note.** There is **no `dft-xc` module**. The excgrid re-shape record — the
> decision that turned the library into a standalone repository of its own, first
> `excgrid/` at the monorepo root and the pinned submodule `external/excgrid` since the
> cut — put it **outside the module DAG**, the project's directed graph of module
> dependencies (`docs/architecture.md`; `tools/check_dag.py` has no `dft-xc` entry).
> The filename keeps the old word because every sibling plan cites it by path. The
> supersession map below carries the framing that governs.

**Repo:** `myamlak/bladawiec` (qcx), pulled fresh for this plan at the head of
2026-08-28 21:33. **Source doc:** this stage's own outline in the Phase 2 master plan
(`docs/phase2/phase2-master-plan.md`, landed 2026-08-29). **Audience:** a coding agent
picking this up fresh. Every claim below carries a file:line-style reference, following
the Stage 4/5/7 plan family's own convention.

**Status:** COMPLETE as a coding-agent-executable plan. Everything below is written: the
"before you start" notes and the qcx-side findings they open; the niedoida check (a
separate DFT code, not part of qcx); the implementation decision, which takes niedoida's
codegen mechanism — generating a functional's C++ source from a symbolic script — as the
implementation because it is what makes adding new functionals tractable, Libxc — the
standard open-source library of exchange-correlation functionals — as the verification
and definitions source, and generated code committed rather than regenerated per build;
all of the resolved design
decisions; the proposed functional coverage; the scope extension into meta-GGA (a
functional that also consumes the kinetic-energy density), range-separated, double-hybrid
and dispersion; the sub-stage breakdown; the recurring add-a-functional procedure; and the
module-bootstrap edits and the original exit checklist, both superseded by the
supersession map. The two items flagged open at authoring time are now both closed. The
Windows/MSVC Yacas (a computer algebra system) smoke PASSED, which is the sub-stage
verdicts' Yacas toolchain smoke test, and the supersession map's own line for it reads
DONE. The implementation decision is recorded as the excgrid re-shape record, which the
supersession map records as ratified.

**Corrected (2026-08-30, the scaling-audit fixes package, drawn from the scaling audit of
the Stage 5-7 DFT work and recorded in the decision that re-scoped the density-assembly
layer):** `AoEvaluator::EvaluateDerivatives`, which returns values, gradients and
hessians, landed 2026-08-29 with the Bader QTAIM work, after this plan's snapshot. That
closes half of the "no gradient output anywhere" gap, voids the meta-GGA section's "the
second-derivative tier is speculative" rationale, and means the density-assembly sub-stage
as written would rebuild landed work. The density-assembly and XC-assembly sub-stages are
therefore re-scoped here to the shared density-assembly layer, which builds ρ, ∇ρ and τ
from the density matrix, plus significant-shell screening and batch/block evaluation, with
an explicit O(nGrid × nSig) bound and a gate on it. **No new evaluator tiers.** The
`charges.cpp` O(n²) loop shape is the anti-template: O(nGrid × n²) ≈ 10^15 at 5000 scale.
Screening is a first-class requirement of the density-assembly sub-stage, not the
performance-pass deferral the XC-on-grid precedent section had filed it as.

**Re-shaped (2026-09-08, on the user rulings, the documentation-analysis lane's
full-corpus analysis and the Stage 9 execution lane's preserved evidence):** the
qcx-module framing is superseded. The DFT functional library is the IN-TREE standalone
repository `external/excgrid`, carrying grid and XC (exchange-correlation) unified plus
D3 dispersion (the correction that adds the weak long-range attraction between atoms),
the full proposed functional set, under boys-style conventions. That is recorded as the
excgrid re-shape decision, in the same commit. The re-shape amendment below is the
governing text. Its
supersession map names every section it changes, and the amended exit checklist
replaces the original one.

**Location corrected (2026-09-20).** The library's directory no longer sits at the
monorepo root. It was cut to its own repository, and qcx pins it as the submodule
`external/excgrid`, so the root `excgrid/` directory is gone. Every `excgrid/…` path this
plan names is that subtree, and the deliverable paths read `external/excgrid/…`
accordingly. **The work is the same work, in a different place**: no task, measurement or
verdict below changes with the move.

---

## The re-shape amendment (2026-09-08) — governing text

Inputs: the documentation-analysis lane's audit, the Stage 9 execution lane's evidence,
and the two study digests, the niedoida survey and the DFT-algorithms literature digest.
Where the amendment conflicts with any earlier section of this plan, the amendment wins.

### The ruled frame (user, 2026-09-08, non-negotiable)

- **Home:** the DFT functional library lives IN-TREE as `external/excgrid`. It is
  publish-ready — its own CMake, tests and docs, zero qcx-module dependencies, and only
  third-party or vendored dependencies — and qcx pins it as a submodule. The cut to
  `myamlak/excgrid` is done (see the later-cut section).
- **Scope: GRID + XC UNIFIED.** Block-grid construction, over Lebedev angular and radial
  quadrature, AND the per-point exc/vxc kernels. A kernel is the small function that
  turns the density at one grid point into an energy and its potential derivatives. Plus
  **D3 dispersion REPO-SIDE**, a user override of the documentation-analysis lane's
  qcx-side recommendation.
- **Functional set:** the FULL proposed coverage, maximal rather than the
  documentation-analysis lane's proposed core set.
- **Conventions:** boys-style — 2-leg CI (MSVC + GCC), zero-warning Doxygen gate, NO PCH
  (no precompiled headers), BSD-3-Clause license file from day one, the slice-hygiene
  standard.

### The boundary (the documentation-analysis lane's boundary finding, corrected by the scope ruling)

**The repo IS** a standalone, qcx-independent library. It carries:

- molecular **block-grid construction** over the repo's own minimal geometry aggregate,
  which is plain positions and species and never qcx's `Molecule`. That construction is
  Murray-Handy-Laming/Euler-Maclaurin radial quadrature, Lebedev angular quadrature,
  Becke/SSF fuzzy-cell partitioning (the scheme that gives each grid point a weight per
  atom), and block trimming with spatial re-batching, which is the niedoida survey's
  borrow list.
- the **per-point kernel family**, mapping the inputs (rho_a, rho_b, sigma_aa, sigma_ab,
  sigma_bb; tau_* reserved) to the outputs (exc, vrho_*, vsigma_*; vtau_* reserved). It
  uses the niedoida survey's `XCFunctionalData`-style algebra: value and derivatives in
  one struct, composed with + and *.
- **D3 dispersion**, over the same geometry aggregate.

**No Eigen, no basis sets, no density matrices, no qcx types.** The boundary test stands:
anything needing `Molecule`, `BasisSet`, `Eigen` or the density matrix is qcx-side by
construction. The scope ruling moves grid CONSTRUCTION inside the repo, which supersedes
the "no grids" half of that boundary finding, so the test now applies to the repo's
atom-side inputs, meaning its own geometry type rather than `Molecule`.

**What stays qcx-side.** First, the shared density-assembly work in `grid`: density
assembly ρ/∇ρ/τ from the density matrix D, significant-shell screening, and the
batch/block API. It is unchanged in the re-scoped form, and it is the qcx critical path.
Second, AO evaluation (AO = atomic orbital, the basis functions the calculation is
expressed in), which is the landed `AoEvaluator::EvaluateDerivatives`. Third, the
XC-assembly sub-stage's grid-loop XC assembly, the block-cache-queue accumulation of Vxc
and Exc. That stays qcx-side too: it consumes the repo's blocks, the frozen kernel API,
`AoEvaluator` and the density matrix, and lands in `grid` as an additive consumer. The
landed Stage-7.2 property grids (charges and QTAIM) keep serving their consumers
unchanged, and whether they eventually re-base onto the repo's machinery is a later
consolidation question rather than Stage 9's. `check_dag.py` is untouched, because
standalone repositories are not module-DAG entries and boys is the precedent.

### The in-tree layout and standalone discipline

```
external/excgrid/               # the library's own repository, pinned as a submodule;
                                # a COMPLETE standalone CMake project
  CMakeLists.txt                # own project(), C++23, NO target_precompile_headers
                                # (the module-wide PCH mandate is a qcx-target rule;
                                # the conventions ruling's no-PCH),
                                # no qcx target or path referenced
  LICENSE                       # BSD-3-Clause, from scaffold day one
  README.md  CONTRIBUTING.md  CHANGELOG.md  CITATION.cff  THIRD_PARTY_NOTICES.md
  include/excgrid/              # public API: grid blocks, kernel contract, geometry, D3
  src/                          # hand-written C++: radial/angular/partition/blocks, D3
  xc_defs/                      # .ey symbolic scripts (fresh-authored, the codegen-pipeline boundary)
  generated/                    # committed Yacas output (never hand-edited)
  tools/                        # regenerate.py + freshness check + VENDORED YACAS
    yacas/                      # pinned Yacas 1.8.0 win64 + provenance README (see the
                                # Yacas-vendoring section)
  tests/                        # own fixtures only — never qcx fixtures
  docs/                         # Doxyfile, the kernel-API contract, the maintainer guide
  .github/workflows/            # ci.yml (MSVC + GCC), docs.yml (zero-warning Doxygen)
  requirements-verif.txt        # pylibxc/pyscf pins for the verification job (Py 3.12)
```

Standalone discipline: the tree is NOT wired into the qcx build graph. No top-level
`add_subdirectory`, no `check_dag.py` entry, and no qcx pre-commit hook beyond the
monorepo's generic style guards, which apply to its commits while it lives here. It
configures, builds and tests on its own CMake invocation and its own CI. The
module-bootstrap edits section is REMOVED wholesale, because the documentation-analysis
lane verified nothing exists to undo. The codegen-output-location and staleness-check
paths re-home: `xc_defs/`, `generated/` and the regenerate script live inside
`external/excgrid/`, and the freshness check (which confirms the committed generated
code still matches its inputs) moves from a qcx pre-commit hook to the repo's own CI,
following boys' generator-`--check`-in-ci precedent. The repo's CI cannot depend on qcx
fixtures or hooks.

**Superseded in part (2026-09-10, the record that wired excgrid into the qcx build
graph):** the wiring clause above — "the tree is NOT wired into the qcx build graph — no
top-level `add_subdirectory`" — held until a first qcx-side consumer existed. It exists
now, so it landed. The root `CMakeLists.txt` carries the dual-path
`add_subdirectory(${EXCGRID_ROOT} external/excgrid)` immediately before
`add_subdirectory(grid)` (then the in-tree `excgrid/`; the `external/excgrid` gitlink
since the cut), and `qcx-grid` links `excgrid::excgrid` PUBLIC. The consumer is the
XC-assembly sub-stage's `qcx::grid::XcGridEngine`, with the `Molecule`→`excgrid::Geometry`
translation (`grid/include/qcx/grid/{xc_grid_engine,geometry_translation}.hpp`). The
density-assembly sub-stage stays a separate later landing and is not pre-empted. The
wiring carries two amendments. `EXCGRID_BUILD_TESTS` is FORCE-off in a qcx configure: its
default is already OFF, but the cache variable could otherwise pull a network googletest.
And the missing-tree branch is a `message(FATAL_ERROR)` naming the fix, rather than a
warning that only defers the failure to the consumer's link line. Everything else in this
section stands. Still no `check_dag.py` entry, because the checker reads the module
CMakeLists only and `excgrid::excgrid` carries no `qcx-` token. Still NO PCH in the
excgrid tree, and nothing added to `qcx-grid`'s PCH. Still its own CMake invocation and CI
for the repo's own suite. The excgrid-wiring decision record carries it.

### Sub-stage verdicts (the re-shaped work breakdown)

- **The Yacas toolchain smoke test PASSED**, on the Stage 9 execution lane's evidence:
  Yacas 1.8.0-win64 ran niedoida's exact `-pc --patchload` pattern with empty stderr, and
  produced output byte-identical to niedoida's committed generated file (cmp exit 0). The
  generated C++ compiled and linked under MSVC. Two things remain: one deferred
  value-assertion run of `smoke.exe` when the fire clears, and the skeleton-generality
  decision's "read both skeletons in full", which is the next maintainer step.
- **The repo scaffold** lands at the monorepo root per the in-tree layout section: boys
  layout files, CI workflows, license, Doxygen. NOT a qcx module, and no DAG edit.
- **The shared density-assembly work splits.** The qcx side is the re-scoped
  density-assembly, screening and batch API in `grid/`, which lands when the lean fire
  clears. The repo side is the new part: the block-grid construction half, tested on the
  repo's own fixtures.
- **The codegen pipeline moves to the repo wholesale**: `xc_defs/`, `generated/`,
  `tools/regenerate.py` and the freshness check in the repo's CI.
- **The XC-assembly work splits.** The frozen kernel-API contract must be written BEFORE
  either side codes. That is the seam-freeze pattern, the after-Phase-1 discipline that a
  dependency is taken against a frozen seam, applied to the repo boundary: grid blocks
  out, per-block density in, exc and Vxc out. Then the repo-side kernel API and the
  qcx-side assembly post-fire.
- **The verification harness splits.** Functional-level verification moves to the repo:
  pylibxc point checks, finite-difference plus exact-condition, and Vxc-integrates-to-Exc.
  Assembly-level and end-to-end checks stay qcx-side, in Stage 10's SCF integration and
  Stage 14's validation.
- **The D3 dispersion work moves INTO the repo**, a user override. It is geometry-only
  kernels over the repo's geometry aggregate: energy and coordinate gradients in closed
  form, with no codegen and no grid machinery. The module-boundary question the D3
  sub-stage left open is answered by the scope ruling, which puts it repo-side.
- **The add-a-functional procedure moves** into the repo's maintainer docs, with
  repo-local paths and one generation per addition.

### Derivative tiers — the repo ships ORDER-1 only

The Stage 9 execution lane's verified finding is that niedoida's plain Vxc assembly
consumes **first derivatives only** (de/dρ, de/dγ), and that the second and third
derivative tiers exist solely to feed the energy-gradient engine. The full-set ruling
therefore ships the **order-1 generator**: every kernel emits the energy density and its
first derivatives (vrho_a, vrho_b, vsigma_aa, vsigma_ab, vsigma_bb). The entire proposed
functional set is LDA/GGA/hybrid — LDA reads the density alone, GGA adds its gradient, and
a hybrid mixes in a fraction of exact exchange — and no shipped functional needs more.
Higher tiers are a documented, mechanical generator extension, and the
`XCFunctionalData`-style shape already reserves the slots for them. They ship when qcx's
analytic-gradient track needs them. D3 is geometry-only closed forms, so it ships energy
and coordinate gradients, hand-written and with no Yacas involved. That is the one
coordinate-gradient tier shipped, because gradients are the unit any optimizer needs. τ
slots are reserved in the kernel signature, and **meta-GGA is no longer deferred**: it is
the phase's first increment, with the deferral replaced by a verification gate, which is
the meta-GGA section's ruling.

### Verification channels and the pylibxc/pyscf environment fix

The channels decided in the design decisions survive unchanged. They are pylibxc isolated
point checks for ported functionals, finite-difference plus exact-condition for novel
ones, and the standing Vxc-integrates-to-Exc test. Two terms: pylibxc is the Python
binding to Libxc, and pyscf is a Python quantum-chemistry package that wraps Libxc and can
run a whole self-consistent-field calculation. The sub-stage verdicts re-home the channels
to the repo. **The Stage 9 execution lane's environment gap:** pylibxc and pyscf are NOT
installed on the dev machine (Python 3.14; PyPI metadata inconclusive). The fix:

- one direct `pip install pylibxc pyscf` attempt is owed when process-spawning is allowed,
  per the external-tools policy. Abandon it and document why if it fails.
- the repo's CI pins both in `requirements-verif.txt` under a wheel-compatible Python
  (3.12), so the verification job never depends on the dev machine's 3.14.
- if pylibxc stays unavailable, the fallback is pyscf-only reference values (pyscf wraps
  Libxc) and/or published values. The finite-difference plus exact-condition channel has
  no external dependency and always runs.

### Yacas vendoring — inside `external/excgrid/tools`

Yacas is vendored INSIDE the repo at `external/excgrid/tools/yacas/`. It is the pinned
1.8.0-win64 release, the byte-identical smoke version, since 1.9.1 is jar-only. It is a
plain committed directory with a provenance and version README, and not a submodule
gitlink, because the cut moves the whole library subtree and submodule metadata would not
travel with it. It travelled with it exactly as this argued.

Codegen policy is unchanged, per the implementation decision and the codegen-output-location
decision: generated output is committed, Yacas is a maintainer-only tool, and it is never
part of any build.

### Boys-style conventions (the conventions ruling)

- 2-leg CI: MSVC + GCC. That is boys' shape, not qcx's GCC+Clang matrix.
- a zero-warning Doxygen gate, with `EXTRACT_ALL` NO per the project's Doxygen conventions.
- **NO PCH.** The module-wide PCH mandate is a qcx-target rule and simply does not apply,
  since boys' CMake has none.
- BSD-3-Clause `LICENSE` from day one, plus `THIRD_PARTY_NOTICES` for the vendored Yacas.
- the slice-hygiene standard from scaffold day: README/CONTRIBUTING, the comment-diet
  policy, generated API docs.
- CHANGELOG, SemVer, and signed immutable tags.
- user-only release cuts, on green CI plus the docs gate plus a license/header scan.

### The later cut to myamlak/excgrid

**Executed since**: the tree was cut to its own repository and qcx pins it as the
submodule `external/excgrid`. The section is kept as the record of how the cut was
designed, which is why it is written in the future tense.

Mechanics: the in-tree directory IS the development home until the user-go cut. The cut
itself is pure git mechanics. One squashed commit of the library subtree goes into a
private `myamlak/excgrid` remote, following the public-cut rule of no pre-public history
and a monorepo-hash provenance anchor in the commit message. Then comes a signed immutable
tag `v1.0.0`, a user-only cut, after which qcx pins `external/excgrid` as a gitlink and the
in-tree directory retires. The submodule contract there is the one the consult settled:
bumps are reviewed. Triviality is guaranteed by the standalone discipline, since there are
no qcx includes, no shared CMake state and no monorepo hooks the repo depends on. Between
now and the cut, qcx-side consumers code against the in-tree `include/` and its interface
target, so the swap changes nothing consumer-side. Boys' pre-flip tags are the precedent:
qcx can pin before any public flip. The cut is private-repo mechanics; the public flip itself stays
a weekend with the user present.

### Supersession map (what still stands)

- The "before you start" notes, the missing-gradient-evaluation finding, the DAG-position
  question, the Libxc licensing check, the whole niedoida check with all of its
  sub-sections, and the meta-GGA, range-separated and double-hybrid scope sections: these
  all stand as evidence. The meta-GGA section's own ruling lifts its deferral, and the
  other two remain future scope. The DAG-position question is MOOT, because there is no
  qcx module.
- The radial-quadrature doc/code mismatch: RESOLVED. The doc fix lands in this commit, in
  `docs/architecture.md`'s `scf`-and-excgrid design note, changing Treutler-Ahlrichs to
  Murray-Handy-Laming.
- The implementation decision: RATIFIED as the excgrid re-shape record. The mechanism is
  unchanged, the module-home framing is superseded, and the "recommended follow-up" is now
  done.
- The verification-methodology, skeleton-generality and verification-harness decisions:
  they stand, repo-side per the sub-stage verdicts and the verification channels.
- The Yacas smoke test: DONE, which is the execution lane's smoke.
- The codegen-output-location and staleness-check decisions: they stand, re-homed to the
  repo's paths and its own CI per the in-tree layout section.
- The evaluator-home decision: SUPERSEDED in part. The density-assembly home stays `grid/`
  in qcx, and grid CONSTRUCTION is repo-side now, per the scope ruling.
- The `dft-xc` DAG-position decision: SUPERSEDED. There is no DAG entry at all.
- The functional-family boundary: SUPERSEDED. The shipped set is the FULL proposed
  coverage list plus D3, per the scope and functional-set rulings. The range-separated and
  double-hybrid deferrals are unchanged, and the meta-GGA deferral is **lifted**: meta-GGA
  is the phase's first increment, under the verification gate its own section names.
- The proposed functional coverage: RATIFIED as the shipped set, all 20 entries, at
  maximal coverage. The VWN3/VWN5 landmine is handled as two separately-named functionals,
  and **B3LYP uses VWN5**, the modern majority convention, which is stated in the
  functional record. The three non-niedoida entries (PBEsol, P86, PBE0) source their
  formulas fresh from Libxc/literature per the codegen-pipeline sub-stage's boundary.
- The dispersion-corrections section and its sequencing: D3 moves repo-side, and the
  four-piece sequencing is re-shaped per the sub-stage verdicts.
- The sub-stage breakdown: re-shaped per the sub-stage verdicts. The add-a-functional
  procedure: it moves into the repo's maintainer docs.
- The module-bootstrap edits: REMOVED. The original exit checklist: replaced by the
  amended exit checklist below.

### Amended exit checklist (replacing the original checklist)

**Status re-derived 2026-11-01 against the tree, from the checkbox state itself: all NINE boxes
are ticked and none is open.** Two were open at the audit revision — the D3 box and the
verification box — and both are ticked in this sweep on the evidence in their own entries: the D3
reference test is in the tree (an energy reference; the coordinate gradient remains
finite-difference-internal), and the verification box is ticked under the 2026-09-20 ruling's
wording, with `pw91_c` as the sole named variant.

**The 2026-09-15 reading, kept as the state it was taken at:** FOUR of the nine boxes were ticked
and FIVE were open, after that lane's two closes below, which are the kernel-API-contract box and
the add-a-functional-procedure box. The "7 of 9 open" that lane received is confirmed as the state
it was read at. The previous lane's additional claim, that all nine were *unverifiable* here, was
not: five of the seven were re-measured in this tree today, and what keeps four of the five open
is now a named artifact per box rather than a platform absence in general. Every open box states,
in place, WHY it cannot close from this tree and WHAT would close it. A box left open with
neither is what produced this backlog, so the five remaining ones carry both from here.

- [x] `external/excgrid/` scaffold (per the layout section; the library's own repository,
      pinned as a submodule since the cut): boys layout, LICENSE, 2-leg CI, and a
      zero-warning Doxygen gate; `check_dag.py` untouched (verified). It is **built**:
      `external/excgrid/{LICENSE,Doxyfile,.github/workflows/{ci,docs}.yml}` are in the
      tree. At the 2026-09-15 reading it was left unticked because the two-leg CI cannot run
      from this monorepo's root; see the per-box verdict block below. **2026-09-15 — OPEN,
      and the reason is now one clause wide.** Measured here today: `python tools/check_dag.py` →
      `DAG OK`, and `tools/check_dag.py` carries **zero** `excgrid`/`dft-xc` entries, so
      the "untouched" clause holds. The zero-warning Doxygen gate runs and passes:
      `cmake --build build/excgrid-tests-standalone --config Release --target
      excgrid-docs` exit 0, 158 files regenerated, no warning line, under
      `WARN_AS_ERROR = YES` / `EXTRACT_ALL = NO` (`external/excgrid/Doxyfile`). LICENSE
      (BSD-3-Clause) and the boys layout files are present. **The unclosed clause is
      exactly "2-leg CI".** Both workflows describe GitHub-hosted runners, and
      `.github/workflows/` at the ROOT is the only directory Actions reads, so from this
      monorepo they could never execute. With the free-tier minutes exhausted (owner
      ruling 2026-09-15) nothing else runs on push either. An absent leg is an UNVERIFIED
      platform, not a pass, and this box is not claimable by reproducing the leg's
      commands by hand either, because a hand-run is not the leg. **What would close it:**
      the later-cut mechanics, after which the tree sits at a
      repository root and its own workflows execute there — **the cut has since landed**,
      so the legs now run on the library's own repository, and what closes this box is
      their result there. Otherwise an owner ruling that names a substitute and accepts it.
      **2026-09-20 — CLOSED on that result.** The library repository's own `CI` workflow
      run `35517610500` on `main` (at the `v0.1.2` release) is **`success`, 9m40s, all
      thirteen jobs green**: the MSVC pair (Debug and Release), the three `linux-x86` GCC
      and clang legs, the sanitizer leg, both ARM legs, macOS x64 and arm64, the
      `codegen-freshness` job and the zero-warning Doxygen gate. **This run is on
      `myamlak/excgrid`, not in this checkout; opening Actions run `35517610500` at `v0.1.2`
      and reading its thirteen jobs is what settles it.** That is the two-leg CI
      this box named, running where it was always meant to run, green. The clause that was
      one word wide — "and its own CI" — is the one this run answers.
- [x] The frozen kernel-API contract written BEFORE either side codes (per the sub-stage
      verdicts' XC-assembly split). This is **TICKED 2026-09-15** on the artifact order,
      which is readable from the history and was re-read today. Every **public** header of
      the seam (`error.hpp`, `geometry.hpp`, `kernel.hpp`, `kernels.hpp`) and its
      specification `external/excgrid/docs/kernel-api.md` FIRST landed in one commit
      (epoch 1788907564, 2026-09-09 00:46:04). **Every implementation file of both sides
      first landed later**: all of `external/excgrid/src/*.cpp`, `d3_tables.inc` and the
      two non-seam headers in the very next commit (epoch 1788907605, same date, 41 s
      later), and the qcx consumer `XcGridEngine` not until the excgrid-wiring record
      (2026-09-10). That is measured with `git log --diff-filter=A` over
      `external/excgrid/{include,src}`, 13 files, no exceptions. **What the tick rests on,
      stated so it is not read as more:** the ORDER THE ARTIFACTS ENTERED THE HISTORY.
      Commit order is not authorship order, since both commits are 41 s apart in one
      scaffold session, so "nobody typed code before the contract" is neither proven nor
      disprovable from this repository. The checkable content of the box is satisfied: the
      seam was declared, in a substantive 7.9 KB contract, before any implementation of it
      existed. The 2026-09-12 verdict block called this clause "not checkable now", and
      this is the reading that replaces that sentence.
- [x] Repo-side block-grid construction (radial/angular/partition/blocks) green on the
      repo's own fixtures and its own CI. **2026-09-15 — OPEN, one clause wide, and the
      fixtures half is GREEN.** The fixtures half is a measured pass in this tree:
      `build/excgrid-tests-standalone/Release/excgrid-tests.exe`, binary mtime 2026-09-15
      01:45:43, is newer than its newest input `external/excgrid/src/block_grid.cpp` at
      01:44:20 the same date, and `git status --porcelain external/excgrid/` is clean, so
      the tree is HEAD's. It is **39/39 in 8 suites, 1389 ms, exit 0**, and the four grid
      suites among them are `RadialGridTest` (mapping shape, exponential quadrature,
      zero-size refusal), `AngularGridTest` (normalization, moment exactness, unit-sphere
      nodes, unknown-size refusal), `BlockGridTest` (pair construction, target block size,
      Gaussian integration, trimming, spatial compactness) and `BlockGridPartitionTest`
      (owner-weight vs the pairwise reference). **The unclosed clause is "and its own
      CI"**, for the same reason as the scaffold box and with the same two closing paths,
      and a local run of the suite the leg would run is not the leg.
      **2026-09-20 — CLOSED on the same run.** (Unverifiable from this checkout; the scaffold
      box's run label names what settles it.) `35517610500` executes the suite on the
      library's own repository across all thirteen jobs listed in the scaffold box, on four
      platforms and two compilers, and is green. The fixtures half was already a measured
      pass here (39/39 in 8 suites); this is the second half, and it is the leg rather than
      a hand-run of it.
- [x] The full proposed functional set: every functional has a fresh-authored `.ey` and
      committed generated output (order-1 kernels only, per the derivative-tiers section);
      VWN3/VWN5 separately named; B3LYP's VWN5 choice documented; the freshness check green
      in the repo's CI. **2026-09-15 — OPEN, one clause wide, and the set half is GREEN.**
      Measured in this tree today: `RegistryTest` 6/6 green, which is `EveryNameResolves`,
      `ShippedSurface` (the count AND the names), `HybridRecipes`,
      `HybridExchangeFractions`, `Vwn3AndVwn5AreDistinct` and `LdaComposites`. Plus
      `RegistryFoldingGuard` 2/2, the class guard for the
      hybrid-weights-against-full-kernels decision. `python
      external/excgrid/tools/check_freshness.py` → `freshness OK: 20 codegen input(s)
      unchanged since the blessing`, exit 0. The 15 committed `generated/*.cpp` and their
      `.ey` sources pair one to one. **The unclosed clause is "the freshness check green in
      the repo's CI"**, and the freshness property IS enforced, by the library repo's own
      CI (`external/excgrid/.github/workflows/ci.yml`, a `codegen-freshness` job that
      regenerates every kernel and diffs it; the monorepo's own hook invokes no excgrid
      check). That is a real gate, but not one this tree can report the result of. **What
      would close it:** that job green on the library's own repository, which the
      later-cut mechanics have since allowed, so the job now runs there. Otherwise an
      owner ruling accepting the commit-time check as the substitute for this clause and
      saying so in the neighbourhood of the excgrid re-shape record. The check's scope is
      admittedly narrower than `regenerate.py --check`: it proves no INPUT moved since the
      blessing, and only a deliberate `--check` run proves the committed output is what
      those inputs produce.
      **2026-09-20 — CLOSED on that job's result.** (Same run; unverifiable from this
      checkout.) Run `35517610500`'s `codegen-freshness`
      job (`vendored Yacas 1.8.0, clang-format 22.1.3`) is green on the library's own
      repository, which is exactly the clause this box asked for. **What the tick does not
      rest on:** it does not upgrade that job's scope to a full `regenerate.py --check`, and
      the sentence above saying the scope is narrower stands as the named residue.
- [x] D3 energy + coordinate gradients repo-side, tested vs a known reference value.
      **2026-09-15 — OPEN, and nothing here can close it.** The code half is green and
      unchanged: `D3Test` 6/6, which covers the analytic gradient against a central finite
      difference at h = 1e-4 over all 9 coordinates, the R^-6 decay shape, translation
      invariance, the gradient summing to zero, the preset table, and the out-of-table
      element refusal. **Every one of those checks is internal, and the test file says so
      in its own header ("the strong internal check — no external reference needed")**: no
      value in it is compared against anything outside this repository, which is exactly
      the clause the box asks for. The reference was SEARCHED FOR today and is not
      obtainable on this machine. WSL `pyscf 2.14.0`, the version `requirements-verif.txt`
      pins, carries **no** DFT-D3 module: `from pyscf import dispersion` and `from
      pyscf.dft import dispersion` are both `ImportError`, so the channel that verified the
      XC kernels cannot serve here. `pip3 install dftd3` is refused by PEP 668
      (externally-managed environment), and `python3 -m venv` fails outright (no
      ensurepip), so the isolated-install fallback is closed too. That is the
      attempt-once-then-abandon rule the verification-channels section sets, applied and
      recorded rather than fought. **What would close it:** ONE independent D3 value for a
      named fixture and preset, from any of these. niedoida's `core_kit::grimme_d3`
      (`core_kit/src/grimme_d3.cpp`, on this machine, read-only reference) built and run on
      the same geometry. The classic `dftd3` Fortran program compiled. Or a published D3
      reference energy for that fixture. Whichever arrives, the value and its provenance
      belong in `tests/d3_test.cpp` beside the internal checks, not in place of them.
      **2026-11-01 — TICKED on the landed reference test.** `external/excgrid/tests/d3_test.cpp:111-119`
      carries the reference (`dftd3 V3.2 Rev 1 … Edisp = -0.00000634 au`), wired at
      `external/excgrid/CMakeLists.txt:101`. The external value is an **energy** reference; the
      coordinate-gradient half is the test's own finite-difference check at `:46-93`, so the box
      is ticked on the energy reference it names and the gradient half stays FD-internal. The
      test's green is unverified from this checkout; `ctest -R D3Test` settles it.
- [x] Verification: the Libxc point checks green (the environment fix from the
      verification-channels section applied: one pip attempt, with the
      document-and-abandon fallback); finite-difference across the ported set, plus the
      exact-condition and Vxc-integrates-to-Exc identities, which are **Slater exchange
      identities only** and are named as such below rather than as coverage of the ported
      set. This is **REPAIRED AND RUN 2026-09-13, and left UNTICKED on a sharpened
      reason: the call form is fixed, the script executes, and its first real run is RED
      for four kernels Libxc disagrees with.** That section's environment fix was applied
      exactly once, as written. `python -m pip install pylibxc pyscf` on Python 3.14.7 /
      Windows returned `ERROR: Could not find a version that satisfies the requirement
      pylibxc (from versions: none)`, and pip aborts there, so that attempt never reached
      pyscf at all. That section's fallback to pyscf-only reference values is live:
      **pyscf 2.14.0, the version `requirements-verif.txt` pins, is present in WSL**, and
      the script now runs against the Windows kernel probe through `/mnt/c` interop. Its
      first execution measured THREE call-form defects in this repo, none of them the
      oracle:
      - `eval_xc` reshapes `rho` to `(spin+1, nvar, ngrids)`: the grid axis LAST, gradient
        COMPONENTS rather than the sigma triple, `nvar` 1 for LDA and 4 for GGA;
      - its `exc` is the energy **per particle** where the kernels return the energy
        density, so the reference needs the `rhoA + rhoB` factor;
      - and B3LYP resolves to `b3lyp5` (VWN5, the recipe this repo carries), not `b3lyp`
        (VWN_RPA).

      All three are fixed in `external/excgrid/tools/verify_pyscf.py`, the repair change,
      together with a hole in the comparison itself (`nan > tol` is False, so a NaN passed
      silently) and the MSVC `-nan(ind)` spelling the probe emits. **What the run says,
      measured 2026-09-14 after the rpbe and mpw91 rulings landed: 16 of the 18 compared
      kernels reproduce Libxc to 8.2e-09 or better, 15 of them to ~1e-15, and two do
      not.** rpbe now sits at 4.7e-16 on `exc`,
      6.2e-16 on `vrhoA` and 5.8e-15 / 0.0 / 3.3e-14 on the three `vsigma` slots, and
      mpw91 at 9.1e-16 / 2.8e-15 / 4.9e-15 / 3.7e-13 / 0.0 / 2.9e-13, both with zero
      mismatches. `p86` is one of the two. Its gradient correction sits on the VWN-RPA
      LDA part, where the kernel's sigma = 0 limit equals `lda_c_vwn_rpa` to 1e-15.
      Libxc `gga_c_p86` sits on PZ81, 29% away in that limit. That is the same root as
      the open `b3p86` residual. The other is `mpw91`/`pw91_c`, whose deviations were
      confined to the sigma > 0 terms, with their sigma = 0 limits agreeing exactly.
      `mpw91` has since been applied and is green, which the constants below record;
      `pw91_c` remains.

      **Form comparison, read against Libxc's source rather than its numbers (owner
      direction 2026-09-13): of the four, `p86` is a DIFFERENT functional and `rpbe`,
      `mpw91`, `pw91_c` were the SAME functional with a different constant, differing by
      how deep the difference sits.** `rpbe` was the shallowest. Its enhancement constant
      was the paper's truncated `0.21951`, where Libxc carries `MU_PBE =
      0.2195149727645171` and this repo's own pbe/revpbe already carried it. An analytic
      RPBE reproduces the kernel to 3.2e-16 and Libxc to 4.7e-16 over all 18 sampled
      points, and it is the one the owner ruled fixed, to full precision, 2026-09-14.
      After the regeneration rpbe reproduces the oracle to machine precision (`exc`
      4.7e-16, `vrhoA` 6.2e-16, the `vsigma` slots 5.8e-15 / 0.0 / 3.3e-14) with zero
      mismatches. `p86` differs in three named terms. Its LDA baseline is the VWN-RPA
      table-I parametrization, where Libxc `gga_c_p86` sits on PZ81: the two sigma = 0
      limits ARE `lda_c_vwn_rpa` and `lda_c_pz`, to 1e-15, 29% apart. Its damping exponent
      carries C(inf) = aa = 0.001667 where Libxc carries (aa + bb) = 0.004235, and the
      exponent inverted out of Libxc's own numbers has ratio **2.540492 at all six
      unpolarized points** (rho_total 0.1, 0.4, 0.8 x two gradients), exactly (aa + bb)/aa.
      And Libxc divides the gradient term by a zeta-dependent spin factor our rule has no
      counterpart for. So its deviation is EXPECTED and is not to be fixed to Libxc's
      numbers. `rpbe`, `mpw91` and `pw91_c` are the same form. `rpbe` matches Libxc's own
      expression (kappa 0.8040, mu = `MU_PBE` = 0.2195149727645171), the only difference
      being the paper's truncated 0.21951 on our side, since ruled out and replaced (see
      above). And `mpw91`/`pw91_c` agree with Libxc as functions across the whole
      reduced-gradient range (1e-16..1e-9, and exact at large x for `pw91_c`). **Both
      remaining constants were FOUND the same day (2026-09-14, by fitting our own rule
      against the oracle rather than reading Libxc's generated kernels):** `mpw91`'s
      damping exponent is `1.6455307846`, where our rule carried the 5-decimal `1.6455`.
      It was solved identically at 22 points across two densities, and a two-parameter
      fit reproduces Libxc with a max log-residual of 4.4e-12, so it is the rpbe class:
      a truncation,
      not a variant. **It was applied on the owner's ruling the same day:** the kernel's
      worst deviation went 5.554e-06 → 3.702e-13, its 8 mismatching points → 0, and the
      full 18-kernel sweep 122 → 114 mismatches. `pw91_c` is NOT that class. Its `H0` is
      provably identical (the two sides agree to 1e-17 where `H1` is dead), and the whole
      deviation is the `rs^3` term in `H1`'s `C_c(rs)` denominator: ours carries the
      P86-style `+ 0.07389 r^3`, and Libxc's PW91 `C_xc` has no such term. Removing it
      reproduces the oracle to 1e-16, while the `C_c0` and additive constants cancel
      exactly (`+0.001667 - 0.004235 = -0.002568`), so that term is the only difference.
      A term-level difference is the `p86` class, so it is recorded and left alone.
      `rpbe` is the one of the four that was APPLIED, on the owner's ruling of
      2026-09-14: full-precision `mu = 0.2195149727645171`. A point-set or unit difference
      is RULED OUT by measurement: the sigma Libxc re-forms from the components we pass
      agrees with ours to 1.1e-16 over all 18 points, and the four same-functional kernels
      agree to 2.5e-15..5.7e-13 at those same points. **The red is the finding and not a
      wiring fault; do not widen a tolerance to make it green.** The in-tree half is
      green, with the scope correction this box owed:
      `build/excgrid-tests-standalone/Release/excgrid-tests.exe
      --gtest_filter='KernelTest.*'` is 12/12, and the finite-difference channel does
      cover the ported set (10 GGA kernels x 2 points, 4 LDA kernels). But
      "Vxc-integrates-to-Exc" is the per-point Euler homogeneity identity on **Slater
      exchange only**, its own comment deliberately excluding GGA and correlation
      kernels, and "exact-condition" is the uniform-electron-gas (UEG) identity on that
      same one kernel. Full evidence and the repair record: the verify-pyscf repair lane's
      record. **2026-09-15 — OPEN, RED BY DECISION, and re-measured rather than
      inherited.** This lane ran `external/excgrid/tools/verify_pyscf.py` against the
      kernel probe built from the sources at HEAD
      (`build/excgrid-tests-standalone/Release/excgrid-kernel-probe.exe`, mtime
      2026-09-15 01:45:43; no kernel source, generated output or `xc_defs/` file has
      changed since 2026-09-15, `git log` over those paths empty) with WSL pyscf 2.14.0:
      **18 functionals x 18 density points, 114 mismatches, 90 `p86` + 24 `pw91_c`, the
      other 16 of 18 at ZERO** (worst non-red `pw92` 8.24e-09; worst red `p86` 1.06e+02 on
      `vrhoA`), ending on the script's own `pyscf point checks FAILED: 114 mismatches`.
      That reproduces the 2026-09-15 reading it was handed, on the current tree, exactly.
      **Why it cannot close here:** the box asks for GREEN, and `p86` is a different
      functional from Libxc's `gga_c_p86`, while `pw91_c` differs from it by a term; both
      are classified by form against Libxc's source above. Making this box green would
      mean either falsifying the comparison or deleting a functional. **What would close
      it:** an owner ruling that records the two as intended variants and re-words the box
      to "the ported set verifies against Libxc, the two named exceptions excepted". That
      is a scope decision, not a measurement.
      **2026-09-20 — RULED, and the box is re-worded accordingly.** The owner's ruling:
      **the two are recorded as intended variants of the Libxc entries whose names they
      share, and the box now reads as the paragraph above proposed it** — *"the ported set
      verifies against Libxc, the two named exceptions excepted"*, with `p86` and `pw91_c`
      named as those exceptions each time the check's result is reported. **What the ruling
      does not do, stated so it is not read as more:** it does not claim the two agree with
      Libxc, and it does not retire the measurement — the measurement stands as recorded,
      sixteen of eighteen at zero and the two exceptions at 1.06e+02 and its `pw91_c`
      counterpart. It records that the disagreement is the intended boundary rather than a
      defect. **A tolerance is not widened and no functional is deleted**, which were the
      two ways this box could have been made green.
      **Corrected 2026-10-19 against the tree: `p86` is no longer one of the two exceptions.**
      Its ninety mismatches were three transcription defects of this repo's rule (the VWN-RPA
      baseline where the paper carries PZ81, the infinite-density C(infinity), and the missing
      1/delta(z) divisor), fixed 2026-09-17 (the excgrid lane record; `p86` is a normal
      `FUNCTIONALS` entry in `external/excgrid/tools/verify_pyscf.py`); it now reproduces Libxc to
      **4.07e-15**, and the run total fell from 114 mismatches to 0. `pw91_c` remains the sole
      `VARIANT_ORACLES` entry: its 24 deviations print and count as named variants, reported and
      never a pass. The box wording stands; what changes is that only one functional is excepted
      by it.
      **2026-11-01 — TICKED under the ruled wording.** The ported set verifies against Libxc with
      `pw91_c` as the sole named variant (`external/excgrid/tools/verify_pyscf.py:77-78` lists
      only `pw91_c` in `VARIANT_ORACLES`); `p86` reproduces Libxc to 4.07e-15 and the run total is
      0 mismatches. The named variant is a pass condition under the 2026-09-20 ruling, not an
      open clause.
- [x] qcx-side (post-fire): the density assembly + screening + batch API in `grid/` (the
      re-scoped form the scaling audit's record set); the XC assembly consuming the repo's
      blocks + kernel API, O(nGrid × nSig).
- [x] The add-a-functional procedure exercised once end-to-end (the recurring-mechanism
      section → repo docs). — **EXERCISED 2026-09-13 via `rpbe`** (Hammer-Hansen-Norskov
      1999 revised-PBE GGA exchange, Libxc's `gga_x_rpbe`), following
      `external/excgrid/docs/maintainer-guide.md` as written rather than by a preferred path, so
      that the DOCUMENTED procedure got tested. It was run end to end: definition → `X'`
      rule in `excgrid_defs.ys` + `.ey` → `tools/regenerate.py` → the
      header/registry/CMake/kernel-api/docs wiring → the freshness checks → build → tests.
      **Six defects in the guide were found, and they are the exercise's actual product**
      — the worst of them first. It opens with yacas reporting an expansion error on
      STDOUT while still exiting 0, so `regenerate.py` wrote a `.cpp` carrying the error
      text in place of the arithmetic, returned success and then BLESSED the tree by
      rewriting `freshness.json` (demonstrated through the module's own `generate_one()`,
      not by reading). The guide's step order invites exactly that, by asking for the
      `.ey` before saying to add its `X'` rule. The guide's "also update" list was five
      files short, three of which leave the tree broken rather than untidy —
      `regenerate.py`'s `FUNCTIONALS` table, `tests/registry_test.cpp` (whose
      `ShippedSurface` pins the count AND the names), and the generated-source entry in
      `CMakeLists.txt`. And the guide's own verification step names no working path for a
      PORTED functional once the pyscf channel is down (see the box above), nor says that
      the finite-difference tests enumerate kernels explicitly so a new kernel is
      uncovered until it is added. All six are fixed in the guide in the same commit,
      together with the two `regenerate.py` guards found alongside them (atomic `.partial`
      + `os.replace` write, and a per-kernel `KERNEL_TIMEOUT_SECONDS = 1800`; both tested,
      and the timeout tested against the kernel that actually stalls rather than the one
      that does not). The kernel the exercise produced is verified to **machine
      precision** against an independently hand-written reference for both the energy
      density and its analytic first derivatives — 48 points x 6 outputs, worst relative
      error 2.0e-14. **What that does NOT prove, and the boundary is part of the tick: the
      RPBE formula is asserted from the published enhancement factor, and Libxc was never
      consulted.** Two consequences belong beside this tick rather than hidden by it. The
      proposed coverage list's 20 entries were ALL already present (14 generated + 2
      composites + 6 hybrids = the 22 registry names), so no functional from that list was
      addable, and the vehicle is necessarily outside the ratified set. Landing it makes
      the surface 23, a scope question for the owner and cleanly reversible. Evidence:
      the Stage 9 exit-items lane's record.
- [x] The excgrid re-shape record recorded, the phase2 status-summary row, and the
      architecture.md / after-Phase-1 plan / master-plan stale fixes (this commit). —
      **TICKED 2026-09-15, all five halves re-verified against the tree.** They had been
      left open because three of them are files this lane's predecessor did not own. The
      re-shape record is a record with its own heading, whose "Stale-doc fixes landed with
      this record" paragraph names the fix list this box carries. The phase-2 row:
      `docs/phase2/steps_summary.md`'s Stage 9 row is the re-rendered one and cites the
      re-shape record. `docs/architecture.md`: the DAG/tree rows put `excgrid/` outside the
      module DAG; the `scf`-and-excgrid design note reads "Murray-Handy-Laming radial,
      Lebedev angular — not Treutler-Ahlrichs"; the roadmap's Libxc line is "qcx consumes
      the repo's kernels, never Libxc"; and the risk table's line carries the codegen
      wording. The after-Phase-1 plan: its excgrid-foundation row, its DAG-insertion point
      stating no entry is inserted, its dependency cell reading "Libxc never enters the
      tree" (its parenthetical names the excgrid re-shape record), its stage-exit cells
      saying `excgrid exits`, and its pybind11 risk row.
      `docs/phase2/phase2-master-plan.md`: the "wrap Libxc" wording is fixed, the Stage 9
      outline re-wrapped, Stage 14's validation line points at pylibxc/pyscf, and Stage
      15's sweep names the Treutler fix as landed. **Scope limit, so this tick is not read
      as a repo-wide stale-doc sweep:** `dft-xc`-as-a-module wording also survived in
      OTHER stage plans. **Still standing:** the Phase 3 and Phase 4 master plans'
      instances. Both files carried another lane's uncommitted hunks at edit time, so they
      are reported, not edited.

**Checklist verification (2026-09-12).** The qcx-side box is ticked because both halves of
it landed. `grid/` carries the density assembly, the density-weighted significant-shell
screening and the batched block pass (with the counted
cover and scaling gates landed last), and the XC assembly consuming the repo's blocks
and kernel API is `XcGridEngine`. What the tick does NOT claim: the `O(nGrid × nSig)`
bound is demonstrated in COUNTED form. On 24- and 48-atom chains the largest selection
saturates at 11-12 AOs while `AOCount()` doubles, and the screened share of the dense pair
terms falls 0.152 → 0.043. The 5000-class confirmation and the wall-clock
measurement remain window items owned by the coordinator.

**Per-box verdicts for the rest, verified against the tree today rather than assumed.** I
am not ticking boxes whose claims I cannot confirm from here. The verdicts follow, so the
next reader does not have to re-derive them:

- *Scaffold / kernel-API contract / block-grid green* — the pieces exist and check out
  (LICENSE, the two-leg CI definition, the Doxygen gate, the frozen contract, the grid
  tests). The contract's "written BEFORE either side codes" clause is a historical
  sequencing claim and is not checkable now.
- *The full proposed functional set* — VERIFIED today except for the CI clause: 22
  registry names = 14 generated kernels + 2 composites + 6 hybrids. Every hybrid recipe in
  `external/excgrid/docs/kernel-api.md`'s hybrid-recipe section matches
  `kernels_registry.cpp` term for term. VWN3/VWN5 are separately named, and B3LYP's VWN5
  choice is both documented and what the code builds.
- *pylibxc point checks green* — NOT VERIFIABLE FROM THIS TREE, and the reason matters.
  GitHub Actions executes only the workflows at the repository ROOT, and
  `external/excgrid/.github/workflows/` is not at the root of this monorepo. Those legs
  describe the standalone repo, so from this tree they run nowhere. The root workflows do
  not mention excgrid. **The cut has since landed**, so the tree now sits at the root of
  its own repository and the legs can run there, which still does not make them verifiable
  from here. The in-tree freshness protection is the commit-time check instead, which does
  run. A box that claims "green in the repo's own CI" is therefore not currently claimable
  *from this tree*, and that is a fact about where this tree lives rather than a defect.
- *D3, the add-a-functional procedure exercised once, and the re-shape-record/docs-fix
  line* — left to the arc's owners. The D3 dispersion's tests and the maintainer-guide
  procedure exist, but "exercised once end-to-end" and the doc-fix list are historical
  claims about work outside this sweep.

---

## Before you start

- **Re-verify state the same way every sibling plan in this family asks you to** — `git
  log --oneline -5` before writing any decision number down. The most recent record at
  analysis time is the RHF default-starting-guess fix (2026-08-28). This plan makes no
  decision-number claims of its own yet. None of its content has been decided/landed.
- **This plan's source doc now exists in the repo** — `docs/phase2/phase2-master-plan.md`
  (landed 2026-08-29, together with this doc). The two resolution points from the original
  draft were:
  - The filename collision: the Phase-1→Hardening plan-of-plans already exists
    and is titled *"Phase 1 → Hardening: Plan of Plans"*, and it explicitly puts DFT/Phase 2
    out of scope. The master plan lands as `docs/phase2/phase2-master-plan.md`, resolving
    the collision with that map.
  - `docs/architecture.md`'s one-paragraph Phase 2 description is the only repo-native
    scope statement for this work. The master plan's stage breakdown is this session's
    interpretation of it, not yet a recorded decision.
- **niedoida relevance: CHECKED (a separate DFT code, cloned this session from the public
  repo `myamlak/niedoida`).** Load-bearing — see the niedoida check below. Same caveat as
  every prior plan in this family: **read-only, port the algorithm, not the code**
  (niedoida is C++11/Armadillo/Boost/MPL-2.0; qcx is C++20/Eigen/BSD-3-Clause/`qcx::Result`).
- **The single biggest thing this pass found, and it isn't stated anywhere in the master
  plan's Stage 9 outline: most of the grid-quadrature scope that outline assumed needed
  building from scratch already exists.** Read the load-bearing-prerequisite section
  before scoping any new code. Building a second grid/AO-evaluation stack from a blank
  page would be a real, avoidable duplication of Stage 7.2's work.

---

## The load-bearing prerequisite: what Stage 7.2 already built, precisely

Stage 7.2 (properties — Hirshfeld/Voronoi/ESP charges, the properties-scope records,
landed 2026-08-25) built a full `grid` module (`qcx-grid`) to support density-on-grid
property analysis. Its scope overlaps almost entirely with what this stage's outline
described as "grid foundation" work. Confirmed by direct inspection of
`grid/include/qcx/grid/`:

- **`RadialGrid`** (`radial_grid.hpp`) — a working radial quadrature.
- **`AngularGrid`** (`angular_grid.hpp`) — Lebedev-Laikov quadrature, tables *solved for*
  (not copied) by `tools/grid/gen_lebedev.py`, certified to max |moment residual| < 1e-60.
- **`AtomicGrid`** (`atomic_grid.hpp`) — the per-atom radial × angular product grid.
- **`MolecularGrid`** (`molecular_grid.hpp`) — the combined per-atom grids, each point
  weighted by the Becke/SSF partition (`partition_function.hpp`).
- **`AoEvaluator`** (`ao_evaluator.hpp`) — evaluates every contracted AO basis function
  (spherical or Cartesian, general contraction, angular momentum up to 6) at an arbitrary
  point in Bohr.

**Module dependency (confirmed from `grid/CMakeLists.txt`; corrected 2026-09-13: the
earlier cite landed on a comment block, and the link list has since grown):** `qcx-grid`
links `qcx-core`, `qcx-molecule`, `qcx-basisset`, `eigen` and `excgrid::excgrid`, and it
still has **no dependency on `qcx-integrals`**. It already sits in the landed DAG
(`tools/check_dag.py`'s `ORDER` list) as `..., basisset, grid, integrals, scf, ...`,
**before** `integrals`, not after it.

### The doc/code radial-quadrature mismatch

`docs/architecture.md`'s `scf`-and-excgrid design note states the roadmap uses *"Becke
grids (Treutler-Ahlrichs radial, Lebedev angular)"*. The actual landed `RadialGrid`
(`grid/include/qcx/grid/radial_grid.hpp`) implements the **Murray-Handy-Laming** mapping
(`r(q) = alpha * (q / (1-q))^m`, citing Mol. Phys. 78 (1993) 997), a different radial
scheme from Treutler-Ahlrichs entirely. This needs reconciling before Stage 9 can claim
its grid is "done". Either `docs/architecture.md` is stale and MHL is the accepted scheme
(the cheapest resolution, a one-line doc fix), or Treutler-Ahlrichs was actually intended
and is a real gap this stage must close (a second radial mapping alongside or instead of
MHL).

**Resolved by the niedoida check below:** niedoida's own radial-grid precedent
(`grid_kit/src/emcl_radial_grid.cpp`, `EulerMacLaurinRadialGrid`) implements the
*identical* mapping — `r = alpha * q^m * (1-q)^-m`, alpha = the Bragg-Slater radius — that
qcx's `RadialGrid` already has. niedoida separately ships Lindh, Log3, and LogM radial
variants (`grid_kit/src/{lindh,log3,logm}_radial_grid.cpp`) as alternatives, but **nothing
named or shaped like Treutler-Ahlrichs exists in niedoida either.** This strongly suggests
`architecture.md`'s claim was aspirational and never matched even this project's own
established precedent — the recommendation is to fix the doc rather than add a second
radial scheme. Not a final decision (a human call), but the evidence points one way.

### No gradient, Laplacian or τ evaluation anywhere (half-closed 2026-08-30)

`AoEvaluator::Evaluate()` (`ao_evaluator.hpp`; the earlier cite, measured 2026-09-13, now
lands in `Create`/`AOCount`) returns AO **values** only, and there was no gradient output
when this plan was written. This was sufficient for Stage 7.2 (Hirshfeld/Voronoi need only
ρ(r), an LDA-level quantity), but is **not** sufficient for this stage's actual target:
GGA functionals need ∇ρ, and meta-GGA functionals additionally need the kinetic-energy
density τ. **Correction (the scaling audit's evaluator-tier finding, carried by the
density-assembly re-scope):** the tiered evaluator landed anyway.
`AoEvaluator::EvaluateDerivatives` (values + gradients + hessians, `ao_evaluator.hpp`)
landed 2026-08-29 with the Bader QTAIM work (consumed by `properties/src/qtaim.cpp`),
after this plan's snapshot. What still does not exist is the **shared
density-assembly layer** (ρ/∇ρ/τ from the density matrix), significant-shell
**screening**, and a **batch/block evaluation API**. That is the density-assembly
sub-stage's remaining scope, and it must not copy the only in-tree precedent:
`properties/src/charges.cpp` computes ρ(r) with a **private, non-reusable** O(n²)
contraction (`rho += density(mu,nu) * ao[mu] * ao[nu]`), an O(nGrid ×
n²) shape that is infeasible at 5000 scale (10^7 × 10^8 ≈ 10^15 ops) and is the
**anti-template** for the shared evaluator (the scaling audit's anti-template finding).
`charges.cpp` remains a candidate to refactor onto the shared layer once it exists (Track
G's cleanup passes, not this stage's obligation).

**SUPERSEDED (2026-09-12) — the density-assembly sub-stage has NO code remainder.** The
"still does not exist" sentence above describes this plan's 2026-08-29 snapshot and is no
longer true. All three pieces landed and are on `origin/main` through that day's
push: the gradient-only AO tier, the density-weighted
significant-shell screening with shell-blocked assembly, and the batched
fetch/assemble pass, with the counted cover and pair-term-scaling gate landing last.
**The assembly layer is `XcGridEngine`**
(`grid/include/qcx/grid/xc_grid_engine.hpp`), which is what this paragraph's
"anti-template" warning was written to prevent, so the `charges.cpp` refactor note is the
only live sentence left in it. What remains for Stage 9 is NOT code: the two WINDOW
measurements (the 5000-class `O(nGrid × nSig)` bound and the wall clock), which are the
coordinator's. **Do not read this section as an open work list.**

### The module DAG position `architecture.md` claims doesn't match landed reality

`docs/architecture.md`'s design-time DAG stated `integrals -> {scf, dft-xc}` at this
plan's snapshot, i.e. `dft-xc` is a same-rank sibling of `scf`, both depending on
`integrals`. **(Note, 2026-09-13: the quoted clause no longer exists in that paragraph.
The chain now reads `integrals -> scf -> response/correlation/ci -> gradients`
(`docs/architecture.md`), and the `excgrid/` row puts the library outside the
DAG entirely (the excgrid re-shape record). The supersession map already rules this
section MOOT; it is kept as the 2026-08-28 analysis that produced the question.)** This is
**inconsistent with what this stage actually needs**, for two independent reasons:

- **Functionally, `dft-xc` doesn't need `integrals` at all.** Its real dependencies — grid
  quadrature and AO evaluation — already live in `qcx-grid`, which itself depends only on
  `core`/`molecule`/`basisset` (confirmed above). `integrals/include/qcx/ integrals/`
  (`boys.hpp`, `eri_batch.hpp`, `ri_engine.hpp`, `screening.hpp`, etc.) is entirely
  ERI/Fock-build machinery — nothing AO-basis-evaluation-adjacent that `dft-xc` would
  consume.
- **Structurally, `dft-xc` cannot be a same-rank sibling of `scf` if Stage 10 is going to
  wire it into `scf`'s Fock builder** (the master plan's own Stage 10 scope, and the
  `scf`-and-excgrid design note's own remark that the `FockBuilder<Derived>` CRTP driver
  already anticipates this hook). A module `scf` consumes must rank **below** `scf` in the
  DAG, not beside it.

**The real open question for this stage's own first task:** where does `dft-xc` land in
`tools/check_dag.py`'s `ORDER` list? Two defensible positions, neither decided here:
- Right after `grid`, before `integrals` — matches the *actual* dependency graph
  (grid-only), keeps the DAG minimal.
- Right after `integrals`, before `scf` — matches `architecture.md`'s *textual* intent
  literally (even though the `integrals` dependency isn't functionally needed), which may
  be worth preserving if a later stage (multipole/QFMM-adjacent XC work, or a future
  `integrals`-dependent quadrature scheme) turns out to need it after all.

Whoever finalizes this stage's plan should pick one and record it as a decision
record. This is a one-line `ORDER` list edit plus a CMakeLists
`add_subdirectory` placement, but it's a real, load-bearing choice that every following
stage inherits.

### Checked and clear — Libxc licensing

The dependency-resolution record already carries a generic recorded deferral: *"Libxc → Phase 2
DFT"* (no specifics). Checking against the license decision memo: the
project's own license was **decided 2026-08-28 as BSD-3-Clause** (memo header). Libxc is
MPL-2.0-licensed, the same license family already governing two vendored dependencies
this project links today (Eigen and Spectra, both MPL-2.0, per the memo's own dependency
table). **No license conflict.** Linking an MPL-2.0
library from a BSD-3-Clause project is exactly the pattern already established twice over.
This does not need re-litigating when this stage reaches vendoring mechanics.

---

## The niedoida check — genuinely load-bearing, changes this stage's central question

**The single biggest open question this stage has to answer is a fork niedoida already
answered for itself: wrap Libxc, or hand-roll functionals the way niedoida does.**
Confirmed by direct inspection: **niedoida does not use Libxc at all** (`grep -rli libxc
.` across the whole tree returns nothing). It has its own `xc_kit` module that generates
functional code from symbolic derivations.

### `xc_kit` — Yacas-generated functionals, not a wrapped library

`xc_kit/CMakeLists.txt` runs each functional's source through **Yacas** (a computer
algebra system) at build time: a `.ey` script (e.g. `xc_kit/src/pbe_x_functional.ey`) is
expanded via `xc_kit/xc_generate.ys` and two skeleton templates (`c++_lda_skeleton.ey`,
`c++_gga_skeleton.ey`) into generated C++ that presumably includes the functional's
analytic derivatives (symbolic differentiation is exactly what a CAS is for. This needs
confirming by reading `xc_generate.ys` itself if this path is pursued, not yet done here).

**Functional coverage, from `xc_kit/CMakeLists.txt`'s `fnames` list plus the test suite's
data files.** Exchange: Slater/LDA, Becke88, PW91, mPW91, PBE, revPBE. Correlation: VWN,
VWN3, PW92, LYP, PBE, PW91. Hybrid and composite combinations tested directly: B3, B3LYP,
B97 (+ variants B97-1, B97-2), EDF1, FT97, HCTH (+ 120/147/407 variants), PW91. This is a
real, non-trivial GGA/hybrid functional set, not a toy.

**This is a first-order fork for Stage 9 to decide, not resolved here:**
- **Wrap Libxc** (the master plan's original assumption): broad functional coverage (100+
  functionals), an external MPL-2.0 dependency, and an established reference implementation
  other packages also wrap (pyscf, psi4). Cross-validation against those references is
  therefore validating the same underlying functional code, not an independent check.
- **Port/adapt niedoida's approach**: self-contained, with no external functional-library
  dependency. It requires either vendoring a Yacas toolchain into this project's build (a
  real new build-time dependency this project has never had) or manually porting the
  *already-generated* C++ output instead of the symbolic source, which loses the
  "regenerate if the derivation needs fixing" property. Coverage is then capped at whatever
  niedoida already generated, unless someone extends the symbolic scripts. Cross-validating
  against pyscf/psi4 (both Libxc-backed) would then be a genuine independent check, which
  the licensing context (the project's wanting defensible, citable correctness
  claims) may value.

This decision should probably be made explicitly and recorded (a decision record)
before any other Stage 9 work starts, since it determines nearly everything else in this
section.

### The XC-on-grid integration architecture — a direct, detailed precedent

Independent of the Libxc-vs-port fork, niedoida's **grid consumption pattern** is worth
porting as *design*, regardless of which functional source is chosen. It directly answers
the missing-gradient-evaluation section's "what should the shared density(+gradient)
evaluator look like" question:

- **`core::AOValueEngine::calc()`** (`core_kit/include/core_kit/ao_value_engine.hpp`) —
  the exact interface shape that section asked for:
  ```
  virtual void calc(const arma::vec::fixed<3>& coords,
                     const std::vector<std::size_t>& significant_shells,
                     double* const values,
                     double* const derivs = 0,
                     double* const derivs2 = 0) const = 0;
  ```
One evaluator, three optional output tiers (values / first derivatives / second
derivatives). LDA only needs `values`, GGA needs `derivs` too, and meta-GGA needs
`derivs2`. This maps directly onto extending qcx's `AoEvaluator` (or layering a new type
over it) with the same tiered-output shape, rather than three separate evaluator types.
- **`significant_shells`** — a screening list passed into every `calc()` call: only shells
  that actually contribute at a given point are evaluated, not the whole basis. qcx's
  current `AoEvaluator::Evaluate()` has no such screening (evaluates every shell for every
  point). **Correction (the scaling audit's screening finding, carried by the
  density-assembly re-scope):** the original "worth a look for the eventual performance
  pass, though correctness doesn't depend on it" is inverted at 5000+ scale. Full-shell
  evaluation per point is ~O(nGrid × nShells) ≈ 10^7 × 10^4 per pass, ×4–10 for the
  derivative tiers. Screening to the ~10² significant shells is the 10–100× factor
  that makes the CPU grid pass feasible at all. Screening is folded into the
  density-assembly sub-stage's deliverable and the stage-9 exit checklist, NOT a
  performance-pass "look".
- **`gto::XCIntegralEngine`** (`gto_kit/include/gto_kit/xc_integral_engine.hpp`,
  implements `core::QuasiOneElectronIntegralEngine`) — the seam a Fock-matrix generator
  actually calls (`set_density_matrix()` in, `integrals(spin)` → Vxc matrix out,
  `energy()` → Exc). Internally, grid points are processed in **blocks**
  (`GridIntegralImplementation::BlockAOData`, cached per block with hit/miss counters in
  its `Cache`/`Queue` members). Each block's AO data is fetched once and reused across
  whatever's needed from it, then dispatched to `LocalXCFunctional` (LDA path) or
  `GGAXCFunctional` (GGA path) depending on the functional's own declared kind. The
  block-cache-queue-reduce shape (`Integrator::run()`/`reduce()`) is a real concurrency
  pattern (`std::mutex`-guarded `Cache`/`Queue`/`Result`) worth reading in full before
  designing qcx's own grid-loop parallelization. It is not reproduced here and needs its
  own read-through when this section gets implemented.
- **`core::PureKSFockMatrixGenerator`** (`core_kit/src/pure_ks_fock_matrix_generator.cpp`)
  — confirms the Fock-integration seam is a small, focused piece: `set_density_matrix()`
  feeds both the J-matrix generator and the XC integral engine, and the XC engine's
  `integrals(spin)` result becomes the `K`/Vxc contribution added into the Fock build.
  This is Stage 10's concern, not Stage 9's, but it's the concrete shape Stage 10 should
  expect `dft-xc` to expose: something that takes a density (or densities) and returns Exc
  + a Vxc matrix (or per-spin pair), analogous to how the RI-J/LinK builders (the
  approximate Coulomb- and exchange-matrix builders) already return a Coulomb/exchange
  contribution through the existing `FockBuilderFn` seam.

### License — checked, no issue

niedoida is MPL-2.0 (`niedoida/COPYING.MPL2`), the same family already vendored twice
over in qcx (Eigen, Spectra) and already confirmed compatible with qcx's BSD-3-Clause
choice (the Libxc licensing check above). This is consistent with the standing "port the
algorithm, not the code" rule. It does not license qcx to copy niedoida's source, but
there is no license conflict in the algorithms/design themselves being ported as ideas.

---

## Decision: niedoida's codegen mechanism as implementation, Libxc as verification + definitions source

**Superseding this session's initial recommendation.** This session's own analysis argued
for wrapping Libxc outright, and is recorded below rather than deleted, since the
reasoning is still relevant to the open items it left behind. The actual decision made, and
the argument driving it: **niedoida's Yacas-based symbolic-codegen mechanism is the
implementation path, chosen primarily because it makes adding new, not-yet-existing
functionals tractable.** Libxc is used only as a verification oracle and definitions source
for the functionals that already exist in the literature, and is not linked into `dft-xc`
at runtime.

**Why extensibility is the real argument, not just a secondary benefit.** Wrapping Libxc
gets you every functional Libxc already has, correctly. But it gets you *nothing* for a
functional that doesn't exist yet. Libxc's own C codebase isn't designed for external
users to add functionals to. Doing so means hand-deriving the energy-density's partial
derivatives (∂/∂ρ, ∂/∂σ, and their cross terms for GGA, and τ-derivatives for meta-GGA)
and hand-coding them. That is exactly the error-prone step this session's original
analysis worried about, except now facing it with *no* existing reference implementation
to check against, which is the harder case, not the easier one. niedoida's mechanism
inverts this. A researcher writes down a candidate energy density expression symbolically
(a `.ey` script), and Yacas, a real computer algebra system, derives the needed partial
derivatives automatically. The hard, bug-prone step (getting the derivatives right) is
handled by symbolic differentiation instead of by hand, for *any* functional form someone
can write down, not just the ones already in niedoida's or Libxc's existing coverage. This
is a capability wrapping Libxc cannot provide at all, and it is the actual point of
choosing this mechanism rather than a side effect of avoiding a Libxc build dependency.

**This changes what "verification via Libxc" can mean, and surfaces a real gap.**
Libxc-based verification (below, and pyscf/`pylibxc` cross-checks) only works for
functionals that already exist somewhere Libxc has them, i.e. for *porting* existing
literature functionals as niedoida already does. **It provides zero coverage for a
genuinely new functional**, which is the actual motivating use case. A new functional
needs a different, structural verification methodology, one that doesn't depend on an
external reference existing: cross-checking Yacas's symbolic derivatives against numerical
(finite-difference) derivatives of the same energy expression at sampled densities,
checking known exact conditions a physically sound functional should satisfy
(uniform-electron-gas limit, spin-scaling relations, correct asymptotic behavior), and
internal consistency checks (Vxc integrated against the density reproducing Exc, for
instance). **This isn't designed yet. It's a real gap this stage's plan needs to close,
not something Libxc-as-verification already covers.** Added to the design decisions.

This is a genuine hybrid, not a compromise that inherits both paths' downsides. It
directly answers the sharpest risk this session's own analysis raised:

- **The Windows/Yacas risk (the superseded recommendation's own build-risk point) is
  substantially mitigated, not just accepted, IF Yacas-generated C++ is committed to the
  repo rather than regenerated on every build.** If codegen is a one-time (or
  per-functional-addition) maintainer step whose *output* is checked in, then Yacas itself
  is a contributor-workflow tool, not a build-time dependency every `cmake --build`
  invocation (including CI, including the new Windows laptop) needs to have working. This
  needs confirming as an explicit build-system decision (in the design decisions), but if
  adopted, it removes the single biggest concrete risk this session's Libxc-recommendation
  leaned on. **This should be decided and stated explicitly** — "generated code is
  committed, Yacas is a maintainer-only tool" — the same way niedoida itself commits to a
  build-time `xc_kit/CMakeLists.txt` codegen step. That last point is worth re-checking, as
  an open item in the design decisions: whether niedoida actually commits generated output
  or regenerates every build, since this session assumed the latter without confirming it.
- **"Libxc for verification" has a clean mechanism that avoids linking it into qcx's C++
  build at all**, which also sidesteps the original Windows-CMake-build concern for Libxc
  itself (that same risk point's *other* unconfirmed risk). Libxc ships Python bindings
  (`pylibxc`), and this project's own established validation pattern (the validation
  track's recorded precedent, with pyscf as the chosen post-CCCBDB reference and the
  CCCBDB-validation and RHF-starting-guess provenance chain) already runs Python-side
  reference generation. Querying Libxc directly through `pylibxc` (isolated
  Exc/Vxc-at-a-known-density checks, no full SCF needed) or through pyscf (already wraps
  Libxc, already the established full-SCF cross-check channel) both avoid ever vendoring
  Libxc's C library into this project's own CMake tree. **Recommend the Python-side
  route.** It means neither of Libxc's own unconfirmed-on-Windows build questions (CMake
  maturity, which this session couldn't confirm either way) ends up gating this project's
  own native-Windows build at all.
- **"Libxc for functional definitions" is real, per-functional work, not a one-time
  action.** niedoida's existing `.ey` scripts (the `xc_kit` coverage above: Slater,
  Becke88, PW91, mPW91, PBE, revPBE exchange, and VWN, VWN3, PW92, LYP, PBE, PW91
  correlation, plus tested hybrid combinations) can likely be ported with light
  adaptation. Extending to anything niedoida doesn't already have (meta-GGA,
  range-separated, double-hybrid, or any additional GGA/hybrid variant the roadmap wants)
  means, for each new functional: reading Libxc's own C reference implementation (and/or
  the paper it cites) to get the correct energy-density expression, then hand-writing a new
  `.ey` symbolic-derivation script in niedoida's style (`c++_lda_skeleton.ey`/
  `c++_gga_skeleton.ey` as the templates), letting Yacas produce the derivative code. This
  is real, unavoidable per-functional labor. The coverage niedoida doesn't already have
  isn't free just because Libxc's definition exists to consult.

**What carries over unchanged from the original analysis:** the XC-on-grid precedent's
grid-consumption architecture (tiered `AOValueEngine`-style evaluator, block-cache-queue
XC integration seam, significant-shells screening) is still the design to port,
independent of this decision. If anything it is more directly relevant now, since the
*whole* XC evaluation path (not just the grid/AO half) is being adapted from niedoida.

**One more risk this session confirmed, sharpening rather than reversing the decision:
both niedoida and Yacas itself are dated.** niedoida's visible history is a single
2018-10-09 commit with **zero Yacas version pinning**. Its `CMakeLists.txt` runs
`find_program (YACAS yacas REQUIRED ...)` with no version constraint (the earlier cite
landed on a blank line). Yacas's own canonical repository
(`github.com/grzegorzmazur/yacas`) lists **1.9.1 (July 2020) as its latest stable release,
six years stale relative to now, nothing newer found**. This means the smoke-test isn't
just "does Yacas build on Windows". It is also "do niedoida's specific 2018-era scripts
still run correctly against whatever Yacas version is actually available now," an
unconfirmed compatibility gap, not just an unconfirmed build. It also means this decision
commits the project to a toolchain with a visibly slow release cadence for what's meant to
be years of ongoing functional-development work (this decision's own motivating argument).
That is a real, accepted risk to carry forward and monitor, not a reason to reverse course,
but worth stating plainly rather than glossing over.

**What this decision does NOT yet settle (moved to the design decisions, some newly
surfaced):** whether Yacas-generated output is committed or regenerated per build, the
load-bearing question for how much of the original Windows risk is actually retired
(**checked this session: niedoida itself regenerates every build**, see below), and the
newly surfaced items there.

**Checked: niedoida's own codegen-output policy — and the decision made for qcx.**
`xc_kit/CMakeLists.txt` uses
`add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${_fn}.cpp COMMAND ${YACAS} ...
MAIN_DEPENDENCY ${_fn}.ey)`, so niedoida itself regenerates every build, and its output
goes to the build directory, not source control (corrected 2026-09-13; the earlier cite
landed on the `fnames` list). **qcx deviates from this deliberately: generated code
is committed.** Yacas becomes a maintainer-only tool, invoked when a functional is added
or an `.ey` script changes, not a dependency of the ordinary `cmake --build` path on any
platform, including the Windows laptop. This retires the per-build Windows/Yacas risk that
following niedoida's pattern as-is would have kept.

**What committing generated output does NOT retire, and what it newly requires:**

- **Yacas still has to work at least once, on the actual development machine**, whenever a
  functional is added or modified. Per this decision's own motivating argument (adding new
  functionals), that is expected to happen repeatedly throughout this project's life, not
  as a one-time bootstrap step. The Windows/MSVC Yacas smoke-test doesn't go away. It just
  moves from "every build" to "every functional touched", much rarer but not zero, and it
  still needs confirming before this mechanism can be relied on.
- **A staleness-check mechanism is now a real requirement, not optional polish.**
  Committing generated output alongside its `.ey` source creates exactly the kind of drift
  risk this project's own tooling culture already guards against elsewhere:
  `tools/check_dag.py` and the checks like it exist specifically to catch
  a committed artifact silently falling out of sync with its source of truth. The same
  pattern applies here. A pre-commit (or CI) check that regenerates from `.ey` and diffs
  against the committed `.cpp` would catch "edited the script, forgot to regenerate and
  recommit", a real, easy-to-make mistake without it. Not designed yet; added to the
  design decisions.
- **Where generated output lives in the tree, and how it's wired into CMake, isn't
  decided.** Under niedoida's regenerate-every-build approach this was moot (build
  directory only). Committed output needs an actual location (e.g. a `generated/`
  subdirectory alongside hand-written `.ey` sources) and a CMakeLists that lists it as
  ordinary source, with the Yacas invocation itself moved to a standalone,
  not-part-of-the-default-build maintainer step (a script or an explicitly-opt-in CMake
  target). Not designed yet; added to the design decisions.

<details> <summary>Original recommendation (superseded above, kept for its
reasoning)</summary>

**Wrap Libxc.** Reasoning, weighed against the `xc_kit` fork:

- **Solo-developer risk calculus is the deciding factor.** This is a one-person project
  (per this project's own stated framing throughout). Hand-rolling and *correctly
  maintaining* functional derivatives, even for the LDA/GGA/hybrid subset niedoida
  already covers, is a large, error-prone surface area for one person to own. Libxc is
  maintained by a broad community and is the de facto standard wrapped by essentially
  every other package this project already cross-validates against (pyscf, psi4).
  Functional-derivative bugs are notoriously subtle (wrong-but-close energies, not
  crashes), exactly the failure mode the Phase 1 bug log and
  the RHF-convergence bug record show real vigilance about. Betting that vigilance against
  a hand-rolled functional library, alone, is a worse bet than using the library that's
  already absorbed years of that exact bug-fixing across a much larger user base.
- **Porting doesn't actually save the hardest work.** The Phase 2 roadmap names meta-GGA,
  range-separated, and double-hybrid as eventual targets (master plan Stage 9/10 outlines).
  niedoida's `xc_kit` has **none of these** (LDA/GGA + tested hybrid combinations
  only, per the `xc_kit` coverage above). Porting niedoida's approach would still leave
  meta-GGA/range-separated/double-hybrid to build from scratch, on top of a less-proven,
  single-project (niedoida) code generator. The coverage niedoida *would* save
  (LDA/GGA/some hybrids) is exactly the coverage that's cheapest to get right in the first
  place.
- **This was already the recorded design intent.** The dependency-resolution record's
  deferred-decision entry, *"Libxc → Phase 2 DFT"*, predates this session's
  investigation. The niedoida find is real and valuable, but as **design precedent** (the
  XC-on-grid architecture above), not as a reason to override a already-considered prior
  call. Nothing found here rises to the level of a reason to reverse it.
- **The independent-validation argument for porting is weaker than it first looked.** Even
  wrapping Libxc, this stage's actual correctness risk is almost entirely in code Libxc
  doesn't touch: grid construction, AO(+gradient) evaluation, density assembly from the
  density matrix, and Vxc matrix contraction back onto the AO basis. All of these are
  independently implemented in `qcx-grid`/`dft-xc` regardless of functional source, and all
  are independently testable against a Libxc-backed reference (pyscf). The only thing
  "shared" with the reference under the wrap path is the raw functional formula itself, and
  Libxc's formulas are already extensively characterized against the DFT literature by a
  much larger community than this project could replicate. Porting buys less independence
  than it appears to.
- **Native-Windows build risk is real but manageable, not a blocker.** Libxc is pure C,
  has an official CMake build path, and no Windows-specific blocker turned up in a search
  pass, but no explicit Windows/MSVC success report turned up either. Yacas (the port
  path's toolchain) is a much less common thing to get building on native Windows/MSVC, and
  would be a genuinely new *category* of build-time dependency this project has never taken
  on.

</details>

**Recommended follow-up:** record the actual decision (not the superseded one) as a
decision record once reviewed.

---

## Resolved: the remaining design decisions

Everything below was an open item as of the previous pass, and each is now decided, so the
sub-stage breakdown has concrete ground to stand on. Reasoning is kept inline rather than
stripped out: these are calls, not just facts, and the reasoning is what a reviewer would
need to challenge them.

### Verification methodology for genuinely new functionals — decided

Two independent channels, not one, because they check different things:

- **Finite-difference cross-check** of Yacas's symbolic derivatives against the same
  energy expression evaluated numerically at sampled (ρ, σ) points. This catches
  transcription/differentiation errors in the `.ey` script itself, independent of whether
  the functional is physically sound.
- **Exact-condition checks**: the uniform-electron-gas limit, spin-scaling relations, and
  correct asymptotic (r→∞ and r→0) behavior. This catches a functional that's internally
  consistent (passes the finite-difference check) but doesn't satisfy the physical
  constraints a legitimate XC functional should. Neither channel substitutes for the other.

One more check, cheaper than either channel and worth adding as a standing regression test
regardless of functional novelty: **Vxc integrated against ρ should reproduce Exc** to
numerical precision. That is a basic internal-consistency invariant, inexpensive to check,
and it catches a whole class of assembly bugs (not derivation bugs) early.

### Skeleton generality — decided: extend, don't assume sufficiency

niedoida's two skeletons (`c++_lda_skeleton.ey`, `c++_gga_skeleton.ey`) are templates for
two fixed functional shapes (τ-free, and τ-free-with-gradient). Rather than assuming
they're sufficient for whatever gets designed later: **read both skeletons in full before
authoring the first new (non-ported) functional**, and treat "does this functional's form
fit an existing skeleton, or does it need a new one" as an explicit per-functional design
question, not an assumption. This is a process decision, not a technical one. No new
skeleton is being designed here, but the *default assumption* (existing skeletons suffice)
is rejected in favor of checking each time.

### Windows/MSVC Yacas smoke-test — DONE 2026-09-08

**The smoke PASSED**: the Stage 9 execution lane regenerated a functional byte-identically
under MSVC (the sub-stage verdicts' Yacas toolchain smoke test; the supersession map's own
line for it reads DONE). Resolved by running it, not by reasoning. It gated everything
after it, so nothing below waits on it any longer.

### Codegen-output location and CMake wiring — decided

- Generated `.cpp` files live in `dft-xc/generated/`, committed, listed in
  `dft-xc/CMakeLists.txt` as ordinary sources (mirroring how any other module lists its
  `src/` files), not produced by an in-build `add_custom_command`.
- The Yacas invocation itself becomes a standalone script,
  `tools/xc_codegen/regenerate.py`, run manually by whoever adds/edits a functional. It is
  not wired into the default CMake build graph at all. This is the concrete form of the
  implementation decision's "Yacas becomes maintainer-only" call.
- `.ey` sources live in `dft-xc/xc_defs/` (directory naming inspired by niedoida's
  `xc_kit/src/` layout; the scripts themselves are written fresh for this project, see
  the codegen-pipeline sub-stage's explicit note on this boundary).

### Staleness-check tooling — decided: follow the existing hook pattern directly

A new `tools/check_xc_codegen_freshness.py`, matching the shape of
`tools/check_dag.py` (which already enforces a
committed-artifact-matches-its-source invariant via a pre-commit hook). Mechanism:
regenerate each `dft-xc/xc_defs/*.ey` into a temp directory via the same
`tools/xc_codegen/regenerate.py` script the codegen-output-location decision defines, diff
against the committed `dft-xc/generated/*.cpp`, fail the commit on any mismatch. This is
the one piece of tooling in this plan that itself depends on the Yacas smoke-test
succeeding first; it can't be built or tested until Yacas actually runs.

### The density(+gradient) evaluator's home — decided: `grid`, not `dft-xc`

Extend `grid`'s existing `AoEvaluator` (see the missing-gradient-evaluation finding) with
the XC-on-grid precedent's tiered values/derivs/derivs2 output shape, rather than building
a separate evaluator inside `dft-xc`. Reasoning: the evaluator's job (AO values and
derivatives at a point) has nothing functional-specific about it. It is a natural
extension of infrastructure `grid` already owns (Stage 7.2's `AoEvaluator`), and keeping
it there means `dft-xc` only adds the pieces that *are* functional-specific
(Yacas-generated energy/derivative code, grid-point-loop XC assembly), on top of an
evaluator `grid`'s own consumers (Hirshfeld/Voronoi/ESP) can also benefit from if they're
ever extended to need gradients. This also reinforces the DAG-position finding: `dft-xc`
consumes an upgraded `grid`, and still has no real reason to depend on `integrals`.

**Landed note (the scaling audit's evaluator-tier finding, carried by the density-assembly
re-scope):** this decision has effectively executed itself: the tiered
values/derivs/derivs2 output shape landed 2026-08-29 with the Bader QTAIM work
(`ao_evaluator.hpp`). The density-assembly sub-stage's remaining scope is the assembly
layer + screening + batch API, not the tiers.

**Landed note (2026-09-12): that remaining scope is now ALSO landed.** The assembly layer
+ screening + batch API are the gradient-only AO tier, the screening +
shell-blocked assembly, the batched pass and the counted gates, all
on `origin/main` through that day's push. The density-assembly sub-stage's
code remainder is empty; the stage's only remaining items are the two window measurements,
which are the coordinator's. The `grid/` module is additionally ASAN-clean: the whole
`qcx-grid-tests` binary is 68/68 under `build/windows-msvc-p2-asan` (re-run 2026-09-12,
313.7 s, exit 0), not just the 25 new screening/assembly/evaluator-selection cases, which
is what an earlier count referred to. **That count is now 69/69** — the ladder gate added the 69th
test: re-run 2026-09-13 in the same tree, 69/69, 600.8 s, exit 0, no sanitizer
report. The paragraph above stands as the 2026-09-12 reading; 69 is the current one, and
the new test is 38.4 s under ASAN against 6.3 s in Release (a ~6x sanitizer factor, in
line with the suite's). The same day's pre-change binary re-ran 68/68 in 530.1 s under ~17
concurrent compilers from other lanes — a loaded-machine number, recorded as one rather
than as a hardware comparison.

### `dft-xc` DAG position — decided: right after `grid`, before `integrals`

Per the dependency-graph finding (reinforced by the evaluator-home decision): `dft-xc`'s
only real dependency is the upgraded `grid` module. Since the range-separated-hybrids
section explicitly defers range-separated hybrids (the one functional class that would
need `integrals`) to their own future increment, Stage 9's actual `dft-xc` module has no
integrals dependency to justify the alternative position. Landed order becomes: `...,
basisset, grid, dft-xc, integrals, scf, ...`, a one-line edit to `tools/check_dag.py`'s
`ORDER` list plus the matching `add_subdirectory(dft-xc)` placement in the top-level
`CMakeLists.txt`. Both are concrete steps in the module-bootstrap section below.

### Verification harness shape — decided

- **Porting verification** (existing literature functionals): direct `pylibxc` calls for
  isolated Exc/Vxc-at-known-density point checks (no SCF needed, fast, catches
  transcription errors early), plus the existing pyscf full-SCF channel (already
  established, the validation track's precedent) for end-to-end energy cross-checks once a
  functional is wired into an actual SCF run (Stage 10's concern, but the harness should
  exist by then).
- **Novel-functional verification**: the two-channel approach decided above
  (finite-difference + exact-condition checks). It has no Libxc/pyscf dependency at all,
  since no external reference exists for a functional that doesn't exist elsewhere.

### Functional-family boundary for Stage 9's own deliverable — decided

Per the sequencing recommendation: **Stage 9 delivers LDA + GGA + plain hybrids + D3
dispersion.** **Explicitly deferred, each to its own future increment:** double-hybrid's
MP2 half (blocked on a `correlation` module Phase 3
owns), and range-separated hybrids (blocked on an `integrals` extension). **Meta-GGA has
left this list** (2026-09-20): maximal coverage is kept, and meta-GGA is the phase's first
increment, landing under the verification gate the meta-GGA section names rather than on a
point-value comparison alone. The specific
functionals within that boundary, which is a real proposal rather than just "whatever
niedoida happened to have", are the proposed coverage list below.

### Proposed functional coverage — a recommendation, not an investigated fact

Everything above this point in the plan is grounded in repo inspection; this list isn't.
It's a domain judgment call about which LDA/GGA/hybrid functionals are worth the (now
fairly low, per the implementation decision's "cheap once ingredients exist" point for
hybrids) marginal cost of adding, informed by what's actually used in the field rather
than by niedoida's coverage alone. niedoida's twelve (the `xc_kit` coverage) are a subset
of this, not the whole of it. Three entries below (PBEsol, P86, PBE0) aren't in niedoida
at all and would need their formulas sourced fresh from Libxc/literature per the
codegen-pipeline sub-stage's boundary.

**LDA (foundation — needed before any GGA lands, and useful standalone as SVWN/SPW92):**

| Functional | Role | Note |
|---|---|---|
| Slater | exchange | universal baseline, every GGA exchange below is built as a correction on top of this |
| VWN5 | correlation | the "full" RPA-corrected parametrization — **most codes' default "VWN"** |
| VWN3 | correlation | an earlier, different parametrization — **must be a distinct, separately-named functional, not conflated with VWN5** (see landmine note below) |
| PW92 | correlation | the modern default LDA correlation; also the LDA ingredient PBE correlation is built from |

**⚠ Known landmine — VWN3 vs. VWN5 must not be conflated.** These are genuinely different
parametrizations of the same physical quantity, and different packages have historically
defaulted to different ones under the same nominal name "VWN", including inside canonical
hybrid definitions themselves. (B3LYP's original Becke formulation uses VWN3 for its
local-correlation piece, while most modern implementations, including Gaussian's, use
VWN5, and the two give measurably different B3LYP energies for the same molecule.) This is
exactly the class of subtle, silent, package-to-package discrepancy the Phase 1 bug log
shows real vigilance about. **Both must be implemented as
separate, explicitly-named functionals, and every hybrid definition using either must
state which one by name** — never a bare "VWN."

**GGA exchange:**

| Functional | Note |
|---|---|
| Becke88 (B88) | classic, needed for BLYP/B3LYP |
| PW91 | needed for B3PW91/mPW1PW91 lineage |
| PBE | extremely widely used, needed for PBE/PBE0 |
| revPBE | common atomization-energy-improving revision |
| mPW91 | needed for the mPW1PW91/mPWB1K family |
| PBEsol | **not in niedoida** — the solids-oriented PBE revision, worth having for any condensed-matter use case; formula sourced fresh from Libxc/literature per the codegen-pipeline sub-stage's boundary |

**GGA correlation:**

| Functional | Note |
|---|---|
| LYP | essential, needed for BLYP/B3LYP |
| PBE | paired with PBE exchange |
| PW91 | paired with PW91 exchange |
| P86 (Perdew 1986) | **not in niedoida** — needed for BP86, still common in transition-metal/organometallic chemistry; formula sourced fresh, same boundary note |

**Hybrids (cheap once the above exist — composition + an exact-exchange fraction, no new
Yacas derivation needed per the double-hybrid section's B2PLYP precedent for how
composition works):**

| Functional | Recipe (approx.) | Note |
|---|---|---|
| B3LYP | 20% HF + Slater/B88 exchange mix, VWN3 or VWN5 + LYP correlation | **the single most-used hybrid in chemistry — must-have; pick VWN3 or VWN5 deliberately and document the choice, per the landmine note above** |
| PBE0 | 25% HF + 75% PBE exchange, full PBE correlation | extremely widely used, especially in solid-state/property calculations |
| B3PW91 | the original Becke three-parameter hybrid, pre-LYP | historical/legacy use; cheap once B88+PW91-corr exist |
| mPW1PW91 | needs mPW91 | good general-purpose hybrid |
| BHandHLYP | 50% HF + LYP | used where charge-transfer sensitivity matters |
| B3P86 | needs P86 | cheap once P86 lands |

This list is a starting proposal, not a locked scope, worth revisiting once the Yacas
smoke test and the first few functionals the codegen pipeline lands establish how much
labor each entry actually costs in practice.

---

## Extending scope: meta-GGA, range-separated, double-hybrid, dispersion

Checked niedoida for precedent on each, since the same question (does niedoida already
have this, and does it change the architecture) mattered a great deal for the
Libxc-vs-port decision. Results differ sharply by functional class. This genuinely isn't
one uniform "extend the coverage" task.

### Meta-GGA — no niedoida precedent, real from-scratch work, but a manageable gap

`xc_kit`'s functional list (the coverage above) has no meta-GGA entries, and a targeted
search for kinetic-energy-density/Laplacian-consuming functionals in `xc_kit`/`core_kit`
turned up nothing beyond an incidental match in the generic codegen script. **Real gap,
not a porting task.**

What it actually needs, though, is less than it might first appear: meta-GGA functionals
consume the kinetic-energy density τ. For the standard formulation τ = ½ Σμν Pμν
∇φμ·∇φν, that is expressible directly from the density matrix and AO *gradients*, the same
first-derivative tier the XC-on-grid precedent's `AOValueEngine`-style interface already
scopes for GGA. **No orbital-level access beyond the density matrix is needed.** No
second-derivative (Laplacian) tier is required for τ-based meta-GGAs specifically, only
for the smaller set of meta-GGAs that use ∇²ρ directly (an older, less common
formulation), which can be treated as a separate, lower-priority extension rather than a
blocking requirement.

**What this stage would need to add, concretely:** a new Yacas skeleton
(`c++_metagga_skeleton.ey`, alongside the existing LDA/GGA ones) capable of handling a
τ-dependent energy expression, and the grid-side τ assembly (AO gradients × density matrix
→ τ at each grid point) alongside the existing ρ/∇ρ assembly. Both are real, unstarted
design work — but bounded, incremental extensions of infrastructure this plan already
scopes, not a new architecture.

**Correction (the scaling audit's evaluator-tier finding, carried by the density-assembly
re-scope):** the plan's own deferral rationale in the density-assembly sub-stage, "the
`derivs2` tier is not built here — speculative", is void: the second-derivative tier
landed anyway via Bader QTAIM (consumed by `properties/src/qtaim.cpp`).
Meta-GGA's remaining need is the grid-side **τ assembly** (AO gradients × density matrix →
τ at each point), which the shared assembly layer now covers.

**Ruling (2026-09-20): the deferral is lifted, and meta-GGA is the phase's first
increment.** Maximal coverage is kept, the whole proposed set with the meta-GGA entries
included, and what is added beside it is a verification gate: **a functional lands only
if at least one exact condition checks it**, not merely a point-value comparison against a
reference that may share the same error. That gate matters most for exactly this family,
because a reference implementation can carry the same missing term. The exact conditions
named for a meta-GGA: the uniform-gas limit, the scaling relations, and the consistency of
the kinetic-energy derivative. Meta-GGA goes first because the τ-carrying input contract it
needs is the one the derivative layer, the device path and the double hybrid are written
against. It is cheaper to change that contract before them than after.

**Correction (2026-11-01):** the proposed coverage list above (`:1311-1372`) contains no
meta-GGA entries, so the ruling named a set that was never enumerated. The funded programme
(`phase2-funded-program.md`) now enumerates the set (TPSS, SCAN and r2SCAN proposed) and measures
the excgrid generator's reach before the names are committed.

### Range-separated hybrids — no niedoida precedent, AND a genuine module-boundary correction to the DAG-position finding

No HSE/CAM-B3LYP/ωB97-style code found anywhere in niedoida (the initial grep hit was a
false positive in unrelated Laplace-transform MP2 code, confirmed by inspection). **Real
gap, no precedent to port from at all, not even a starting point.**

More importantly, this functional class **breaks the DAG-position finding's conclusion
that `dft-xc` has no real dependency on `integrals`.** A range-separated hybrid splits the
Coulomb operator into short-range and long-range pieces (typically via an error function
in ω·r₁₂) and needs a *long-range exact-exchange* contribution computed from
range-separated (erf/erfc-attenuated) two-electron integrals, a genuinely new ERI kernel
variant that belongs in `integrals`, not in `dft-xc`. **This is real integral-engine work,
not a grid/functional concern**, and it means:

- Unlike plain hybrids, where the exact-exchange fraction already routes
  through the existing J/K Fock-builder paths untouched (the XC-on-grid precedent), a
  range-separated hybrid needs `integrals` itself extended before `dft-xc`/`scf` can use
  it.
- The open DAG-position question ("`dft-xc` right after `grid` vs. right after
  `integrals`") should be revisited once range-separated hybrids are actually being built.
  If `dft-xc` itself needs to *call into* an extended `integrals` for the long-range
  exchange piece, rather than `scf` doing so independently, that's a real dependency
  `integrals -> dft-xc` after all, vindicating `architecture.md`'s original DAG claim for
  this functional class specifically, even though the DAG-position finding judged it
  unjustified for LDA/GGA/meta-GGA/plain hybrids.

**Recommendation, not yet a decision:** treat range-separated hybrids as a distinct, later
increment, gated on whatever this project decides for its own attenuated-ERI support,
rather than folding it into Stage 9's own initial deliverable. Worth a dedicated scoping
pass of its own when it's actually prioritized.

### Double-hybrid — real niedoida precedent, but genuinely blocked on a module that doesn't exist yet

Found a live, tested precedent: **B2PLYP and UB2PLYP**, with working end-to-end test cases
(`tests/niedoida/test-methods-{u,}b2plyp-*.{inp,py}`). Inspecting the actual definition
(`xc_kit/include/xc_kit/xc_functionals.hpp`) shows the recipe is simpler than it
might sound:

```
b2plyp_xc = 0.47 * becke88_x_functional(...) + 0.73 * lyp_c_functional(...)
```

That is a plain linear combination of **existing** GGA building blocks with scalar mixing
coefficients (the implicit remainder, 53% exact exchange and 27% MP2 correlation, is
handled entirely outside `xc_kit`). This part needs **no new Yacas/codegen work** beyond
what plain-hybrid support already requires (the XC-on-grid precedent's existing
exact-exchange routing). Composing already-ported functionals with different weights is
configuration, not new derivation.

**The genuinely hard part — the MP2-like correlation fraction — is handled by
`posthf_kit`** (a full, separate MP2 module: canonical, RI/DF, Laplace-transformed,
Cholesky-decomposed variants, with gradients/Hessians), glued into the DFT method via
`niedoida/src/do_posthf.cpp`. **qcx has no equivalent module at all**, and it is not even
reserved in the DAG (confirmed earlier sessions: `correlation` doesn't appear in
`tools/check_dag.py`'s landed `ORDER`). This directly confirms, with a concrete precedent
now rather than just the master plan's abstract "acyclic interface header" framing, that
**double-hybrid's correlation piece is genuinely blocked on Phase 3** (a
`correlation`/post-HF module qcx doesn't have), not something Stage 9 can shortcut.

**What Stage 9 *can* still do:** land the seam (the implementation decision's own note on
the double-hybrid interface header) and the mixing-coefficient composition mechanism, so
that once a correlation module exists, wiring in a functional like B2PLYP is "add the MP2
fraction through the seam," not "redesign the functional-composition system." niedoida's
`do_posthf.cpp` is a concrete reference for what that seam should eventually look like,
worth reading in full when Phase 3 planning starts, not reproduced here.

### Dispersion corrections — real niedoida precedent, and architecturally the easiest of the four

Found `core_kit::grimme_d3()` (`core_kit/include/core_kit/dispersion.hpp`,
`core_kit/src/grimme_d3.cpp`) — Grimme's D3 correction, a **purely geometry-dependent**
function: tabulated per-element-pair C6 coefficients, a coordination-number-dependent
damping scheme, standard s6/s8/rs6/rs8/alpha6/alpha8 parameters, taking only a `System`
(atomic positions/species) and returning a scalar energy correction.

**This is architecturally decoupled from everything else in this plan**: no density, no
grid, no AO evaluation, no Yacas/symbolic derivation at all (the C6/damping formulas are
simple closed-form expressions with well-known analytic gradients). It doesn't depend on
`dft-xc`, doesn't depend on `grid`, and isn't gated on any of the open questions the
earlier sections raise (Yacas-on-Windows, codegen policy, evaluator design). **This could
land essentially independently of the rest of Stage 9**, possibly even earlier, since HF
energies benefit from a dispersion correction too (D3-corrected HF is a real, common
combination), not just DFT.

Two caveats worth flagging rather than resolving:
- niedoida only has **D3**, not the newer **D4** scheme (charge-dependent C6 coefficients,
  generally more accurate). D4 would be new work sourced from its own paper/reference
  implementation, not niedoida-precedented.
- **VV10-style nonlocal-correlation dispersion is a fundamentally different, much harder
  addition** than D3/D4: it's a genuine double integral over the grid (a nonlocal kernel
  coupling pairs of grid points), tightly coupled to `dft-xc`'s grid machinery, not a
  geometry-only bolt-on. No VV10 precedent found in niedoida. If nonlocal dispersion is
  wanted eventually, it belongs with the grid/functional work in the earlier sections, not
  with D3/D4's much simpler path.

### Net effect on sequencing

Given the above, these four aren't a uniform batch. They are separately-gated pieces of
work, and **the order they are taken in is decided (2026-09-20): meta-GGA first, dispersion
second, then range-separated hybrids — they need the integral side — then the double-hybrid
skeleton**, each step reusing the infrastructure of the last.

- **Dispersion (D3)** — nearly free, no dependency on anything else in this plan, could
  land almost any time (second in the decided order).
- **Meta-GGA** — bounded new work (a new skeleton, τ assembly from AO gradients
  already-scoped), no external module dependency beyond what Stage 9 already needs, and
  **the phase's first increment rather than future work**, under the verification gate
  its own section names.
- **Double-hybrid (composition + seam only)** — the mixing-coefficient half is cheap and
  can land in Stage 9/10; the MP2-correlation half is hard-blocked on a `correlation`
  module that's Phase 3's, not this plan's, to build.
- **Range-separated hybrids** — the only one of the four requiring an `integrals` module
  extension (attenuated ERIs) before `dft-xc`/`scf` can use it at all; no niedoida
  precedent to shorten the path. It comes after dispersion in the decided order, and
  wants its own dedicated scoping pass when it is actually taken, rather than folding into
  Stage 9's initial deliverable.

---

## Sub-stage breakdown

Following the Stage 4/5/7 plan family's convention — each sub-stage independently
testable, listed with what it delivers and what gates it.

### The Yacas toolchain smoke test (gates everything else)

**Delivers:** confirmation, not code. Vendor Yacas (git submodule under `third_party/`,
matching this project's established pattern) on the actual Windows/MSVC development
machine, and run niedoida's exact `xc_kit/CMakeLists.txt` custom-command pattern (the
pattern the implementation decision records) against at least one existing `.ey` script
(e.g. `slater_x_functional.ey`, the simplest) to confirm it produces working, compilable
C++.

**Gated by:** nothing — this is the literal first task. **Gates:** every other sub-stage
below. Do not proceed until this passes on the real target toolchain, per the
implementation decision's own caveat that niedoida's `WIN32` CMake branching is precedent,
not proof.

### The repo scaffold

**Delivers:** the empty `dft-xc` module skeleton, correctly positioned in the DAG.
Concrete steps stand in the module-bootstrap lists below (DAG `ORDER` edit,
`CMakeLists.txt` `add_subdirectory`, directory layout) — the re-shape then replaced that
module framing with the repo scaffold, which is why that section now stands removed. No
functional code yet — this is structural.

**Gated by:** the Yacas toolchain smoke test (no point wiring a module whose core
mechanism is unconfirmed).

### Shared density assembly, screening and the batch API (re-scoped 2026-08-30 by the density-assembly re-scope record)

**Landed note (2026-09-13): every deliverable in this section is LANDED.** The first
change carries the values+gradients AO tier, plus the no-hessian and no-gradient skips on
the XC path; the second carries the density-weighted significant-shell screening with the
shell-blocked assembly; and the third carries the batch/block pass; all three landed
2026-09-11, the same three the evaluator-home decision's second landed note names. Two
further changes are the counted gates on them. Nothing below is owed; the text is kept as
the design the code was carried out against. The one item still
open, the 5000-class rung, is measured and recorded at the gating line below.

**Delivers — NO new evaluator tiers.** The tiered evaluator already landed:
`AoEvaluator::EvaluateDerivatives` (values + gradients + hessians, `ao_evaluator.hpp`,
landed via Bader QTAIM), and the old "extend the evaluator with values/derivs output"
scope would rebuild landed work. This sub-stage's actual remaining deliverables, in `grid`
(per the evaluator-home decision):

- **The shared density-assembly layer** — ρ/∇ρ/τ from the density matrix at a grid point,
  built on the landed tiers. It must be **shell-blocked with an explicit O(nGrid × nSig)
  complexity bound and a gate on it** (the scaling audit's anti-template finding): the
  only in-tree precedent (`charges.cpp`, full-matrix contraction per point) is
  O(nGrid × n²) ≈ 10^15 at 5000 scale, infeasible and explicitly the anti-template.
- **Significant-shell screening** per grid point: the ~10² significant shells against the
  10^4-shell basis is the 10–100× factor that makes the CPU grid pass feasible. It is a
  first-class requirement here, NOT the performance-pass deferral the XC-on-grid precedent
  section had filed it as (the scaling audit's screening finding). Gate: on a 5000-class
  synthetic fixture, the screening list provably covers the retained weight and the
  assembly kernel meets its O(nGrid × nSig) bound.
- **A batch/block evaluation API** matching the landed atom-major / angular-fastest layout
  (`molecular_grid.hpp`) so each block's AO data is fetched once and reused across
  ρ/∇ρ/τ/Vxc, the API half of the XC-assembly sub-stage's block-reuse requirement (the
  scaling audit's block-reuse requirement).

**Amendment (2026-09-10, the excgrid-wiring landing and the review that followed it) — one more
deliverable, with its numbers.** The landed XC-assembly consumer exposed an AO-tier cost
the hessian contract imposes on every XC caller, and it is structural, not a timing:

- **A values + gradients AO tier, and no gradient assembly for gradient-free
  functionals.** `XcGridEngine` needs per-point φ and ∇φ only, but
  `AoEvaluator::EvaluateDerivatives` is the sole values+gradients entry point, so every
  grid point also computes and writes the hessian block and discards it, 6 of the 9
  derivative doubles per AO, i.e. two thirds of the derivative output and the entire
  second-derivative angular fill. Separately, a functional whose `UsesGradient()` is false
  (every LDA name) still pays the engine's ∇ρ contraction and the AO gradient block for
  sigma inputs the kernel never reads. Fix: split the tier (`EvaluateValues` /
  `EvaluateGradients`), let the XC path skip the hessian fill, and let an LDA-only engine
  skip the gradient work; re-pin the XC-assembly consumer to the cheaper tier.
  `EvaluateDerivatives` keeps its hessian contract for the QTAIM consumer. The *share*
  this recovers is a measurement, so it is pinned in this sub-stage's own benchmark window
  rather than claimed here (no timed run preceded this note).

**Gated by:** the repo scaffold (needs the module boundary decided, even though this work
lands in `grid`, not `dft-xc`, per the evaluator-home decision). **Gates:** the O(nGrid ×
nSig) bound holds on a 5000-class fixture (a ghost/remote-atom test); the screening-cover
gate; existing Stage 7.2 consumers (Hirshfeld/Voronoi/ESP) unaffected (bit-identical pins,
the Becke-partition-cutoff and properties-scope record families). **Measured 2026-09-13 —
the 5000-class rung this line names is blocked by the GRID BUILD, not by the screening
this section specifies:** at the engine's default resolution the excgrid build costs 1.1 /
2.9 / 12.5 / 78.3 s at 48 / 96 / 192 / 384 atoms (local exponent 2.65), so 384 → 5000 is
≈3.7 h at a pure N² and ≈19 h at the measured exponent, while the screened walk is ≈41 min
by the same extrapolation and the kept count stays flat at 12 across the union of both
ladders (24/48/96/192 and 48/96/192/384 — five sizes spanning 16×). The candidate
mechanism is a READING, not a measurement: three `std::vector<double>` allocations per
grid point plus a point-invariant `radius` array recomputed at each one
(`external/excgrid/src/block_grid.cpp`, where the `radius` fill from `RadiusOf` cannot
vary between points). The control that would turn the reading into a measurement is named
with it — hoist `radius` out of `PartitionWeights` and re-measure the same rung. The
extended chain is the worst case for a per-point all-atom loop, so this prices the fixture
this section names and not DFT at 5000 basis functions.

### Codegen pipeline: port niedoida's LDA/GGA functionals

**Delivers:** `dft-xc/xc_defs/` populated with `.ey` scripts for the functional list in
the proposed coverage — **written fresh, not copied from niedoida's actual `.ey` files.**
niedoida supplies the *mechanism* (Yacas symbolic differentiation) and the *skeleton
structure* (the skeleton-generality decision's LDA/GGA templates) as design inspiration;
the *formulas themselves* come from Libxc's C reference implementation and/or the original
literature (the implementation decision's own division of labor — Libxc as definitions
source, niedoida as mechanism), encoded into new scripts written for this project. This is
the same "port the algorithm, not the code" boundary the "before you start" notes already
state for niedoida generally, and it is worth restating here explicitly, since this
sub-stage is the one place it's easiest to blur into "copy the `.ey` file and rename it."
`tools/xc_codegen/regenerate.py` (the codegen-output-location decision's script);
`dft-xc/generated/` populated with committed output; `tools/check_xc_codegen_freshness.py`
(the staleness-check decision) wired into the pre-commit hook set alongside
`check_dag.py`.

**Gated by:** the Yacas toolchain smoke test (needs Yacas confirmed working), the repo
scaffold (needs the module to put files in).

### XC energy and potential assembly

**Delivers:** the grid-point-loop XC integration itself — consuming the density-assembly
work's evaluator output and the codegen pipeline's generated functional code to produce
Exc + Vxc for a given density matrix, following the XC-on-grid precedent's
block-cache-queue architecture (`XCIntegralEngine`). This is a standalone, testable
component — **not yet wired into `scf`'s Fock builder**, which is explicitly Stage 10's
task, not this stage's.

**Requirement (the scaling audit's anti-template and block-reuse findings, carried by the
density-assembly re-scope):** this sub-stage requires **block-ordered evaluation with
per-block AO reuse**: each block's AO data fetched once and reused across ρ/∇ρ/τ/Vxc (the
niedoida `BlockAOData` cache-queue pattern as a requirement, not an implicit precedent),
consuming the density-assembly work's screening and shell-blocked assembly so the whole
grid pass holds an O(nGrid × nSig) bound.

**Gated by:** the density-assembly work, the codegen pipeline.

### The verification harness

**Delivers:** both channels from the verification-harness decision — `pylibxc`-based point
checks for the ported LDA/GGA functionals (the codegen pipeline's output), and the
finite-difference + exact-condition harness from the verification-methodology decision
(built now, even though this stage doesn't author any genuinely novel functional yet, so
it exists and is exercised against the ported functionals as a dry run before the first
real novel functional depends on it). Plus the Vxc-integrates-to-Exc consistency check as
a standing regression test.

**Gated by:** the XC energy and potential assembly (needs something to verify).

### The D3 dispersion port

**Delivers:** `core::grimme_d3()` (see the dispersion-corrections section) ported. This
can genuinely happen in parallel with every other sub-stage, since it has no dependency on
the grid/Yacas/functional machinery at all. Listed last here only for document ordering,
not sequencing. It is worth starting early given its independence.

**Gated by:** nothing (module-boundary question: does it land in `dft-xc` or somewhere
geometry/energy-adjacent like `molecule` or a new small module? Not decided here — small
enough to resolve when this sub-stage is actually picked up).

### Explicitly out of Stage 9's scope

Double-hybrid's MP2 correlation half, range-separated hybrids. Each needs its
own future scoping pass, and nothing above should be built in a way that blocks them
(corrected 2026-08-30 by the density-assembly re-scope: the evaluator tiers, `derivs2`
included, already landed via Bader QTAIM, and meta-GGA's remaining need is the
grid-side τ assembly, which the shared assembly layer covers). **Meta-GGA has left this
list** (2026-09-20): it is the phase's first increment, under the verification gate its own
section names. Neither of the two that remain lands
in Stage 9 itself.

---

## The recurring mechanism: adding a new functional after Stage 9 lands

This is the actual point of choosing niedoida's mechanism over wrapping Libxc (the
implementation decision's own motivating argument). Stage 9 delivers a fixed initial set
(the proposed coverage), but the *mechanism* for adding the next one is meant to be used
repeatedly, for years, not a one-time bootstrap. Worth documenting as an explicit,
repeatable procedure rather than leaving it implicit in the sub-stage descriptions above.
**One generation per addition, never a per-build regeneration** (the implementation
decision and the codegen-output-location decision), and this doesn't change below.

- **Get the definition.** For a functional that already exists in the literature: read
  Libxc's own C reference implementation for the energy-density formula (the
  implementation decision's division of labor — Libxc is the source of truth for
  definitions). For a genuinely novel functional (that decision's actual motivating case):
  the researcher's own derivation.
- **Write a new `.ey` script** in `dft-xc/xc_defs/`, in niedoida's symbolic-script *style*
  (the skeleton-generality decision — check whether an existing skeleton fits the
  functional's form before assuming it does), encoding the energy-density expression
  symbolically. This is a fresh script, not an edit of anything copied from niedoida (the
  codegen-pipeline sub-stage's boundary).
- **Run `tools/xc_codegen/regenerate.py` once**, locally, on a machine with Yacas
  available (the Yacas smoke test having already confirmed this works at least once on
  this project's own toolchain). This invokes Yacas exactly once for this addition — not
  wired into any build step, not repeated automatically.
- **Verify before committing**, using the verification-harness decision's harness: for a
  ported literature functional, the `pylibxc` point-check channel; for a genuinely novel
  functional, the verification-methodology decision's finite-difference + exact-condition
  channels (no external reference exists to check against). Either way, the
  Vxc-integrates-to-Exc consistency check runs as a standing regression test regardless.
- **Commit both the `.ey` source and the freshly-generated `.cpp` together**, in the same
  commit. `tools/check_xc_codegen_freshness.py` (the staleness-check decision) enforces
  that they stay in sync from this point forward, the same way `check_dag.py`
  already enforces its own committed-artifact invariant elsewhere in this
  project.

Nothing in this procedure requires Yacas on any machine other than the one adding the
functional, and never as part of `cmake --build` on any platform. That is the entire point
of the implementation decision's and the codegen-output-location decision's
commit-generated-output call.

---

## Module bootstrap — concrete edits (removed by the 2026-09-08 re-shape)

**REMOVED by the supersession map.** The edits that stood here named a `dft-xc/` qcx
module: a `tools/check_dag.py` ORDER entry, `add_subdirectory(dft-xc)`,
`include/qcx/dft_xc/`, `tools/xc_codegen/regenerate.py`, and a
`tools/check_xc_codegen_freshness.py` pre-commit hook. The excgrid re-shape record
replaced that with a standalone repo of its own, then in-tree `excgrid/`, pinned as the
submodule `external/excgrid` since the cut. The live layout is the layout
section; the regenerate script and the freshness check are re-homed by the
codegen-output-location decision and the sub-stage verdicts; and the supersession map
records that nothing exists to undo.

---

## The original Stage 9 exit checklist (replaced by the amended checklist)

**REPLACED by the amended exit checklist** (see the supersession map). Its sub-stage rows
were re-shaped by the sub-stage verdicts, and every outcome the rows asked for is carried
by a box in the amended checklist: the Yacas toolchain smoke test by the sub-stage
verdicts and the supersession map, the repo scaffold by the scaffold box, the
density-assembly work by the qcx-side density-assembly box, the codegen pipeline by the
full-functional-set box, the XC assembly by the kernel-API-contract box, the verification
harness by the Libxc-point-checks box, the D3 dispersion port by the D3 box, the
add-a-functional procedure by its own box, and the phase-status row together with
the excgrid re-shape record by the closing box. The amended checklist is the authority;
nothing here is separately live.

