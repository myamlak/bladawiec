# Stage 10 — RKS/UKS/ROKS SCF Integration: Coding-Agent Implementation Plan

*Terms used throughout: RHF and UHF are restricted and unrestricted Hartree-Fock, the
mean-field wavefunction methods; RKS, UKS and ROKS are their Kohn-Sham DFT counterparts
(restricted, unrestricted, restricted open-shell); SCF is the self-consistent-field iteration
that solves for the density; the Fock matrix is the effective one-electron operator that
iteration diagonalizes, built from the one-electron core Hamiltonian H, the Coulomb matrix J
and the exchange matrix K; XC is the exchange-correlation functional, with Exc its energy and
Vxc its potential; LDA/LSDA, GGA and meta-GGA are the successive rungs of density-functional
approximation (local-density, gradient-corrected, second-derivative).*

**Repo:** `myamlak/bladawiec` (qcx). **Source doc:** this stage's own outline in the Phase 2
master plan (Stage 10). It was originally drafted as a standalone plan file (2026-08-29).
**Audience:** a coding agent picking this up fresh, after Stage 9 has landed: `excgrid`,
the standalone library repo — **not** a `dft-xc` module, which does not exist (see
the excgrid re-shape decision record).

**Status:** the stage is **EXECUTED** — every box in the exit checklist is ticked. One
correction to the master plan's own framing surfaced in the opening checks. One genuinely
load-bearing architectural finding surfaced in the prerequisite section. Both changed this
stage's scope more than the master plan's original one-paragraph outline implied. The final section is
a **DRAFT** appended after the stage closed: unexecuted design input for later stages, flagged
there as such and not overriding the ratified sections above.

**Parent Document:** `docs/phase2/phase2-master-plan.md`

---

## Before you start

- **Re-verify state the same way every sibling plan in this family asks you to** —
  `git log --oneline -5` before trusting any claim below.
- **OpenCL/SYCL removal — a landed fact on this tree.** Verified 2026-09-13 at
  the then-current revision by a case-insensitive `git grep -il` over all tracked files plus
  working-tree existence checks. `third_party/vexcl` is absent: 0 tracked files, and
  `.gitmodules` lists 11 submodule paths, none of them vexcl. `backend/src/` and
  `backend/include/qcx/backend/` hold no `sycl_backend.*`.
  `backend/include/qcx/backend/tags.hpp` declares `CpuTag` and `CudaTag` only. And
  `QCX_ENABLE_SYCL` / `QCX_ENABLE_OPENCL` / `OpenCLTag` have **zero** occurrences anywhere
  in the tree. Of the 30 tracked files matching `sycl` (21 for `opencl`, 10 for `vexcl`),
  **none is a source or CMake file**. The only build-system hit repo-wide is
  `CMakeLists.txt:93`, a comment about copied MKL DLLs. The 9 files matching `SyclTag` are
  documentation and dated lane records. The master-plan half is discharged too: that
  Stage 12 slot was renumbered to QFMM (the quantum fast multipole method) completion and now
  carries the dropped-stage section
  that records the retirement of the non-CUDA backend (retired 2026-08-29; the section
  landed with the phase-2 stage plans 11–15 and the master renumbering on 2026-08-30).
  **Practical consequence for Stage 10 specifically: none** — Stage 10 is CPU-path
  SCF/functional wiring, not a backend concern (that is Stage 11's).
- **niedoida relevance: directly load-bearing again** — see the niedoida check below.

---

## The load-bearing prerequisite: the SCF loop's energy formula is hardwired to HF, not overridable

The master plan's original Stage 10 outline said RKS/UKS integration means "Wiring
Stage 9's Exc/Vxc into the existing `FockBuilder<Derived>` CRTP driver alongside the
J/K terms — the driver's own design notes … already name this as the intended
landing point." **This was optimistic on two counts, both confirmed by direct
inspection:**

### The `FockBuilder<Derived>` CRTP does not exist — it is explicitly deferred

`scf/include/qcx/scf/rhf.hpp`'s own module-level doc comment states that the loop steps
"map one-to-one onto the future `FockBuilder<Derived>` hooks - **the CRTP lands when
UHF/DFT make the hook set real**, and it reuses these steps unchanged." RHF and UHF today
are plain free functions (`RunRhfScf`, `RunUhfScf`), not a CRTP template hierarchy (CRTP: the
curiously recurring template pattern, a C++ idiom for compile-time polymorphism). So
**this stage is the moment the CRTP is supposed to actually get built**. It is not something
to "wire into". It is something to design and land. This is a scope correction to the master
plan: its citation of the architecture document's `scf` design notes was accurate about
intent, just early about state.

### The existing `FockBuilderFn` seam only overrides Fock construction, but the total-energy formula is separately hardwired and HF-specific

There **is** a real, existing, working seam. It is `scf/include/qcx/scf/rhf.hpp`'s second
`RunRhfScf` overload, documented as the architecture's `scf`-seam callback, the
`FockBuilderFn` seam the SCF-seam record introduced. A caller-supplied `FockBuilderFn` (a
`std::function<qcx::Result<Eigen::MatrixXd>(const Eigen::MatrixXd& density)>`)
already lets `driver` (or a test) substitute the Fock matrix each iteration. That is
exactly how the existing direct/RI-J (resolution-of-the-identity) Fock builders get wired in
today, since `scf` cannot link `integrals` (module DAG).

**But the total-energy computation is a separate, private path that this seam does
not touch.** `scf/src/rhf.cpp` defines `ComputeElectronicEnergy(...)`. It is called
unconditionally, regardless of which `FockBuilderFn` was supplied, and it computes the
HF-specific trace identity `electronicEnergy = 1/2 Tr[D(H+F)]`.
`scf/include/qcx/scf/density_energy.hpp`'s own doc comment on
`RhfDensityEnergy::electronicEnergy` confirms this, stating the same formula explicitly.
`scf/src/uhf.cpp` has the identical pattern: a private `ComputeUhfElectronicEnergy`
computing `1/2 Tr[D_a(H+F_a) + D_b(H+F_b)]`.

**This formula is not generically correct. It is a special identity that only holds
because HF's Fock matrix has the specific bilinear form F = H + J[D] - K[D]/2.** A
KS-DFT Fock matrix has the form F = H + J[D] + Vxc[D]. Critically, **Exc[D] is
not, in general, recoverable as ½Tr[D·Vxc[D]]** the way the exchange energy is
recoverable from K for HF, because Exc is a generically nonlinear functional of the
density, not a quadratic/bilinear one. **Composing a `FockBuilderFn` that correctly
returns F = H + J[D] + Vxc[D] would converge the SCF iteration to the right KS
density, because Fock diagonalization only needs a correct Fock matrix. But
`HfResult::totalEnergy`/`electronicEnergy` would silently report the wrong number**,
computed via a formula that does not apply to what was actually built. This is exactly
the class of plausible-looking-but-wrong bug this project's own bug log and the RHF
starting-guess record show real vigilance about: a genuinely load-bearing correctness
gap, not a hypothetical one.

### What the correct formula actually needs, and niedoida's precedent

niedoida's `PureKSFockMatrixGenerator::electronic_energy()`
(`core_kit/include/core_kit/fock_matrix_generator.hpp:1558-1568`) computes:

```
E_elec = Tr[P · (H_core + 0.5·J[P])] + Exc[P]
```

Here `Exc[P]` comes **directly** from the XC integral engine's own grid-quadrature
energy computation (`m_xc_integral_engine->energy()`), never derived from a trace of
Vxc. This confirms the qcx-side gap concretely and gives a correct reference formula:
**the SCF loop needs Exc as its own directly-supplied quantity, not something
recoverable from the Fock matrix alone.** The existing `FockBuilderFn` signature,
which returns only a Fock matrix, cannot carry this. It needs to change shape, or be
paired with a second callback.

---

## niedoida check — the RKS/UKS engineering pattern, what generalizes vs. what does not

Beyond that energy-formula precedent, the broader architecture is useful design
reference. It is not code to copy: the same "port the algorithm, not the code" boundary
applies here as in every prior plan in this family.

- **`core::QuasiOneElectronIntegralEngine`** is the abstraction `PureKSFockMatrixGenerator`
  and `HybridKSFockMatrixGenerator` both hold. A Fock-matrix-generator class is
  *composed* with an XC-engine implementation, rather than the SCF loop itself
  branching on method type. This maps onto qcx's own module boundary naturally: the
  composition happens in `driver` (where `WireRhfFockBuilder`/`MakeRhfFockBuilder`
  already live, per the composition-placement decision below), not inside `scf`. `scf`
  stays method-agnostic, same as niedoida's Fock-matrix-generator hierarchy keeps the
  underlying SCF *iteration* logic shared across HF/pure-KS/hybrid-KS variants.
- **`HybridKSFockMatrixGenerator` vs. `PureKSFockMatrixGenerator`** are two distinct
  classes in niedoida (both implementing the same generator interface), rather than
  one class with a hybrid-fraction parameter defaulting to zero. This is worth a genuine
  design choice for qcx rather than assuming either shape — see the additive-seam
  decision below.
- **What does NOT generalize directly:** niedoida's classes own their own P
  (density)/H access via a `System`/`shared_ptr` object graph very different from
  qcx's `Eigen::MatrixXd`-and-free-function style. The *energy-formula shape* is the
  transferable part, not the class structure around it.

---

## Decisions

### How to generalize the SCF loop — decided: extend the existing seam additively, don't replace it yet

**Two options were weighed.** Build the full `FockBuilder<Derived>` CRTP now, matching
the architecture document's `scf` design notes and rhf.hpp's own "the CRTP lands when
UHF/DFT make the hook set real" comment literally. Or extend the existing free-function
`FockBuilderFn` seam minimally to also carry an energy term, leaving RHF/UHF's
free-function shape alone.

**Decided: extend the seam additively — a paired energy-contribution callback, not a
CRTP rewrite, for this stage.** Reasoning:

- **This project's own established pattern favors additive, non-breaking evolution
  over rewrites.** `RunRhfScf` already carries two overloads (supermatrix and
  `FockBuilderFn`) rather than deprecating the first when the second landed. The
  atomic-orbital (AO) space symmetry blocking for the diagonalization was added as an
  optional parameter, not a new function. A CRTP rewrite of RHF/UHF now would touch
  code well outside this stage's actual scope (Stage 10 is RKS/UKS, not "refactor HF").
- **The minimal fix is narrow and well-defined.** Introduce a second callback
  alongside `FockBuilderFn` — call it `EnergyContributionFn` — returning whatever
  energy term the density-dependent Fock contribution isn't capturable via the trace
  formula (Exc[D] for the XC case; zero/absent for plain HF, preserving today's
  behavior exactly). Thread it through a new `RunRhfScf`/`RunUhfScf` overload
  that uses `Tr[D·(H_core + 0.5·J[D])] + energyContribution` (the niedoida-derived
  formula above) instead of the private HF-specific trace identity, when the new
  overload is used. **The existing overloads are untouched** — HF callers see no
  change.
- **The full CRTP is not being ruled out. It is being deferred**, on the grounds that
  building it
  prematurely, before a second real consumer (Stage 11's GPU path, or
  meta-GGA/double-hybrid's eventual needs) has clarified what the hook set actually
  needs to look like, risks designing the wrong abstraction. This mirrors this
  project's own recorded pattern of deferring generalization until a second concrete
  need justifies it. Track B's Morton-ordering Phase-0 NO-GO is a similar
  "don't build the general thing speculatively" precedent.

**This was a real, disputable call.** It is recorded as its own additive-seam decision
record, not settled by the plan's own reasoning. A reviewer preferring the CRTP now was a
legitimate alternative. **That record notes two places where this plan's prose and the
landed code diverge, and the code is authoritative.** The first: the additive-seam
decision names ONE new callback where the seam needs **two companions**. The second: the
`FockBuilderFn`-seam finding's `rhf.cpp:85` anchor now names a different function (the
line has moved).

### Where the RKS/UKS composition happens — decided: `driver`, matching the existing pattern exactly

`driver/src/run_driver.cpp` already has `WireRhfFockBuilder`/`MakeRhfFockBuilder`.
That is the existing place where `integrals`' direct/RI-J Fock builders get composed
into a `FockBuilderFn` closure, because `scf` itself cannot link `integrals` (module DAG). The
RKS/UKS composed builder — J[D] (scaled by the hybrid exact-exchange fraction, or full
for pure functionals) plus Vxc[D] from the XC path — is architecturally identical:
composed in `driver`, which already depends on `integrals`, and once Stage 9 lands,
reaches the XC side through `qcx-grid` too. The `excgrid` repo is a standalone tree
OUTSIDE the module DAG, as the excgrid re-shape placed it, so it is an ordinary library
link into `grid`, not a sibling module edge under `scf`. The paired
`EnergyContributionFn` (the additive-seam decision) is composed alongside it, returning
the XC path's own `Exc[D]` output.

### Schema extension — decided

`io/include/qcx/io/run_input.hpp`'s `MethodType` enum had only `kRhf`/`kUhf`. Add
`kRks`, `kUks` (ROKS deferred — see the scope-boundary decision). Functional selection
needs its own new field: a functional *name* string, resolved against Stage 9's
functional coverage list. It must not be an enum, which would drift with repo releases.
**Landed:**
the enumerators at `run_input.hpp:60-61`, the `functional` field at `run_input.hpp:164-165`
— deliberately UNRESOLVED at parse time.

### Builder-combination whitelist — decided: follow the existing `ValidateCombination` pattern exactly, don't try to support everything day one

`driver/src/run_driver.cpp`'s `ValidateCombination` already rejects
not-yet-wired combinations up front (e.g., UHF is restricted to `fock_builder = "direct"`
only, "the per-spin adapters of the other builders are untested," explicitly rejected
rather than silently substituted). **RKS/UKS follows the identical pattern**: wire only
the one Fock-builder path with the clearest existing precedent for correct J/K
composition, and explicitly reject every other `method`/`fock_builder` pairing via the
same up-front-rejection mechanism, rather than attempting full coverage in Stage 10's
first pass. **Landed as the direct-default path** (and the whitelist has since widened to
three further families — see the module-bootstrap section's landed shape, and the
integration sub-stage above).

### Scope boundary — decided: RKS and UKS land in Stage 10; ROKS is explicitly secondary

This matches the master plan's own original framing ("ROKS as a second, narrower
variant"): Stage 10's actual deliverable is RKS + UKS. ROKS needs its own
constrained-UHF-like treatment (a single set of spatial orbitals with different
alpha/beta occupations). That is architecturally closer to a UHF variant than to a new
Fock-builder composition question, so it is worth its own scoping pass once RKS/UKS land
and the `EnergyContributionFn` mechanism (the additive-seam decision) has a second real
consumer to validate against, rather than designing it speculatively now. **ROKS remains
unlanded, and no `MethodType` enumerator exists for it** (ruled out of the deliverable,
2026-09-13).

---

## Sub-stage breakdown

### The `EnergyContributionFn` mechanism and the new `RunRhfScf`/`RunUhfScf` overloads

**Delivers:** the additive-seam mechanism — a new callback type and a new overload of both
`RunRhfScf` and `RunUhfScf` that uses `Tr[D·(H_core + 0.5·J[D])] + energyContribution`
instead of the private HF trace formula, with the existing overloads (and their
callers) completely unchanged. This is pure `scf`-module work, with no
`excgrid`/`integrals`
dependency. It is testable with a synthetic `energyContribution` callback (e.g., a
constant, or a hand-computed value) before Stage 9's actual XC output exists.

**Gated by:** nothing new — Stage 9 doesn't need to be finished for this work.

**DONE (2026-09-13).** `EnergyContributionFn` at `scf/include/qcx/scf/rhf.hpp:185`, the
third overload at `rhf.hpp:305`. The HF callers are unaffected **by construction**:
`rhf.cpp:918` and `rhf.cpp:934` forward `nullptr, nullptr, nullptr` for the three KS
callbacks, so every existing HF test exercises the null-contribution path. The regression is
pinned by `ScfSeamTest.HfShapedSeamReproducesTheSupermatrixPath`
(`scf/tests/seam_test.cpp:592`),
which names its baseline in its own comment at `seam_test.cpp:601-603`.

### Schema extension

**Delivers:** `MethodType::kRks`/`kUks` (the schema-extension decision), the new
functional-selection field, and the `ValidateCombination` whitelist entries (the
builder-whitelist decision) rejecting every unwired method/builder pairing explicitly.

**Gated by:** nothing technically, but naturally follows the seam overloads since the
schema needs somewhere for the new method type to actually dispatch to.

**PARTIAL then DONE (2026-09-12: the io/driver slice, completed with the driver
composition).** The module-bootstrap edits landed ahead of the SCF work, so the schema
accepts the new methods while nothing can run them by accident:

- `MethodType` gained `kRks`/`kUks`. The parser accepts `"rks"`/`"uks"`, and its rejection
  message now
  names the whole set. The closed-shell multiplicity rule extends to `rks` (a restricted density
  carries no spin polarization, so a triplet request would run as a singlet and be reported as the
  state that was asked for). `ValidateCombination` refuses both methods up front.
- **The refusal is not a formality, and the reason is load-bearing for every future
  family.** The run path selects its method by EQUALITY: every site reads
  `isUhf = method == kUhf` and takes the restricted branch otherwise. So an unwired method name
  does not fail. It runs **Hartree-Fock** and reports the energy under whatever label the input
  carried. A DFT-labelled HF energy is a wrong scientific answer that looks exactly like a right
  one, and nothing downstream can detect it. **Rule, for every future family (ROKS, MP2,
  anything): the enum value and its refusal land in the same commit.** The stronger fix is filed
  separately: an exhaustive dispatch that refuses by construction, rather than relying on each
  author to remember.
- **Verified landed 2026-09-13:** 27 `kUnimplemented` refusals in `driver/src/run_driver.cpp`.
  The unwired-combination whitelist is the builder-whitelist decision's, landed with the driver
  composition.

### Driver-side composition

**Delivers:** the RKS/UKS analog of `WireRhfFockBuilder`/`MakeRhfFockBuilder` (the
composition-placement decision) — composing `integrals`' J[D] (and K[D] for the hybrid
exact-exchange fraction) with the XC path's Vxc[D] into a single `FockBuilderFn`, and
its Exc[D] into the paired `EnergyContributionFn`. This is where Stage 9's `excgrid`
repo gets its first real consumer.

**Gated by:** the seam overloads, the schema extension, and Stage 9 — this work is the
actual integration point between the two stages.

**DONE (2026-09-13; the composition, then the lift that followed it, with
the reach test in the same commit).**

- **What landed.** `driver/src/internal/ks_composition.hpp` composes the integrals module's
  direct-family Fock halves (`buildCoulombOnly` → `H + 2J(rho)`, `buildExchangeOnly` → `H − K(rho)`,
  both at the SPATIAL density) with Stage 9's `qcx::grid::XcGridEngine` into the three callbacks
  the seam consumes (Fock, Coulomb, energy contribution). This is the composition the seam-overload
  work predicted was necessary, because `1/2 Tr[D(H+F)]` does not survive a Kohn-Sham Fock. The engine's
  potentials are `dE/dD_s`, so the restricted consumer halves the spin sum
  (`EvaluateScreened(rho, rho)` at `rho = D/2` IS `EvaluateClosedShellScreened(D)`). All four arms
  are wired: RHF-lean, RHF-machinery, UHF-lean, UHF-machinery.
- **The module-bootstrap builder whitelist landed with it, as this plan said it should, and has
  since widened past the one family.** A Kohn-Sham run is admitted on the families whose builders
  expose the `J[D]` the energy seam contracts separately: the direct family (and its
  within-family `lean` member), the composed fast-multipole builder `qfmm`, and the two
  resolution-of-the-identity families `ri_j_link` and `ri_jk`. **What still refuses is the device
  families** (`fock_builder = "gpu"` / `"gpu_split"`), whose builder genuinely fuses J and K
  inside one `BuildFock`: one screening pass, one kernel launch, J and K adding into the same
  buffer, so a composition would need two calls and double the builder's whole cost. **The
  `ri_j_link` disk rungs refuse as well** (`ri_tensor_mode = "disk"` or the force key
  `[diagnostics] force_disk_ri = true`), because the storage-module disk builder composes one
  fused Fock and exposes neither half. The `properties.fukui` combination is refused too (its N±1
  species run through the direct-UHF runner, i.e. Hartree-Fock densities beside a Kohn-Sham
  parent).
- **The refusal came off LAST, and that ordering was the acceptance criterion, not a preference.**
  While the composition was being assembled, `ResolveScfPath`'s two `case` labels were the only
  thing standing between an `rks`/`uks` request and a run of plain Hartree-Fock under a DFT label.
  That is the exact defect class the schema-extension work describes. They changed only after 12
  `KsCompositionTest` run-layer tests were green at the seam AND the end-to-end driver pairs
  (`DriverPinTest.RksSlaterH2…` / `UksSlaterH2…`) were green through both builder families: same
  fixture, same `[scf]` tolerances, one `[method]` body away from the Hartree-Fock run they must not
  reproduce. A lift that failed those tests was to be reverted before anything was committed.
- **Measured (this machine, Release, `MKL_THREADING_LAYER=SEQUENTIAL`).** H2/STO-3G, R = 1.4 bohr
  (`0.74084809526419992` Å), `functional = "slater"`, the SCF convergence defaults (1e-8 / 1e-6, no
  `[scf]` block): **RKS = UKS = −1.025009958088 Ha**, 2 iterations, converged. That value is
  identical across the lean and the machinery member, and across the 1e-10-screened and the
  dense (`0.0`) tolerance.
  The same fixture's RHF is −1.1167143252, so the Kohn-Sham total sits 9.17e-2 Ha away. **This is a
  PIN, not a cross-package validation**: no external reference computed it, and the end-to-end
  validation work is where that belongs. The oracle is not the blocker: pyscf (the Python
  quantum-chemistry package used here as the reference) 2.14.0, the version
  `excgrid/requirements-verif.txt` pins, is present in WSL and absent on the Windows side,
  because pyscf ships no Windows wheels. So the end-to-end validation work waited on the qcx side
  of the cross-check, not on pyscf.

### Convergence behavior re-validation

**Delivers:** confirmation (or a fix) that DIIS/CDIIS acceleration
(`scf/include/qcx/scf/diis.hpp`) behaves correctly on DFT's different numerical
profile: grid-related energy/gradient noise that HF's exact-integral Fock matrix
doesn't have. (DIIS/CDIIS is the extrapolation scheme that accelerates SCF convergence by
mixing the previous iterations' error vectors.) This is not designed in detail here. It is
flagged as its own real sub-stage rather than assumed to be a non-issue.

**Gated by:** the driver composition (needs an actual RKS/UKS run to validate convergence
behavior against).

**Every convergence expectation here is pinned on the baseline the RHF energy leg going
live established.** That landing (2026-09-12, the change that made the RHF energy leg live)
MOVED EVERY EXISTING RHF RESULT, because before it that leg was INERT: 1e-3, 1e-8 and
1e-10 gave bit-identical RHF results, because the loop booked `previousTotalEnergy` before the
gate read it. At the shipped defaults the walk now goes past 9 iterations, so converged
energies and iteration counts shifted repo-wide (C4H10/def2-SVP 9 → 15, +3.615e-06 Ha;
`docs/qcx-run-schema.md`'s correction paragraph for the reopened RHF energy leg
carries the measured set). See "Baseline-sensitive expectations" below for what this
means for each sub-stage's numbers.

**DONE 2026-09-13 — the deliverable is CONFIRMATION, and no DIIS/CDIIS code changed.**
The instrument is `scf/tests/rks_convergence_probe_test.cpp` — deliberately a TEST rather than a
throwaway probe, so the printed numbers ARE this record and the assertions are the
invariant that survives a re-run on another machine. Every row below: H2O/STO-3G at the fixture
geometry, grid (75,302) unless stated, `MKL_THREADING_LAYER=SEQUENTIAL`, Release, this machine.

**The measurement, three parts:**

- **Control, `svwn` at the SCF convergence defaults** (1e-8 / 1e-6,
  `rks_convergence_probe_test.cpp:445`): converged in 6
  iterations, E = −74.731860216374, achieved ΔE = **~3.9e-12** against the 1e-8 energy leg and
  achieved rms ΔD = **6.904e-07** against the 1e-6 density leg. So **the DENSITY leg is the binding
  one**. The achieved ΔE is a last-iteration quantity, so its third digit moves between runs:
  3.894e-12 at the probe's earlier measurement, 3.865e-12 at the run recorded here. At either value
  it is **0.000 of the
  tolerance**, which is where the conclusion lives.
- **Tolerance sweep**, 3 energy tolerances × 3 density tolerances = 9 arrangements
  (`rks_convergence_probe_test.cpp:494`): every
  arrangement converged, iteration counts **5, 6, 7, 6, 6, 7, 6, 6, 7**. The **density leg binds in
  8 of 9**; the energy leg binds at **exactly one**, the 1e-10 energy against a LOOSENED 1e-4
  density.
  (The vector is quoted from the artifact, not from a message: two independent probe runs printed
  position 3 as 7.)
- **Grid resolution** (`rks_convergence_probe_test.cpp:535`): the same run at (75,302) and
  (150,434) gives E = −74.731860216374
  and −74.731861885189, so **ΔE = 1.669e-06 Ha**. The density-leg crossing moves by **~3.8e-12**
  (3.78e-12 at the earlier measurement; 3.865e-12 here). The
  rms ΔD prints identically at both grids (**6.904e-07**, 0.690 of the 1e-6 leg), so what moves is
  **0.000 of the density tolerance**. Both converged, both binding on the density leg.

**The finding this sub-stage exists to state.** Grid noise enters the ENERGY (Exc is
quadrature-evaluated), and the energy leg does not bind. So **grid noise cannot reach the stop
through the energy leg at all**. It reaches it only through the **density** leg, by moving Vxc and
hence D. The grid-resolution measurement is exactly that: the grid moves the energy by 1.7e-06 Ha
and the stop by 4e-12. It is structural, not an accident of this fixture: near the fixed point E is
QUADRATIC in D, so a 1e-8 energy tolerance corresponds to a density tolerance of order 1e-4 and the
energy leg is structurally the LOOSER of the two. **Which leg binds is decided by
the tolerance ARRANGEMENT, not by the molecule**, hence the sweep rather than a molecule search.
**DIIS/CDIIS behaves: the walk converged on every arrangement tested and never stalled on grid
noise.** The pre-fix run of the same probe was 6/6 green in 36.6 s.

**The defect that surfaced alongside it, and belongs in this record.** The hybrid the probe carried
(`b3lyp`) was **wrong by 5.953 Ha**: `−81.228233582343` against pyscf `b3lyp5`'s −75.275066425621.
Mechanism, `excgrid/src/kernels_registry.cpp`: the registry stores **full** kernels while its hybrid
weights came from published **correction**-form formulas. `0.80 E_x^LSDA + 0.72 ΔE_x^B88`
multiplies the B88 *correction*, but `Becke88Exchange` is the full B88, which already contains the
LSDA exchange. Folded against a full kernel the Slater weight is `0.80 − 0.72 = 0.08`, exactly as
libxc (the exchange-correlation functional library) writes the identical recipe. This was recorded
as the decision on the hybrid
weights measured against the full kernels. The fix landed first, then
the probe's own update and the new pin. The hunt's record is
`.claude/lane-status/archive/ks-hybrid-exchange-hunt-lane.md`, which carries the
owner's confirmation of the pin move and the class-guard ruling that follows from it. After
the fix: `b3lyp` −75.275063845848, **gap vs pyscf +2.580e-06**; `bhandhlyp`
**+1.782e-06**; `pbe0` unchanged (+1.623442e-06 — bit-identical). The probe is **8/8 green** after it.

**The pin's tolerance is derived from a floor measured in-run, not imported.** The anchors are
`scf/tests/rks_convergence_probe_test.cpp:749`, `kGridFloorTolerance = 1e-05` at
`rks_convergence_probe_test.cpp:763`, and the floor
evidence at `rks_convergence_probe_test.cpp:738-748`. The largest qcx-vs-pyscf gap for any
functional both codes implement
correctly is **2.829e-06** (`becke88`), and the probe's own two-grid shift is 1.669e-06; the
reference script's refinement adds 1.15e-07…3.5e-07. So the floor is ~3e-06 and 1e-05 is the
smallest round tolerance above it with real margin, **six orders below the 5.95 Ha defect it
guards**, so the slack admits nothing.

**Two residuals are NOT fixed, and are named open defects rather than omitted.** `b3p86` keeps a
**0.146 Ha** residual against libxc 403, with **no attribution to a code site**. Its Slater error
class is gone. What remains points at the P86 correlation *definition*, itself variant-sensitive
inside libxc. That is a hypothesis, not a finding. And `mpw1pw91` is **unverified, not
known-wrong**: no
reference was obtainable, and "the folding rule cannot apply to it" is not "it is correct". The
owner ruling recorded with that decision makes both **named open defects**, to be decided later and
neither fixed nor refused by name now. Their open-defect entries — the `b3p86` residual and the
unverified `mpw1pw91` — belong to another workstream, and are deliberately not duplicated here.

**What this does NOT license.** One molecule, one grid, one LDA functional (`svwn`) plus the
registry hybrids the pin carries. The tolerance sweep is `svwn` alone. It confirms that DIIS is not
the obstacle on a real DFT walk. It is not a general certification of the Kohn-Sham composition,
which is the end-to-end validation work's separate and narrower claim.

### End-to-end validation

**Delivers:** the first real RKS/UKS energy computed end-to-end, cross-checked
against Stage 9's own verification harness at the *whole-SCF* level
this time, not just the isolated Exc/Vxc-at-a-point level Stage 9's own harness covers.
That harness is `pylibxc` point checks plus the existing pyscf full-SCF channel.

**Gated by:** every earlier piece of work — the seam overloads, the schema extension, the
driver composition and the convergence re-validation.

**The reference side, landed.** `tools/whole_scf_reference.py` (at `excgrid/tools/` when it first
landed; moved to `tools/` on 2026-09-17, since excgrid consumes nothing in it) runs the
whole-SCF channel the plan names (`dft.RKS`), complementary to
`excgrid/tools/verify_pyscf.py`'s isolated point checks. H2O/STO-3G at the fixture geometry,
`unit='Bohr'` asserted back out of the built `mol`, all rows converged in 6 iterations:

| qcx functional | pyscf code | E at (75,302) | E at (150,590) | grid shift |
|---|---|---|---|---|
| `svwn` | `svwn` | −74.731862824901 | −74.731862472984 | 3.5e-7 |
| `b3lyp` | `b3lyp5` | −75.275066425621 | −75.275066310289 | 1.15e-7 |
| `pbe0` | `pbe0` | −75.245543202489 | −75.245542978312 | 2.24e-7 |
| `b3lyp` (naive mapping) | `b3lyp` | −75.312350620997 | −75.312350504993 | 1.16e-7 |

Two numbers a comparator must carry. **The grid-refinement shift is the floor**: 1.15e-7 to
3.5e-7 Ha for any qcx-vs-pyscf comparison at the default grid, so a tolerance below
~4e-7 measures the grids, not the implementations. And **the `b3lyp` row is a trap worth
0.037284195376 Ha (37.3 mHartree)**: the excgrid registry composes `b3lyp` with **VWN5**, while
libxc id 402 — what pyscf resolves `b3lyp` to — is **VWN_RPA**, so the matching pyscf code is
`b3lyp5`. A naive `mf.xc = 'b3lyp'` would disagree with qcx by five orders more than the grid
floor, and that disagreement is **not** a qcx bug.

**DONE 2026-09-13: the qcx side of this cross-check.** The lane record is
`.claude/lane-status/archive/stage10-5-crosscheck-lane.md`
(the lane record's own commit). The binary `qcx.exe` was
rebuilt at 15:11:04 from the tree that
record names, with the repo's own
freshness guard reporting `stale: False`. Both runs are driver-level (`qcx run` on TOML inputs,
`.claude/tmp/stage10_5_crosscheck/{rks,uks}_svwn.toml`). All four inputs are the reference's own,
and the reference was **regenerated live** rather than quoted: `whole_scf_reference.py --nrad 75
--nang 302` printed `svwn = -74.731862824900`, reproducing the recorded row to 1e-12.

| | qcx | pyscf | Δ |
|---|---|---|---|
| RKS `svwn`, H2O/STO-3G, (75,302) | **−74.731860216318** (6 iters) | −74.731862824900 | **+2.609e-06 Ha** |
| UKS `svwn`, same | **−74.731860216318** (9 iters) | same reference | **+2.609e-06 Ha** |
| RKS − UKS | | | **1.28e-13 Ha** |

**The residual is attributed to the GRID by measurement, not assertion.** Pruning is
**refuted**: with `prune = None` (67952 points against the default's 43760) pyscf moves
**1.5e-09**. Under a common refinement to (150,434) the delta **shrinks 3.6×** to
**+7.276e-07**. An implementation difference would hold its value. And the mechanism is named:
qcx uses a **Murray-Handy-Laming** radial map, pyscf **Treutler-Ahlrichs** (printed in its own
JSON). So this comparison resolves agreement to ~2.6e-6 Ha and **no further**. That limit is
part of the record, not a footnote.

**Two findings were reported not fixed here, and both have since been closed.** **The grid now has
an input path**: a `[grid]` block in the run input carries the radial and angular point counts,
the partition's alpha and radial exponent, the pruning weight and the block target. The driver
hands them to the grid engine instead of taking the compile-time defaults, so the
enforcement-contract-class surface this finding named is closed. And **the run record now names
the method, the functional and the grid**: it carries them at the top level of the record
(`method`, `functional`, `xc_grid`), so the pairing no longer lives only in the command line that
wrote it.

**What this does NOT license:** only `svwn` (`c_HF = 0`) is cross-validated, on one molecule at
one grid. The hybrid/GGA composite's 5.95 Ha `b3lyp` gap that this run also exposed is a separate
defect, hunted separately and **fixed the same day**. It is recorded as the decision on hybrid
weights measured against full kernels, and the convergence re-validation's DONE record
carries it. This result must not be read as licensing the Kohn-Sham composition in general.

### Explicitly out of Stage 10's scope

ROKS (the scope-boundary decision); anything from Stage 9's own deferred list (meta-GGA,
double-hybrid's MP2 half, range-separated hybrids). Stage 10 wires in whatever functional
families Stage 9 actually delivered (that plan's functional coverage list: LDA/GGA/plain
hybrids), nothing more.

---

## Module bootstrap — the landed shape

The decision and sub-stage edits landed as follows. The pre-landing code sketches are
superseded by these files. See the additive-seam record for the two places the plan's prose
diverged from what landed.

- `io/include/qcx/io/run_input.hpp` — `MethodType` gained `kRks`, `kUks`
  (`run_input.hpp:60-61`), and the `functional` field is at `run_input.hpp:164-165`.
- `driver/src/run_driver.cpp` — `ValidateCombination` gained the DFT whitelist,
  mirroring the existing UHF-restricted-to-"direct" pattern: a Kohn-Sham run landed on the
  direct-default family with the other families refused, and `properties.fukui` is refused too.
  **The whitelist has since widened**: it admits the composed fast-multipole builder and the two
  resolution-of-the-identity families beside `direct` (and `direct`'s within-family `lean`
  member), and what still refuses is the device families and the `ri_j_link` disk rungs. The
  landed shape is recorded at the end of the integration sub-stage above.
- `driver/src/internal/ks_composition.hpp` — the composition itself (the driver-side
  composition work): the three callbacks the seam consumes.
- `scf/include/qcx/scf/rhf.hpp` / `uhf.hpp` — `EnergyContributionFn` (`rhf.hpp:185`) and
  the third `RunRhfScf` overload (`rhf.hpp:305`). **The additive-seam record notes that the seam
  needs two companions where the additive-seam decision names one.**

## Stage 10 exit checklist

- [x] The seam overloads: new `RunRhfScf`/`RunUhfScf` overload lands, existing
      overloads/callers completely unaffected (the regression test confirming identical HF
      results with a null/zero `EnergyContributionFn` is pinned against the baseline the
      RHF energy leg going live created, and names that baseline in the test). (Verified
      landed 2026-09-13: see the seam-overload DONE record for the anchors.)
- [x] The schema extension: `MethodType::kRks`/`kUks` exist. The functional-selection field
      is designed and landed. `ValidateCombination` rejects every unwired combination
      explicitly — no silent substitution. (Verified landed 2026-09-13: see the
      schema-extension DONE record.)
- [x] The driver-side composition: `driver`-side RKS/UKS composition lands, consuming
      Stage 9's `excgrid` for the first time end-to-end. (Landed 2026-09-13 — see the
      driver-composition DONE record.)
- [x] The convergence re-validation: DIIS convergence behavior confirmed (or fixed) on at
      least one real DFT test case. (Confirmed 2026-09-13, **no DIIS/CDIIS change** —
      `scf/tests/rks_convergence_probe_test.cpp`, 8/8 green: at the SCF convergence
      defaults `svwn`/H2O/STO-3G stops on the DENSITY leg. Achieved ΔE is ~3.9e-12 (0.000 of
      the 1e-8 energy leg) and rms ΔD is 6.904e-07 against the 1e-6 density leg. The
      density leg binds in 8 of the 9 tolerance arrangements. The
      (75,302)→(150,434) refinement moves the energy 1.669e-06 Ha and the stop only
      ~3.8e-12 (0.000 of the density tolerance). See the convergence re-validation's DONE
      record, which also carries the 5.953 Ha hybrid defect found alongside it and the two
      residuals left as named open defects.)
- [x] The end-to-end validation: an RKS and a UKS run cross-validated against pyscf for at
      least one molecule and one functional from Stage 9's coverage list. (Done 2026-09-13 —
      H2O/STO-3G `svwn`, both methods −74.731860216318 Ha against a live pyscf
      −74.731862824900; Δ +2.609e-06 attributed to the grid by measurement. See the
      end-to-end validation DONE record.)
- [x] The phase status summary updated (`docs/phase2/steps_summary.md`) — a pre-commit
      check enforced this at the time. (Done 2026-09-13:
      the phase-local row was generator-rendered, with the
      round-trip verified byte-identical, and the global status file's block for the additive-seam
      record carried a dated correction beside the sentence it corrects rather than a silent
      overwrite. **This is the stage's last box: the exit checklist is complete.**)
- [x] A decision record written for the additive-versus-CRTP call — genuinely
      disputable, worth a reviewer's explicit sign-off, not just this plan's own
      reasoning. (The additive-seam record, 2026-09-13, is
      `.claude/lane-status/archive/stage10-2.1-decisions-entry-lane.md`, two commits: the
      decision record itself and the lane record that carries its anchors. The entry records
      the two places the plan's prose and the landed code
      diverge: the additive-seam decision names ONE new callback where the seam needs two
      companions, and the `FockBuilderFn`-seam finding's `rhf.cpp:85` anchor now names a
      different function.)
- [x] Before this stage is picked up: re-verify the OpenCL/SYCL removal above is
      actually reflected in the repo, and update the Phase 2 master plan's Stage 12
      accordingly. (Both halves verified 2026-09-13 at the then-current revision — see the scoped
      evidence in the opening checks. The master plan's Stage 12 slot is
      renumbered and carries the dropped-stage section for the GPU-seam retirement, landed
      with the phase-2 stage plans on 2026-08-30.)

---

## DRAFT — amendments from the linear-scaling DFT architecture and sparse-SCF consults (2026-09-08, pending the verify-first pass)

**Status: DRAFT, appended only — nothing here overrides the ratified sections above.**
Source: the amendment map the linear-scaling DFT architecture consult produced
(`.claude/lane-status/archive/q056-linear-scaling-dft-answer.md`), the SCF ladder the
sparse-SCF consult produced (`.claude/lane-status/archive/q057-sparse-scf-answer.md`), and the
document-analysis pass's findings. These drafts still owe a verify-first pass over the
repository (the cost table, the CDIIS engagement-gate removal, the cost-table selection
heuristic) before any of it becomes ratified plan text.
**Every crossover/threshold number below is a LABELED ESTIMATE until the Phase-3 crossover
curves measure it** — data-before-defaults. None of them lands as a default from this text.
The verify-first pass returned its anchored verdicts and the corrections are
integrated below. Everything measurement-gated stays gated (τ_K, τ_S, the 1500/3000/5000-BF
ladder and the gap < 0.05 Ha dense-fallback trigger) until the Phase-3 measurement program's
own milestones pin them.

### The sparse-algebra layer: the DMT/SIS/EBT weight schemes with the growth protocol

The weight schemes the linear-scaling DFT architecture consult put forward — DMT/SIS/EBT, the
density-matrix / significant-interaction / error-based truncation criteria, with the mixed
criteria — are this stage's sparse-algebra layer. They are design input, not a Stage-10 landing:
they
land as **the screening increments**, where the growth protocol (the ΔD-monitored tightening
schedule: a loose mask early in the SCF, tightened on a schedule gated by the decaying
density-difference norm) becomes the increments' threshold schedule. Companion pieces of the
same layer:

- **The hybrid-exchange path**: the separate τ_K (ESTIMATE: τ_K = τ_D/10, ten times tighter
  than the density threshold τ_D) rides with the density-weighted exchange screening increment
  inside the direct path (LinK, per the user's ruling). τ_D itself sits inside the screening
  ladder the Phase 0 closure gates landed (kTight 1e-12 / kNormal 1e-10 / kLoose 1e-8; ESTIMATE
  band τ_S 1e-8..1e-10, the DEFAULT stays measured).
- **The Coulomb-path decision function** for the testable `selection_heuristic` path (NOT
  the default flow: the direct-default flip retired auto-selection from the default) is the
  landed cost table with its row set and its selection heuristic
  (CellKey/CostTableRecord, admission-first, MAD-scored, calibration protocol), extended
  with a DFT-era row set. There is no second estimator path: the driver memory-model
  re-anchoring's harmonization rule forbids one. Under the default flow, `fock_builder` absence
  resolves `kDirect` at
  every size regardless of any cost-table output (the direct-default flip). The cost
  table's extension has no default-path consumer until a future ruling reinstates one.
  Crossover numbers come from Phase-3 curves only.
- **Per the direct-default flip (2026-09-08)**: an absent `fock_builder` resolves `kDirect` at
  every size. RI-J/QFMM/GPU are explicit opt-ins. No crossover number flips the builder
  automatically.

### Spin-channel sparsity

The sparse-SCF answer's open item "spin polarization/open-shell sparsity" is folded into this
stage's UKS sparse design: **the alpha and beta truncation masks are independent**. Each
spin channel carries its own mask, its own weights, and its own thresholds. No forced union
of the masks. The union appears only at the deliberate, named points: the period-2
seed-fallback restart averages the two cycle-member densities on the UNION of their masks with
thresholds relaxed (τ/10), then re-tightens (see the truncated-DIIS ladder below). Cross-spin
terms are screened by the max of the two channels' weights (the certified-bounds pattern, the
per-element density rescreen's max-form precedent). The per-spin-mask seam is the same shape
as the UHF lean-seam design, so the two workstreams stay consistent.

### The SCF story: the truncated-DIIS ladder

- **The convergence sub-stage splits.** The existing-DIIS confirmation runs stay in Stage 10's
  convergence re-validation exactly as planned (that sub-stage's DONE record). The
  sparse/truncation-aware DIIS is an `scf`-module increment, sequenced AFTER the lean program
  releases `integrals` (~mid-Oct; the timing is an ESTIMATE). The convergence re-validation's
  wording should say so explicitly at pickup.
- **Why the sequencing is load-bearing, not just tidy — the concrete failure mode.** The
  direct-default flip's lean direct-path work carries its OWN energy-band pin (the H2O
  damped-walk −74.96292827 bit-identical on the k=1 path) and its own byte-identity surface,
  explicitly kept independent of the machinery-era pin anchors. A sparse-DIIS increment built
  against `integrals/`'s current shape, landed before the lean program's own `integrals/`
  changes settle, would pin its own bit-identity contract against a still-moving Fock-builder
  surface. That is the two-independently-evolving-surfaces collision the direct-default flip's
  seam contract exists to keep apart. Land after the lean release. Pin once.
- **The ladder, as design input** (all thresholds LABELED ESTIMATES): sparse DIIS mandatory
  beyond 1500 BF; OT/trust-region beyond 3000; PCG as the large-N default beyond 5000; the
  Lanczos frontier gap estimator with the dense fallback when the gap < 0.05 Ha.
- **The per-mask protocol**: sparse Fock → truncated error vector → sparse DIIS (the P_n
  masking, the 8-vector subspace, the coverage/coalescence staleness rules, the
  P_common-restricted B-matrix solve) → update → the lag-k watchdog → the level-shift rung →
  the two-cycle restart.
- **The measured switch triggers** (two of those four signals required before any switch): the
  B-matrix rank collapse, the idempotency-error growth, the coverage-ratio drop, the
  non-contracting error norm. **Precedence rule, stated explicitly: when the structural signals
  and the size heuristics disagree, the structural signals win.** A B-matrix rank collapse
  observed well below the 1500-BF estimate switches the path regardless of size (the
  efficiency-order rule). The precedence rule governs WHICH signal decides, not the numbers:
  the 1500/3000/5000-BF ladder and the gap < 0.05 Ha trigger stay ESTIMATES.
- **Composition with the landed stack.** The DIIS subspace is cleared on every Fock-altering
  event (level shift, restart). The dense pins stay byte-stable: the CDIIS gate the
  engagement-gate removal landed (unconditional from iteration 2 onward, the lag-k watchdog,
  the shared level-shift seam) and the period-2 seed-fallback averaging restart (the parity
  detector's measured basin escape: the two cycle-member densities averaged, history reset).
  The sparse variants are NEW paths behind their own switches. The dense path is untouched.
- The sparse-SCF answer's own open items (the common-intersection DIIS weakness, the McWeeny
  retraction electron-number limits, the adaptive preconditioner factor, RI-J/QFMM noise
  interacting with sparse error vectors, linear-dependency handling, the EBT interplay, the
  dense-fallback restart-from-sparse-density question, the mask data structures) fold into
  the `scf` increment's TODO — not into Stage 10.

### The double-hybrid seam ownership fix

The double-hybrid/range-separated seam into `correlation` was orphaned scope. The master plan's
Stage 10 scope says the seam "is defined here". The Stage 9 plan's own
double-hybrid section says it "can land in Stage 9/10". Stage 10's explicit-out list excludes
it, and no sub-stage breakdown carries it. **Ownership assigned here: the driver-side
composition work owns the seam DEFINITION** — a documented seam contract (how a future
correlation module supplies its energy contribution through the additive-seam
`EnergyContributionFn` pattern, and its density-dependence into the composed Fock) as a
deliverable of that work. The correlation-side implementation stays out of Stage 10 (Stage 9's
deferred list is unchanged, and only the interface contract moves in).

### Also from the document-analysis pass (fold in at pickup)

- The schema-extension decision's functional-selection field must be a **name string resolved
  against the pinned repo's coverage list**, not an enum — an enum drifts with repo releases.
- The builder-whitelist decision's whitelist entry: RKS/UKS on the direct-default path —
  widened since to the fast-multipole builder and the two resolution-of-the-identity families,
  with the device families and the `ri_j_link` disk rungs still refused.
- The additive `EnergyContributionFn` decision stays right as the interim — the
  linear-scaling DFT architecture amendments make the CRTP question post-lean, not now.
- Decision-record slots: re-derive "next free slot" at kickoff (as of 2026-09-08 the live
  ceiling was the direct-default flip's record, not the RI-J rung routing record).
