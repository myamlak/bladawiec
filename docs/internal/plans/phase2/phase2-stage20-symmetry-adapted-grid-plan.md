# Stage 20 (added 2026-09-22) — Symmetry in the Density-Functional Path: the Symmetry-Adapted Grid: Staging Record

**Status:** STAGING RECORD — **not** a coding-agent-executable plan. Same contract as Stage 16's,
17's and 19's files: the executing lane writes the detailed plan at kickoff, and this file is its input
and the phase's record of *why the stage exists and what it unblocks*.
**Owner ruling:** **TD1 taken — the wedge orbits out under the detected full group, not the Abelian
computational group** (see *Decisions taken*, with its trade and its failure mode). D2, D3 and D5
remain open; D4 ruled 2026-11-01 (reserve now, stage unstarted).
The first two blocks, and the measurement owed by block 0, are unaffected by D2–D5 and can start.
**Numbering:** added, no existing stage renumbered (the no-renumber rule Stages 16/17/18/19 were added
under). **Proposed position:** after Stage 19 and after Stage 9, and **before Stage 17** — see the
dependencies section for why the derivative layer cannot be written first.
**Repo-state:** authored 2026-09-22. Every claim below was read from the tree at that revision, and
every `file:line` was read there. `external/excgrid` and `grid/` were last edited by other lanes'
in-flight work at that revision; the grid claims below cite the committed files, whose line numbers
hold.
**Citation anchor:** `file:line` is this record's evidence for **what the tree does today**. The
quoted text beside each citation is the stable identifier where a line number may have moved.
**Numbers in this record:** the rotation shift (section 1), the symmetry breaking of equivalent atoms
(section 2) and the group-order reduction table (section 3) are **measured or exact**. **The
exchange-correlation time share is NOT measured** — section 3 records the attempt, the loaded machine
that refuted the clocks, and the counter the framework already computes and discards. **It is owed,
it is block 0, and no number in this record should be read as a speedup.**

---

## Why this stage exists

**A quantum-chemistry framework that exploits its molecules' symmetry everywhere except the one
place a density functional lives.** The symmetry module carries full-group character tables with
irrep dimensions and full-group-to-Abelian correlation data, a detector that recognizes 57 point
groups and reduces each to the largest of eight Abelian computational groups, and SALC construction.
The integrals module reduces the ERI work over symmetry-unique shell-pair classes. The SCF module
blocks and diagonalizes per irrep, with a guard that *measures* whether the Fock is adapted rather
than assuming it. And the exchange-correlation evaluation — the term that is the density functional
method, the term the whole DFT path exists to compute — **uses no symmetry at all:**

`grid/src/molecular_grid.cpp` builds one atomic grid per atom, at that atom's centre, and sums them:

> `for (std::size_t a = 0; a < atomCount; ++a)` … `auto atomic = AtomicGrid::Create(radialPoints, angularPoints, alpha, center);`

`grid/src/atomic_grid.cpp` scatters the angular directions from the Lebedev table into the global
frame with no orientation at all:

> `points.push_back({centerBohr[0] + r * p[0], centerBohr[1] + r * p[1], centerBohr[2] + r * p[2]});`

So **every atom carries the same angular orientation**, and the grid is invariant under exactly those
point operations that happen to lie in the octahedral group — the group that a Lebedev rule is built
to respect. For any other operation of the molecule's point group, the quadrature on one atom is not
the rotated quadrature of its symmetry partner.

**That is not only a missing optimisation. It is a live symmetry defect, and its size is
group-dependent, which is what the measurements below establish.** For the groups whose operations
all lie inside the octahedral group the defect is numerically zero; for the groups carrying a C3, C5,
C6, C7 or C8 axis — and for the icosahedral groups — it is a real quadrature error that breaks the
molecule's own symmetry in the quantities a gradient is made of.

## What the tree has today, layer by layer

Every row is the reading at this record's revision. The column that matters is the third one: the
degree of symmetry each layer actually uses.

| Layer | Symmetry used | Evidence |
|---|---|---|
| **Detection** | **Full.** 57 point groups recognized, including the linear C∞v/D∞h; every non-Abelian group is detected in full and **reduced to its largest Abelian subgroup** before any computation. | `symmetry/include/qcx/symmetry/point_group_name.hpp` — the `kPointGroupNames` table and `LargestAbelianSubgroup`, whose comment reads *"Verified against psi4's direct-detection semantics"*; `symmetry/src/detection.cpp`; `symmetry/include/qcx/symmetry/detection.hpp` (`SymmetryAnalysis::computational`, *"group reduced via LargestAbelianSubgroup"*) |
| **Character tables** | **Full group**, plus the eight Abelian tables. | `symmetry/include/qcx/symmetry/character_tables.hpp`, `symmetry/include/qcx/symmetry/full_group_tables.hpp` |
| **SALC** | General construction. **Atom-space, and deliberately not reused by the SCF blocking** — see the note in `scf/src/internal/symmetry_blocks.hpp`. | `symmetry/include/qcx/symmetry/salc.hpp`, `symmetry/src/salc.cpp` |
| **Integrals** | **Full, and further than the Abelian reduction.** The signed-permutation action of the computational group on the basis, the shell-pair classes, and the quartet **orbits** — one ERI block computed per orbit representative and expanded over the group. | `integrals/include/qcx/integrals/symmetry_reduction.hpp` — `SymmetryReduction`, `PairClass`, `ClassOrbit`, `BuildPairClasses`, `GenerateClassPairOrbits` |
| **Integrals, density-fitted (RI)** | **Full**, and the aux-orbit expansion is **opt-in and off by default**: the driver reads `method.ri_orbit_expansion` with `value_or(false)`. | `driver/src/run_driver.cpp` — the `orbitOrbitalReduction`/`orbitAuxReduction` wiring under `if (input.method.riOrbitExpansion.value_or(false))` |
| **Integrals, QFMM far field** | **None, and recorded as a negative rather than a gap.** | the master plan's QFMM arm: *"no zero to skip — 0 exactly-zero far-field interactions; 'by irrep' has no referent — `SymmetryReduction` carries signed permutations and a group order, no labels or characters"* |
| **Grid** | **None.** No orientation, no reduction, no wedge. | `grid/src/atomic_grid.cpp`, `grid/src/molecular_grid.cpp`, `grid/src/angular_grid.cpp` — the module contains no reference to symmetry of any kind |
| **XC evaluation** | **None.** | `grid/src/xc_grid_engine.cpp`, `grid/include/qcx/grid/xc_grid_engine.hpp` |
| **XC gradient** | **None.** The derivative path walks the same unreduced grid. | `grid/src/xc_gradient.cpp`, `grid/include/qcx/grid/xc_gradient.hpp` |
| **Density** | **A-posteriori, after convergence, and already the safe variant.** The full-group symmetrization `D_sym = (1/\|G\|) Σ_g A(g) D A(g)^T` is computed **once, after the loop**, and its **labels are kept and reported** in the run record — but the **symmetrized density it computes does not feed the energy**: `SymmetryLabels::density` has no consumer anywhere. **The placement is the reviewed-correct one** (see the note below), so this is not a defect to repair. | `scf/include/qcx/scf/symmetry_labels.hpp` (`SymmetryLabels::density`, *"Energies are NOT recomputed from it"*); `scf/src/rhf.cpp:584` — the call, and `:597` `result.symmetryLabels = *labeled;`; `scf/src/uhf.cpp:1003,1040,1041`; `scf/src/internal/symmetry_blocks.cpp` (`SymmetryLabelAndSymmetrize`) |
| **Full-group labelling** | **Already landed, and wider than the review assumed.** Every MO of a converged state is labelled by its full-group irrep, degenerate partners are canonicalized by diagonalizing the Fock inside the irrep subspace (skipped and *recorded* when the subspace straddles the aufbau boundary), an undetermined vector is reported as `"UNKNOWN"` rather than guessed, and an off-SCF-path entry point labels an arbitrary caller-supplied vector. | `scf/include/qcx/scf/symmetry_labels.hpp` — `SymmetryLabels`, `VectorLabel`, `LabelOutcome`, `kUnknownLabel`, `LabelVector`, `LabelVectors`; `scf/src/internal/symmetry_blocks.hpp` — `IsotypicProjections`, `ClassifyVectorLabel` |
| **SCF** | **The Abelian computational group.** AO-space symmetry blocking, a blocked diagonalization once per irrep, and — the part worth naming because it is unusual — a **guard that measures** whether the Fock is adapted to the group and falls back to the plain solve when it is not. | `scf/src/internal/symmetry_blocks.hpp` — `SymmetryBlocks`, `DiagonalizeFockBlocked`, `MeasureSymmetryAdaptation`, `kSymmetryAdaptationTolerance`; call sites `scf/src/rhf.cpp` and `scf/src/uhf.cpp` |
| **Response** | **None.** The module's only symmetry-adjacent words are "symmetric matrix" in the linear-algebra sense. | `response/src/response_gradient.cpp`, `response/include/qcx/response/response_gradient.hpp` |
| **Driver** | Wires the reductions into the builders and reports the labels; **reads none of them back into a computation.** | `driver/src/run_driver.cpp` — `BuildSymmetryReduction` call sites and `MakeRunSymmetry` |

**So the preliminary look is right about the grid and wrong about almost everything else.** The
framework exploits symmetry at detection, in the integral engine including the quartet orbits, and in
the SCF's blocking and diagonalization — and it already carries the full-group labelling stage and a
full-group density symmetrization, both of which the review that prompted this stage asked for as new
work. The gap is not "symmetry is absent". **The gap is one layer, and it is the layer DFT is.**

**One correction this record makes to its own earlier reading, and it matters because it changes what
the work is.** A first pass concluded that the symmetrization machinery was "computed and read by
nobody". That is not what the code says: `SymmetryLabelAndSymmetrize` **is** called, at
`scf/src/rhf.cpp:584`, and its result is stored as `result.symmetryLabels` for the run record. The
accurate and narrower statement is: **the labels are kept and reported; the symmetrized density the
same call computes does not feed the energy.** So the work is not "add symmetrization" — **it is
"decide whether anything should consume what is already computed."**

**And the existing placement is already the reviewed-correct one, which is worth recording as a
positive.** The tree symmetrizes **after convergence, not inside the loop** — the file's own comment
reads *"The full-group labeling stage (labels and the symmetrized density; nothing computed in the
loop changes)"* — and the review's precedent is exact: Gaussian's `DSymm` is opt-in **precisely
because** in-loop symmetrization moves the fixed point. **The framework already does the safe
variant**, so block 4 below is not a correctness repair; it is a decision about a consumer.

## The measurements this stage rests on

Three measurements, all taken with the shipped `qcx.exe` at this record's revision, **read-only
outside a scratch directory** (no source was modified). Each says how it was taken so it can be
repeated and, if it disagrees, corrected.

### 1. Rigid rotation moves the converged energy at the default grid, and the shift falls with grid density

**Method.** Converge a molecule; rigidly rotate the whole system by Euler angles (23°, 37°, 53°);
converge again with the identical input otherwise (same basis, functional, SCF tolerances, grid
settings, builder). The energy of an isolated molecule is invariant under rigid rotation, so the
difference is grid-orientation error. SCF tolerance `energy_tolerance = 1e-11`,
`density_tolerance = 1e-10`; all runs converged.

**Deltas (rotated − unrotated), Hartree**, RKS/PBE, 6-31G\*, `qcx run <file>.toml`:

| Molecule | 50/194 | 75/302 (**default**) | 100/434 |
|---|---|---|---|
| water, C2v | −4.084e-05 | +1.659e-05 | −5.089e-07 |
| water, distorted (C1) | +5.742e-05 | −4.404e-06 | −2.530e-06 |
| ammonia, C3v | +6.113e-05 | +3.128e-05 | −9.066e-06 |

**The reading.** At the **default** grid the orientation error is **1e-5 to 6e-5 Hartree**
(0.006–0.04 kcal/mol), and at the densest grid this build carries it is **5e-7 to 9e-6**. It falls
with grid density for a **C1** molecule exactly as fast as the quadrature error itself does, which is
the control: for a molecule with no symmetry there is nothing but quadrature error to measure. So the
grid's orientation sensitivity here is **ordinary quadrature error at the grid's own convergence
level**, not a separate non-converging defect.

**How this compares to the external review's figure.** The review cites Bootsma–Wheeler (2019), where
popular grids varied computed **free energies** by several kcal/mol with molecular orientation. That
is 100–1000× larger than what is measured here, and it is **not a contradiction**: a free energy is a
difference of two electronic energies plus a thermal correction computed from vibrational frequencies,
and frequency differences amplify a total-energy difference by orders of magnitude. **The two numbers
are of different quantities and the plan must not quote either as the other.** What this measurement
buys is the honest calibration: for this framework's **total energies** at its **default grid**, the
orientation sensitivity is a few times 1e-5 Hartree.

### 2. The grid breaks the symmetry of every point group that is not a subgroup of the octahedral group

**Method.** Converge the molecule with `[properties] xc_gradient = true` and compare the
exchange-correlation gradient on atoms the point group says are equivalent. The comparison is
within one converged run, so it is a pure symmetry test and no rotation is involved. RKS/PBE,
6-31G\*, `energy_tolerance = 1e-11`.

**Relative spread of |∂E_xc/∂R| over the equivalent atoms:**

| Molecule | Detected full group | Operations inside O_h? | 75/302 | 100/434 |
|---|---|---|---|---|
| H₂O | C2v (order 4) | **all** | 9.9e-15 | 5.6e-15 |
| CH₄ | Td (order 24) | **all** | 6.9e-15 | 9.7e-15 |
| NH₃ | C3v (order 6) | **no** (the C3 axis) | **5.05e-05** | **1.63e-05** |

**The reading, and it is the whole reason this stage is worth a stage.** For water and methane the
spread is machine noise — the grid respects those groups' operations exactly, and there is nothing to
fix. For ammonia it is **5e-5 relative at the default grid**, three orders above machine noise, and it
falls only to **1.6e-5** at the densest grid. In the ammonia run the mirror-related pair of hydrogens
agree to all twelve printed digits while the C3-related third differs in its sixth — which is the
mechanism showing itself: **the operation the grid happens to respect is respected exactly; the
operation it does not is broken at the size of the quadrature error.**

**And the same table is the group-class taxonomy the stage plans against.** The defect is present
exactly for the groups the code's Abelian reduction drops hardest — C3v → Cs (order 6 → 2), C6v →
C2v, D6h → D2h (24 → 8), Ih → D2h (120 → 8).

### 3. The exchange-correlation term's share of an SCF iteration

**The share is NOT measured, and the plan says so rather than estimating it.** The attempt and its
refutation are worth recording, because the second half is the plan's first instrument problem.

**Method attempted.** Water/6-31G\*, same SCF settings and builder, three grid settings, three
repeats each, minimum taken, fitting the loop time as `T = A + B · N_points`; plus RHF on the same
molecule as the zero-grid control, since RHF builds no grid at all and does the same Coulomb and
exchange work.

**Why the attempt failed, and this is the finding.** The machine was at **100 % processor load**, with
an unrelated process holding **91 395 CPU-seconds**. The control refutes the clocks on its own: **the
RHF input carries no `[grid]` section at all** — `build()` strips it for non-RKS methods — so the two
RHF runs did *identical* work, and they came out **147.8 ms/iteration at 50/194 against 48.0 ms/iteration
at 75/302**. A 3× spread on identical work, in the run that cannot depend on the grid, means the wall
clocks are load and not work. **The repo's own rule applies and was followed: a time taken under load
is not a result.** The probe was stopped rather than reported. The measured RKS numbers that did come
out (269.8 ms/iteration at 29 100 points, 650.4 ms/iteration at 67 950 points) are consistent in
*direction* with the grid term growing, and are quoted here **only as the diagnostic that motivated
stopping** — they are not a share and must not be cited as one.

**What is missing, named precisely.** The share needs an idle machine, and it needs a **counter, not
a clock** — which is what this repository's timing rule prescribes and which the library already has:

> `struct XcScreeningCounts { std::size_t points = 0; ///< Points visited (zero-weight points are skipped). …`
> — `grid/include/qcx/grid/xc_grid_engine.hpp`

It carries `points`, `aoFetches` (one per live point), `shellTests`, `densityWeightTerms` and the dense
no-screening denominators `aoSlotsDense` and `contractionPairsDense`. **They are already a trusted
quantity** — `grid/tests/xc_screening_test.cpp` asserts them exactly against an independently computed
prediction (`EXPECT_EQ(dense->counts.aoSlotsEvaluated, dense->counts.aoSlotsDense)`, `EXPECT_EQ(full->counts.shellKeeps,
full->counts.shellTests)`), and `grid/tests/xc_gradient_test.cpp` checks the gradient path's counts
against the energy path's. **What they do not do is reach the run report**: a search across
`driver/src/run_driver.cpp` for the type or any of its fields returns nothing, and `timings_ms` in the
report contains only `scf_loop` and `total`. **So block 0 is plumbing an already-verified quantity into
the report, not building an instrument** — which is why it is a day's work and why its answer can be
trusted the moment it appears. **Surfacing `XcScreeningCounts::points` per iteration is the
measurement this stage owes**: it turns "is the grid term big or small" from a benchmark question into
a per-run reported fact, it is immune to machine load, and it is the same quantity the wedge reduces.

**The countable substitute, which needs no timing at all and is exact.** The molecular grid evaluates
**every atom's full radial × angular set** — `grid/src/molecular_grid.cpp` loops `for (std::size_t a =
0; a < atomCount; ++a)` and then over `atomic->Size()`, with only zero-weight points skipped
(`XcScreeningCounts::points`'s own definition) — so the pre-reduction point count is
`atomCount × radialPoints × angularPoints`. A wedge reduces the **evaluated** points by the order of
the group it orbits out under, **once per atom orbit**, giving an exact reduction factor of **|G|**
where the group acts freely, and slightly better where it does not (points lying on symmetry elements
are shared by a subgroup, which is the same reason an atom on a rotation axis carries less grid of its
own). **The factor is therefore group theory, not a benchmark, and it is the number TD1 decides:**

| Molecule | Detected full group | \|G\| full | Abelian computational group | \|G\| Abelian | **Reduction factor, full / Abelian** |
|---|---|---|---|---|---|
| H₂O | C2v | 4 | C2v | 4 | 4 / 4 |
| NH₃ | C3v | 6 | Cs | 2 | **6 / 2** |
| CH₄ | Td | 24 | D2h | 8 | **24 / 8** |
| C₆H₆ | D6h | 24 | D2h | 8 | **24 / 8** |
| SF₆ | Oh | 48 | D2h | 8 | **48 / 8** |
| C₆₀ | Ih | 120 | D2h | 8 | **120 / 8** |

**And the reduction factor is not the speedup, which is the calibration this stage must carry.** For
a **hybrid** the exact-exchange build dominates the iteration and the exchange-correlation term is
around **ten per cent** (one benchmark figure from the external review, not measured here). A 24×
reduction of a ten per cent term is worth about **1.1×** on that iteration and nothing more. For a
**pure GGA or meta-GGA**, where the exchange-correlation evaluation is a significant share of an
iteration, the same 24× reduction is worth a large fraction of that share. **The same block is a
large win on one functional class and a rounding error on another**, and no plan may quote the
reduction factor without naming the class beside it. **This is why R2 below is the risk that decides
whether the stage pays, and why the counter above must be reported per functional class before block 3
is written.**

## Scope

**In scope (this stage, Phase 2):**

- **A symmetry-adapted angular grid implemented from a named technique**, replacing the
  fixed-orientation Lebedev rule on the molecular path: **C. Daul and S. Daul, *Int. J. Quantum Chem.*
  **61**(2), 219–230 (1997)** — symmetrical **non-product** quadrature rules equivalent to Lebedev for
  any point group, identical to Lebedev for octahedral symmetry, with explicit rules for the
  icosahedral, pentagonal and hexagonal groups. **Not a Gauss–Legendre product grid:** a product grid
  has efficiency 2/3 against Lebedev's ~1, so it needs roughly **50 % more points for the same
  accuracy**, which would give back much of what the reduction wins.
- **The reduction to the irreducible wedge**, with per-point orbit multiplicities — and the statement
  that **the reduction and the invariance are the same act**: generate the wedge and orbit it out
  under the group, and the resulting grid is invariant by construction. Invariance is not a second
  problem to be solved after the reduction; it is what the reduction produces.
- **Per group class, what the grid should be** — this is **not one grid for all point groups**:

| Group class | Examples | What the angular grid should be |
|---|---|---|
| Operations all inside O_h | C1, Cs, Ci, C2, C2v, C2h, D2, D2h, C4, C4v, C4h, S4, D4, D4h, D2d, T, Th, Td, O, Oh | **The shipped Lebedev rule is already invariant.** The wedge reduction is the whole of the work; no new rule is needed. Off-centre atoms in these molecules may still be adapted by the wedge, but the rule's accuracy is unchanged. |
| A C3, C5, C6, C7 or C8 principal axis | C3v, C3h, D3, D3h, D3d, C5v, C6, C6v, D6h, Ih, I | **Not invariant.** The octahedral group has no three-, five-, six-, seven- or eight-fold axis, so no Lebedev set can be. These need the Daul non-product rules, or the wedge-and-orbit construction applied to a base rule whose accuracy is then established rather than assumed. |
| The linear groups | C∞v, D∞h | Not finitely reducible as a whole — the azimuthal angle reduces to a wedge, the polar angle does not. The polar integration stays a full rule, and the wedge is over the azimuth only. |
| Tetrahedral | T, Td, Th | A subgroup of O_h and **not** a match for it: the wedge-and-orbit construction is what adapts them, because the Lebedev set is O_h's, not Td's. The measured CH₄ row above shows the *result* is already correct there — so this class is a reduction target, not a correctness target. |

- **The density formed on the wedge**, and **the potential and the energy tested separately** — see
  the first risk below.

**Explicitly in scope as a separate, optional feature, off by default:**

- **The per-iteration symmetrization of the density and the quantities entering the energy.** It is a
  **correctness** measure and **carries no accuracy claim**: the projection `M → (1/\|G\|) Σ_g R_g M R_g^T`
  removes the non-invariant part of the error **exactly**, but the grid error is already inside the
  matrix before the average, so the invariant part of the quadrature error is kept in full. It
  **changes the self-consistent trajectory** — it alters the density the next iteration sees, so the
  energy it converges to is not the energy the unsymmetrized run converges to. The precedent is
  exact: Gaussian's `DSymm` does per-iteration density symmetrization and ships with `NoDSymm` as the
  default; GAMESS/Firefly's `SYMDEN` is opt-in the same way. **Its cost is a property of the group and
  not a constant**: one pass of `|G|` matrix applications, 120 for icosahedral. There is no cheap form
  averaging only over generators, and applying the projection to the density instead of the matrix is
  **not equivalent** and does not give the same invariance. If it is ever enabled, the density, the
  potential and everything else entering the energy must be symmetrized **together** and the gradient
  computed from the symmetrized quantities — otherwise the gradient is the derivative of a different
  functional, a silent defect with no symptom until someone runs a geometry optimisation.

**Out of scope, named so that nobody proposes it again:**

| Not doing | Why |
|---|---|
| **Expanding the exchange-correlation potential in spherical harmonics with analytic matrix assembly** | It is real — it is what APW and KKR codes do — and it is **a research-level change that is not cost-competitive for Gaussian-basis molecular systems.** Considered and refused. |
| **A symmetrized result as a substitute for grid adaptation** | **Refused, and this is a correction to a hypothesis this planning held.** Symmetrization gives **exact symmetry**; it does not give **accuracy**. Those are different claims and the plan must not run them together. |
| **"Keep Lebedev and just rotate it"** | **Refused.** Orienting the grid to a standard orientation, or giving similar orientations, **does not minimize the grid error and does not reliably cancel it** — a measured result, not a conjecture. The orientation error needs the grid addressed directly, and the wedge-and-orbit construction is the route that does it. |
| **Rotational invariance as a goal** | **Not achievable with any fixed quadrature, and it must be stated as a limitation rather than planned as a goal.** A symmetrized or symmetry-adapted grid fixes invariance under the **molecule's** operations; it does not fix invariance under an arbitrary rotation. Those are different claims. Measured above: a rigid rotation still moves the energy by 1e-5–6e-5 Hartree at the default grid. |
| **Pruning** | The framework **has no pruning scheme at all** — `[grid]` exposes `radial_points`, `angular_points`, `alpha`, `radial_exponent`, `trim_weight` and `block_target` and nothing else (`docs/input-guide.md`), and the word does not occur in `grid/`. Pruning is a different feature with its own decision, and it is not this stage's. |

## The blocks, and the order they must be done in

**Ordering rule.** Block 0 is a day's work, it touches the driver and the report and nothing else, and
**its answer decides whether blocks 2 and 3 are worth writing** — so it is first. Blocks 1 and 2 can
then begin on the same day and touch different files. **Block 3 depends on block 2** — you cannot
orbit a wedge out before the wedge rule exists. **Block 4 is independent of all of them** and is the
only one that may be skipped without changing another block's answer.

### Block 0 — report the count, so the share stops being a benchmark question

**Surface `XcScreeningCounts::points` (with `aoFetches`, `shellTests`, `densityWeightTerms` and the
dense denominators) in
the run report, per iteration.** They are computed today, **consumed by the grid test suite and never
reported**: `grid/include/qcx/grid/xc_grid_engine.hpp` declares them, and no consumer exists in
`driver/src/run_driver.cpp`; `timings_ms` carries only
`scf_loop` and `total`. It needs an idle machine only to be a *time*; as a *count* it is valid under
any load, which is the whole point. **Deliverable: a number for the grid term per functional class
(pure GGA, meta-GGA, hybrid) on at least one system at a benchmark size, quoted with the system and
the class.** If that number is small on the target class, blocks 2 and 3 are re-scoped to a
point-count and memory claim before any quadrature mathematics is written.

### Block 1 — the labelling audit, and the labels the later blocks need

**What is already there**, and the correction to the review's first item: the full-group labelling
stage is **landed** (`scf/include/qcx/scf/symmetry_labels.hpp`), it labels every MO by its full-group
irrep with degenerate-component handling and an honest `"UNKNOWN"`, and it has an off-SCF-path entry
point for arbitrary vectors. **It requires no arithmetic reorganisation**, exactly as the review says
— because it is done.

**What is missing:** the labels cover **converged MOs**, not basis functions and not matrix blocks; and
nothing turns a label into a **check**, which is the thing the review says the labels are for. The
symmetrized density is computed and has **no consumer** — that is a separate decision, and it is block
4's, not this block's. The deliverable is therefore small and specific:

- **A numerical-symmetry-breaking check that reads the labels.** A calculation that should show
  degenerate energies and does not is a signal. The measurement in section 2 above is that check done
  by hand; the block makes it a run's own report.
- **The labels on the objects blocks 2 and 3 consume** — the AO/shell objects the wedge's orbit
  expansion is built from — if block 3's implementation needs them. **This is the block's one open
  interface question and it is in the decisions section below.**

### Block 2 — the symmetry-adapted angular grid, from Daul & Daul (1997)

The rule per group class in the scope table above. The dangerous half is not the rule: it is that the
**radial** quadrature and the **partition** function are untouched by the angular change, and the
block must say so and test it. Delivered with a fixture per group class (a molecule from each row of
the taxonomy table), and with the point counts and the quadrature accuracy of the new rule recorded
against the Lebedev rule on the octahedral fixtures — where the two are supposed to be the same rule.
**The block's first commit also adds the two bibliography keys this stage cites and the repository
does not have** — `DaulDaul1997` and `BootsmaWheeler2019` (see Dependencies). Under `CONTRIBUTING.md`'s
citation rule a derived algorithm lands with its published source recorded and cited by key, so the
keys are part of the block that first uses them and not a later tidy-up.

### Block 3 — the wedge reduction

The wedge generated, orbited out under the group, with per-point multiplicities. The density formed
on the wedge. **Two separate tests, because they are not the same object:** the energy and the
potential. If the reduction is built and only the energy is tested, the plan has tested the half that
does not feed the next iteration.

### Block 4 — the optional symmetrization (independent, off by default)

As specified in the scope section — but **framed correctly, because the machinery and the correct
placement are both already there and this block is neither.** `SymmetryLabelAndSymmetrize` runs
**after convergence** and its symmetrized density already has the reviewed-safe placement; what it
lacks is a **consumer**. So the block is: **decide whether anything should consume what is already
computed**, and if the answer is yes, it is an option off by default, with its own entry, its own
default, its own cost stated as a property of the group (|G| matrix applications — 120 for
icosahedral), and **no accuracy claim attached**.

## Risks, and what would show early that a block is not paying

**R1 — the potential, not the energy. This is the trap, and it is the first thing to test.**
The review's own words: with a reduced or symmetrized grid it is straightforward to obtain the correct
exchange-correlation **energy**, but caution is needed when calculating the **potential**. The
potential is what feeds the next iteration and the gradient, and it is a different object from the
energy. **Early disproof signal, and it exists today as a baseline:** the spread of
`∂E_xc/∂R` over symmetry-equivalent atoms. Measured at this revision — NH₃/C3v **5.05e-05** relative
at 75/302 and **1.63e-05** at 100/434; H₂O/C2v and CH₄/Td at machine noise (1e-14). **A reduced grid
that does not drive the NH₃ number to machine noise has not fixed what it was built to fix**, however
good its energy agreement looks. This is a cheap test, it runs on a four-atom molecule, and it belongs
in the first commit of block 3 rather than at its end.

**R2 — the saving may be on the wrong term, and the number that decides it is not yet measured.**
Block 3's whole justification is that the wedge shrinks the exchange-correlation term, so the term's
share of a step is what decides whether the block pays, and it is **functional-class dependent**: for
a pure GGA or meta-GGA the exchange-correlation evaluation is a significant share of an iteration,
while for a hybrid the exact-exchange build dominates and the correlation term is around ten per cent.
**So a reduction factor is not a speedup, and the plan must name the functional class beside any
number it quotes.** The share itself is **not measured** — section 3 above records the attempt, the
100 %-load machine that refuted the clocks, and the missing counter. **Early disproof signal:** once
the counter is reported, if the share on the target functional class and the target system sizes is
small, the reduction is a **point-count and memory** win and not a time win — still a win, but a
different one, and the plan should say which it is before block 3's code is written. **This is the
cheapest remaining measurement and it is block 0 below.**

**R3 — the reduction factor depends entirely on which group the wedge is built for.** The SCF's
computational group is one of eight Abelian groups, so its order is at most **8** (D2h). The detected
**full** group runs to **120** (Ih). **TD1 below rules for the full group**, which is what makes the
headline factors 6, 24, 48 and 120 instead of 2, 8, 8 and 8 — so the risk is not open, but the plan
must keep the two numbers distinguishable in every table it writes, because "the symmetry reduction
gives 8×" and "gives 120×" are both true statements about different decisions.

**R4 — the derivative layer written against the wrong grid.** Stage 17 differentiates the grid: the
particle partition and the cutoff go into the gradient. **If Stage 17 lands first, it is written
against a grid that then changes shape, and its grid-derivative channel is invalidated rather than
extended.** This is the reason for the proposed position.

**R5 — the non-octahedral rules may not exist in a usable form.** The Daul rules cover the icosahedral,
pentagonal and hexagonal groups explicitly. Whether every group in the taxonomy table's second row has
a published rule of the required accuracy, or whether some are left to a wedge over a base rule of
unestablished accuracy, is **not established by this record** and is block 2's first question.

## Decisions taken

**TD1 — the wedge orbits out under the detected FULL group, not the Abelian computational group.
RULED.** The reasoning, checked against the code path rather than accepted from this record's own
recommendation: **the grid needs the group's action on three-space and on the atom set, and it never
touches the AO representation** — so the Abelian limit, which exists because the SCF blocks an
AO-space Fock matrix, **does not bind the grid at all.** The full-group realization is already in the
tree (`BuildFullGroupRealization`, `scf/src/internal/symmetry_blocks.hpp`) and the labelling stage
already uses it. The effect is the difference between **4/4 (H₂O), 6/2 (NH₃), 24/8 (CH₄, C₆H₆), 48/8
(SF₆) and 120/8 (C₆₀)** — so the ruling is what makes the stage's headline factor an order of
magnitude larger for the highly symmetric molecules that motivate it.

**The trade, and it belongs in the plan beside the ruling.** Reducing under the full group assumes the
density is **full-group** symmetric, while the SCF only ever enforced **Abelian** symmetry. For a
converged symmetric molecule that assumption holds **to the size of the grid's own symmetry breaking —
which is the very error being removed** — so the reduced-grid energy differs from the unreduced one at
**second order** in that error, not first. That is what makes the trade acceptable, and it is also
exactly why the reduction cannot be sold as an accuracy improvement: at the fixed point the two agree
to the square of the defect being fixed.

**The failure mode, named so it is tested rather than hoped for.** A molecule converged to a state
whose density is **genuinely only Abelian-symmetric** — a symmetry-broken solution, an open-shell
state whose spin density lowers the symmetry, a distortion the SCF found and the detector's tolerance
did not — is the case where **the full-group reduction samples points the density does not agree on**,
and the wedge assumption is simply false. **D3's invariance test must fail loudly in that case rather
than quietly absorb it**, which means the test has to be an assertion with a stated tolerance and not
a diagnostic that prints a number someone may not read.

## What must be decided before the work starts

**D2 — where the wedge lives in the DAG, and whether it is a mode or a type.**
The `grid` module sits after `symmetry` (`core → backend → memory → linalg → molecule → symmetry →
basisset → grid → …`), so a grid that builds a wedge from the group needs **no new DAG edge** — but
the change must be checked against `tools/check_dag.py` rather than assumed, and `symmetry/README.md`
is explicit that the module *"does not reduce integrals and does not run SCF"*, so the boundary of
what the grid asks of it should be written down before the code is. **With TD1 ruled, this decision
also settles what the grid is handed**: the full-group realization's three-space action, not the
Abelian signed-permutation reduction the integral builders take.

**D3 — what invariant the tests pin.**
A reduced grid's numbers are not bit-comparable to the full grid's: the point set is different, so the
comparison is a tolerance on the energy **and** on the potential, at a stated grid setting, on one
fixture per group class. **The plan should fix those tolerances before block 3's code exists**, because
the tempting alternative — copying the full grid's numbers — is the "adjusted expectation" defect the
review conventions exist to catch. **And with TD1 ruled, this decision carries TD1's failure mode**: the
test must be an assertion that **fails loudly** when the density is genuinely only Abelian-symmetric,
because that is the case where the full-group wedge samples points the density does not agree on. A
diagnostic that prints a number nobody reads is not a test for that case.

**D4 — ruled 2026-11-01: reserve the reduced-grid fields now, and the placement is decided.**
Stage 9's rule is that the contract is written before either side codes, and Stage 17's derivative
tier consumes the grid's own coordinate derivatives. The owner took the reservation now, with this
stage itself unstarted. The consult's placement: `XcGridSettings` in
`grid/include/qcx/grid/xc_grid_engine.hpp` carries the wedge-enabling setting, as a named enum with
a neutral default, created once per engine so that no hot-path object grows. The consult's field as
a bare `std::size_t` is corrected: the per-point orbit multiplicities are the data this stage
needs, and they cannot live in the settings — the reservation also names the qcx-side
point-assembly seam where they will live, or the contract amendment this stage will need. The
adjudication is `.claude/lane-status/q351-answer-adjudication.md`; the work item is a separate
change after the sigma/tau Hessian PR.

**D5 — whether the DFT-specific symmetry that already exists should be on.** Orthogonal to this stage
but discovered while taking its evidence: the density-fitted Coulomb half — which the ladder selects
for **every non-hybrid Kohn-Sham run** (measured: water/PBE and ammonia/PBE both resolved
`ri_j_link` by ladder at this revision) — has a landed aux-orbit symmetry expansion whose driver key
defaults to **off**. Its measured value elsewhere in this phase was **3.41× fewer ERI blocks** on
c8h18/def2-SVP. **Whether that default moves is an owner call and is not this stage's work**, but it
belongs in the same conversation, because it is the same question — symmetry where the DFT path has
none — asked about a block that already exists.

## Owning files

| Block | Owning files |
|---|---|
| **0 — the count in the report** | `grid/include/qcx/grid/xc_grid_engine.hpp`, `grid/src/xc_grid_engine.cpp` (the counters already exist); `driver/src/run_driver.cpp` (the KS composition, where the engine is built once per run and must be drained per iteration); `io/include/qcx/io/result_json.hpp` |
| **1 — the labelling audit** | `scf/include/qcx/scf/symmetry_labels.hpp`; `scf/src/internal/symmetry_blocks.{hpp,cpp}`; `scf/src/rhf.cpp`, `scf/src/uhf.cpp`; `driver/src/run_driver.cpp` (`MakeRunSymmetry`); `io/include/qcx/io/result_json.hpp` |
| **2 — the symmetry-adapted angular grid** | `grid/include/qcx/grid/angular_grid.hpp`, `grid/src/angular_grid.cpp`; `grid/include/qcx/grid/internal/lebedev_tables.hpp`; `grid/src/atomic_grid.cpp`; `external/excgrid`'s grid build (the block grid the engine walks) |
| **3 — the wedge reduction** | `grid/src/molecular_grid.cpp`, `grid/include/qcx/grid/molecular_grid.hpp`; `grid/src/xc_grid_engine.cpp`, `grid/include/qcx/grid/xc_grid_engine.hpp`; `grid/src/xc_gradient.cpp`; the SCF's density path in `scf/src/rhf.cpp`/`scf/src/uhf.cpp` and the driver's KS composition |
| **4 — the optional symmetrization** | `scf/src/internal/symmetry_blocks.{hpp,cpp}` (the existing `SymmetryLabelAndSymmetrize` is the machinery); `io/` for the key and the record; `driver/src/run_driver.cpp` |

## Dependencies

- **On Stage 9 (DFT XC foundation) and Stage 10 (RKS/UKS integration)** — the grid engine and its
  screening are theirs, and this stage changes the grid under them. Both should be landed.
- **Before Stage 17 (DFT derivative layer)** — see R4. **This is the ordering proposal in the
  header**, and it is the one part of the placement that is a dependency rather than a preference.
- **Before Stage 15 (close)** — the close cannot declare a phase green over a grid that is being
  replaced underneath it.
- **Independent of Stage 11 (planner), 12 (distributed), 13 (properties), 14 (ROKS), 18 (orbital
  response).**
- **No new DAG edge is needed** (D2), but the check is `tools/check_dag.py` and not this sentence.
- **Two CITATION.bib keys do not exist yet and block 2 cannot land without them.** The repository has
  `LebedevLaikov1999` but neither **DaulDaul1997** nor **BootsmaWheeler2019**. `CONTRIBUTING.md`'s
  citation rule is that a derived algorithm lands with its published source recorded and cited by its
  `CITATION.bib` key, and `CITATION.bib` is checked against the sources it names — so the keys are
  part of block 2's first commit, not a later tidy-up.

## Size, and what the executing lane should read first

**Size: weeks, and the estimate is dominated by block 2 and not by block 3.** The wedge mechanics
(the orbit generation, the multiplicities, the density on the wedge) are an extension of machinery
that already exists in `integrals/` for quartets and shell pairs and can be read as a pattern.
**The quadrature rule is the part with no precedent in this tree**: it needs a published technique
implemented and its accuracy established per group class, which is why the taxonomy table in the scope
section is the plan's spine rather than a note in it.

**First action: block 0.** It is the smallest block here — the counters are already computed and only
need to reach the report — and it is first because **it answers the question that decides whether the
rest of the stage is worth writing**: what share of an iteration, on which functional class, the
exchange-correlation term actually is. **Everything after it can be judged against that number**, and
if the number is small on the target class the honest outcome is to re-scope blocks 2 and 3 to a
point-count and memory claim rather than a time claim. **Block 1's symmetry-breaking report follows
immediately**: it is also cheap, it needs no new mathematics, its fixture is a four-atom molecule, and
it turns the measurement in section 2 above from a planning number into a run's own output.
**Everything after that can be tested against it.**

**What the executing lane should read first:** this record's section 2's fixtures and numbers (they are
the acceptance baseline for block 3, not a background note), then `grid/src/molecular_grid.cpp` and
`grid/src/atomic_grid.cpp` (the whole of the current grid is 107 lines across the two), then
`integrals/include/qcx/integrals/symmetry_reduction.hpp` (the orbit machinery this stage's block 3
mirrors), then `scf/include/qcx/scf/symmetry_labels.hpp` (block 1 is an audit of what is already done,
and reading it is faster than re-deriving it).
