# qcx run — the input and output schemas

This document describes the TOML input accepted by `qcx run` and the JSON
document it writes to stdout. The parser and serializer in `io/` are the
source of truth — if this document and the headers disagree, the headers win.

## 1. Invocation and exit codes

`qcx run <input.toml>` reads one TOML input file, runs the SCF (and any
requested property analyses), and prints one JSON document to **stdout**.
Diagnostics go to **stderr**. Exit codes: `0` on success, `1` on a failed run
or invalid input, `2` on a malformed command line. `qcx run --help` prints a
summary of the input schema.

## 2. Input schema (TOML)

The core tables are the parser's vocabulary; the `[properties]` table is
added below. Coordinates are
**Ångström in the file** unless `[molecule] units` says otherwise
— the PARSER applies that unit exactly once, at the file boundary, and every
consumer downstream is in Bohr (`Molecule::Create`'s internal convention); the
io module stores what the file says, with this one documented exception. The
resolved unit is disclosed in the record as `molecule_units` (§3.1), so a run
is self-describing.

### 2.1 Core tables

| TOML key | Field | Valid values / default |
|---|---|---|
| `[molecule] charge` | `molecule.charge` | default 0 |
| `[molecule] multiplicity` | `molecule.multiplicity` | default 1; `>= 1` (2S+1) |
| `[molecule] units` | `molecule.coordinateUnit` | Optional; `"angstrom"` \| `"bohr"` (literal, lowercase); **absent = `"angstrom"`** (the default). It names the unit the `atoms` rows are **written in**, and it is resolved at exactly ONE place — the parser (`ParseAtom` in `io/src/parse_input.cpp`) — which applies the `× kAngstromToBohr` factor for `"angstrom"` and passes `"bohr"` rows through untouched. Every `RunAtom` downstream is therefore in **Bohr**, and no consumer converts. A word outside the vocabulary (or an empty string, or a non-string) is **refused by name** with the accepted list, never silently read as Ångström: `units = "bohrs"` is the exact error this key exists to catch rather than to tolerate, because a freely-interpreted typo is how a geometry gets read at the wrong scale — Ångström-versus-Bohr confusion is the classic case, in either direction, and the reason the key is explicit rather than inferred |
| `[molecule] atoms` | `molecule.atoms` | required; rows exactly `[symbol, x, y, z]`; IUPAC symbols, exact case. The numbers are in the unit **`[molecule] units` names**, and the parser converts them once |
| `[basis] orbital` | `basis.orbital` | required; non-empty; a bundled basis dir name |
| `[basis] aux` | `basis.aux` | optional; the RI-J auxiliary basis |
| `[method] type` | `method.method` | required; `rhf` \| `uhf` \| `rks` \| `uks` \| `rohf` \| `roks`. `rhf`/`rks` are closed-shell (the restricted density carries no spin polarization, so a multiplicity above 1 is refused); `rohf`/`roks` are restricted open-**shell**: one spatial orbital set with a fixed closed block (two electrons per orbital) and open block (one electron each), the split fixed by `[molecule] multiplicity` — `nO = multiplicity - 1` open orbitals, `nC = (electrons - nO)/2` closed ones — and solved through the Roothaan effective Fock, so a multiplicity above 1 is the request they exist for |
| `[method] fock_builder` | `method.builder` | optional single-word shorthand for the `[builder]` axes (§8): `direct` (or `in_memory`), `lean`, `ri_j_link`, `ri_jk`, `qfmm` or `gpu`; writing it together with a `[builder]` key is refused by name. With neither form written, the size ladder picks the builder. Prefer the `[builder]` axes. |
| `[method] accuracy` | `method.accuracy` | required; `kLoose` \| `kNormal` \| `kTight` (literal, PascalCase) |
| `[method] enforce_certified_bound` | `method.enforceCertifiedBound` | optional; default `false`; a TOML boolean. The global budget enforcement: the certified fp32 lane's routed bound sum is compared against the budget the accuracy preset derives (`PresetEnergyBudget(accuracy)` less the build's screened-out bound sum less the ladder's slack), and a build whose sum does not fit runs the fp64 lane alone for its whole quartet set. Consumed on the direct family's **machinery** members (the FastPath) only. A RESTRICTED run (`rhf`/`rks`) that resolves to any other route — the lean member, `ri_j_link`, `qfmm`, `gpu`, the device-less fallback — is **demoted to the machinery member with the divergence disclosed**, never silently substituted and never refused for a builder choice the key did not make: the request, the route it overrode and the keys it invalidates are stated in `resources_resolved.selection` (the `reasoning` and `warning` members, §3.6) and on stderr. The one remaining driver refusal is the per-spin legs (`uhf`, `uks`, `rohf` and `roks`): their wiring assigns the option on NO builder, so no rewrite could honour the key, and the run fails with `kUnimplemented` naming the method. Inside `BuildFock` the enforcement's two non-composing rungs — the LightPath chunk loop and an engaged precision ladder — also run with the comparison skipped and **record the demotion** (`demoted` / `demoted_reason` in the `certified_bound` block, §3.9). The outcome is reported in the `certified_bound` block (§3.9). Off by default because it is a behaviour change: it can move a build's quartets from the fp32 lane to fp64, so energies and wall times move with it |
| `[method] force_certified_lane` | `method.forceCertifiedLane` | optional; default `false`; a TOML boolean. The certified fp32 lane's **force-on** request: `true` engages the certified fp32 lane whatever the run's compute-profile probe measured; absent — or an explicit `false` — leaves the lane's DEFAULT to that probe (§3.6), which is the machine's own default. `false` is **not** a force-off — there is deliberately no force-off spelling. Honoured by the direct family's **machinery** members: the RHF wiring's `directOptions`, the direct-UHF runner's coulomb/exchange halves, the RKS/UKS composition that copies those options, and the Fukui charged species that ride the same runner. Refused by name with `kUnimplemented` at ONE resolution point, judged on the resolved kind plus the same within-family predicate the wiring reads (never on a raw method word): the direct family's **lean** member (the auto-lean default at `nBasis <= 1000`, which runs no fp32 lane at all), the RI-J/QFMM/GPU families (whose own lanes do not read the request), and — on every route — `accuracy = "kTight"`, whose `MixedPrecisionThreshold` is 0.0 by construction, so the request cannot be honoured there at all. The override is VISIBLE in the record: `resources_resolved.compute_profile.certified_lane_forced` is `true` exactly when a run forced the lane, recorded BESIDE the machine's own `certified_lane_default` rather than instead of it. Independent of `enforce_certified_bound` below: one asks for the lane, the other for the budget comparison over its routing |
| `[method] theta` | `method.theta` | optional; the QFMM well-separatedness override (`QfmmOptions.theta` passthrough, the QFMM fast-multipole track): absent = the accuracy preset's theta; `0` = the preset's theta too; `< 0` = the degenerate all-near gate (nothing well separated, the bit-exact acceptance gate); `> 0` = the explicit value. **Finite only** — TOML `nan`/`inf` are rejected (each would silently bias the well-separatedness comparisons: nan/-inf classify nothing well separated, +inf everything) |
| `[method] l_mult` | `method.lMult` | optional; the QFMM multipole-order override: `-1` (the default when absent) = the accuracy preset's order; `0..8` = the explicit order (the `kQfmmMaxLMult = 8` cap — the range `QfmmJBuilder::Create` enforces) |
| `[method] max_leaf_size` | `method.maxLeafSize` | optional; the QFMM octree leaf-size cap: absent = the engine default 8; `>= 1` |
| `[method] crossover_basis_function_count` | `method.crossoverBasisFunctionCount` | optional; the QFMM-vs-RI-J crossover override: absent = the engine's `kQfmmCrossoverBasisFunctionCount` (a placeholder until a measured value lands); `>= 0` |
| `[method] qfmm_near_field_certified_lane` | `method.qfmmNearFieldCertifiedLane` | Optional; a TOML boolean. The composed QFMM builder's near-field lane request: absent = `true`, the engine's own default, which is the certified fp32 lane subject to the preset's own gate (`MixedPrecisionThreshold` > 0, so never at `kTight`); `false` CREATES the composed builder with the lane off, running the near-field direct builder in fp64. One option feeds both nested builders (`qfmm_hf_build.cpp`), so `false` also runs the composed builder's exchange half in fp64. Unlike `force_certified_lane`, this key's explicit `false` IS a force-off for this one builder; read by `[builder] integral_family = "qfmm"` and refused by name on every other family (the key-split rule, §2.3). The resolved policy is the run record's `qfmm_model.certified_near_field_lane` (§3.10) |
| `[method] ri_tensor_mode` | `method.riTensorMode` | optional; the RI-J tensor-**rung** selector (the disk-rung knob); absent = `auto`. These are TIER words, not family words (the two axes are stated at the `[method] fock_builder` row above): the key asks where the RI tensor and its working set live, never which builder family runs. `auto` = the composed in-memory ladder (the engine's budget-path estimate picks fast/light). **Disk is entered only when a run asks for it**: an absent key — like `auto` — never selects the disk rung, the estimate choosing among the in-memory rungs alone, and only `disk` or `[diagnostics] force_disk_ri` engages the store. `disk` = the explicit opt-in that engages the storage-module disk-backed builder (the ladder's LAST rung) when — and only when — the in-memory ladder refuses at the engine's Create-time estimate under the workspace budget; a fitting memory rung always rides (the knob is inert by design), and on the null-budget path (`memory_cap_gib = 0`) the disk route refuses loudly — never a silent no-op. The selector selects a rung and nothing else: the FORCE is `[diagnostics] force_disk_ri` below, because a rung word that also meant "force" would name two mechanisms with one key (the key-split rule). The record carries the requested-vs-ran pairing, so a request on a family with no `ri_j_link` disk route is recorded rather than dropped — `not_applicable` for `disk`. **`forced_disk` is not a rung word**: it is refused by name with `[diagnostics] force_disk_ri` as the remedy (§2.3) |
| `[diagnostics] force_disk_ri` | `diagnostics.forceDiskRi` | optional; default `false`; a TOML boolean. The RI disk route's **force-on** request (replacing the refused `[method] ri_tensor_mode = "forced_disk"` spelling): `true` makes the driver bypass the composed in-memory ladder entirely (no `RiJkFockBuilder::Create`, so no estimate-time refusal to fall back from — and, unlike `disk`, no budget path required: with `memory_cap_gib = 0` the disk builder simply runs with no budget granted) and construct the storage-module disk-backed builder directly, at any size and under any cap. It is a **measurement/diagnostic override, not a rung selector and NOT the production path**: the ladder's own semantics are untouched (`disk` stays the LAST rung of the production path, the disk-algorithms principle), and it exists so a benchmark cell can measure the disk builder itself instead of an in-memory run wearing a disk label — at benchmark sizes the ladder fits, so `disk` alone would never engage the store. `false` — explicit or absent — is **not a force-off**: it leaves every run's rung decision where it was. Consumed on the `[builder] integral_family = "ri_j_link"` path; on any other family the run proceeds with the resolved family's own builder and the request is **demoted with the record stating both sides** (`resources_resolved.ri_tensor_mode`), never silently dropped. The record states the override twice, for two different questions: `mode_record.forced_disk` is `true` exactly on this route, and `resources_resolved.ri_tensor_mode.forced` names this key as the request's source |

| `[method] ri_chunk_bytes` | `method.riChunkBytes` | optional; the disk rung's target chunk-size override (the `DiskRiFockOptions.chunkBytes` passthrough): absent = the disk builder's default; `>= 1`. Meaningful only with `ri_tensor_mode = "disk"` or `[diagnostics] force_disk_ri = true` (the in-memory rungs size their own chunks). Its drop on a run with no disk rung (and on `ri_j_link` when a fitting memory rung rides) is the ruled behaviour and is **disclosed, not silent**: `resources_resolved.ri_chunk_bytes` states the requested size, whether the hint was honoured or dropped, and why |
| `[method] ri_orbit_expansion` | `method.riOrbitExpansion` | optional; default `false`; a TOML boolean. `true` makes the driver build **both** point-group reductions — the orbital basis's and the auxiliary basis's, the second being the instance the 3c grid needs because aux functions live in their own index space — and hand them to `RiJkFockBuilder`, so the screened (bra pair x aux shell) task grid is walked to ONE representative per joint group orbit and the rest of each orbit is filled by expanding the representative's block. The mechanism evaluates **3.41x fewer ERI blocks** on the grid's own fixture (264,280 representatives over 900,698 surviving cells, c8h18/def2-SVP + def2-universal-jfit) and computes the same values to 2.9e-14 absolute. **`false` and absent are the plain walk** — every cell evaluated. The engine's own permission defaults ON, so the driver's not supplying a reduction is what holds a run on the plain path, and the driver infers nothing from the group or the size. Consumed on the `[builder] integral_family = "ri_j_link"` path only; a request on any other family is **stated, not dropped**, and a request on a molecule whose group is trivial is stated as `inert_trivial_group` — the mechanism is then the identity. A reduction that cannot be built (an unsupported point group) refuses the run **by name** at the wiring point |
| `[method] eri_cache_bytes` | `method.eriCacheBytes` | Optional; `>= 1`; the in-memory ERI cache budget in bytes (the `FockBuildOptions::maxCacheBytes` knob). **Absent preserves each leg's own default**, which the two legs do not share: the unrestricted legs derive a grant from `memory_cap_gib` (the cap less a 1 GiB reserve, divided by 3 because the cache costs three times its budget in live memory, held at 8 GiB), while the restricted legs run with the cache off. Present **overrides** that default on the routes that own the knob — the direct family's machinery member, restricted and unrestricted (on a UHF/UKS run the same budget goes to both the coulomb and the exchange half, so one Fock is never assembled on two cache arrangements). **Refused by name** on every other route (the direct family's lean member, which builds `LeanFockBuildOptions` with no cache field; `ri_j_link`, `ri_jk`, `qfmm`, `gpu`) and at `memory_cap_gib = 0`: the engine's Create-time cache clamp verifies the grant's three-fold live footprint against the workspace budget's remaining bytes, and the null-budget path has no such gate. A refusal is a run that never serializes, so it has no record shape; an honoured request's requested-vs-ran pairing is `resources_resolved.eri_cache` (§3.6) |
| `[scf] max_iterations` | `scf.maxIterations` | default 100; `>= 1` |
| `[scf] energy_tolerance` | `scf.energyTolerance` | default 1e-8; `> 0` |
| `[scf] density_tolerance` | `scf.densityTolerance` | default 1e-6; `> 0` |
| `[scf] use_diis` | `scf.useDiis` | default true |
| `[scf] trace_file` | `scf.traceFile` | optional; diagnostics only - empty (default) = off. When set, the SCF loop appends one `iter=` line per iteration to the file, and the driver appends one `call=` line per main-SCF Fock build to `<file>.stats`, in the row family of the wired builder: the direct family (the lean member included) and the RI-J link record their quartet counters and calibration terms, the composed QFMM family records the columns its stats-less builder can back (`call`/`wall`/`total_wall_ms`/`far_pairs` - never a fabricated quartet zero). A builder kind that backs no per-call stats at all (`gpu`, `gpu_split`) contributes no lines, and a traced run that recorded zero rows says so on stderr (`qcx: warning:`), so an empty file is never the only evidence that no timing limb came out of a run; the composed-QFMM **UHF** runner is the one traced path still without a row family. Pure write-only side-channel: nothing reads it and the run's numbers are untouched |
| `[scf] density_dump` | `scf.densityDumpFile` | optional; diagnostics only - empty (default) = off. When set, the SCF loop writes binary records (u8 tag + u64 iteration + u64 n + n*n f64 row-major; tags 0/1/2/3 = overlap / core Hamilton / density / Fock) after a `QXCDFDMP` magic + u64 matrix-dimension header, one density/Fock pair per iteration - the C12H26 discriminating-dump side channel (`ScfDensityDumpWriter`, scf_common.hpp). Pure write-only side-channel: nothing reads it and the run's numbers are untouched |
| `[scf] checkpoint_file` | `scf.checkpointFile` | optional; empty (default) = off. The last-iterate state write (**RHF only**): at the run's end the driver saves the final SCF iterate - density plus DIIS history and the previous energies - as the storage-module HDF5 checkpoint (`SaveScfCheckpoint`), the file `guess.type = "restart"` later seeds from. Written whenever the run exits without converging (the budget exit), and also on the converged exit when `checkpoint_converged = true`. A stale file at the path is removed first (the checkpoint store is append-only by contract). A per-spin run (`uhf`, `uks`, `rohf` or `roks`) with the key is `kUnimplemented` |
| `[scf] checkpoint_converged` | `scf.checkpointConverged` | default false; bool. Meaningful only with `checkpoint_file`: true also writes the checkpoint when the run converges |
| `[guess] type` | `guess` | default `core` when absent; `core` \| `gwh` \| `sad` \| `restart` (RHF only; seeds from the checkpoint at `restart_path`) |
| `[guess] restart_path` | `guessRestartPath` | optional; path. The checkpoint the `restart` guess seeds from; required non-empty when `type = "restart"` (parse-time error), inert with any other type (io stores what the file says) |
| `[resources] memory_cap_gib` | `resources.memoryCapGiB` | default 16.0; finite `>= 0`; 0 = no input cap |
| `[resources] thread_cap` | `resources.threadCap` | default 0; `>= 0`; 0 = all detected hardware threads; 1 = the serial path |
| `[symmetry] reorient` | `symmetry.reorient` | default true; bool. Calculates a molecule whose symmetry axes are not along x, y and z in a turned orientation, in which all of its Abelian symmetry can be used, and turns the results back. Orbital files, density dumps and checkpoints stay in the turned orientation |
| `[symmetry] full_group` | `symmetry.fullGroup` | default true; bool. The post-SCF full-group labeling stage; false restores the pre-stage behavior bit-identically (the output loses the `symmetry` block, nothing else changes). **Refused by name on `rohf`/`roks`** (the default included, so such a run must write `full_group = false`): the stage symmetrizes the occupied space it is handed without preserving the closed/open split the method's fixed occupation is built from, so a stage free to rotate within that space could mix a closed orbital into the open set. The refusal names the method and the key to write; the split-preserving label pass is a recorded gap |
| `[memory_instrument] enabled` | `memoryInstrument.enabled` | default false; bool. The per-term allocation-attribution opt-in: true opens the instrumented window at run entry and closes it on every exit path |
| `[memory_instrument] snapshot_interval_ms` | `memoryInstrument.snapshotIntervalMs` | default 250; `>= 1`. The watchdog's snapshot-row cadence in ms (the final row lands on close regardless) |
| `[memory_instrument] trace_file` | `memoryInstrument.traceFile` | default empty; path. The write-through trace (metadata header + snapshot rows, each row flushed so the trace survives a cap kill); empty = the stats window only, nothing written |

The `[resources]` block carries the memory and thread ceilings
that steer the algorithm choice; the block and each key inside it are
optional, but type-strict when present. `memory_cap_gib` is enforced by the
driver as a hard job-object process-memory limit (fail-closed: if the cap
cannot be applied, the run refuses), and `thread_cap` clamps the OpenMP
team before the fp64-half/fp32-full split. See
§3.6 for the enforcement and the modeled
pre-flight that refuses a configuration which cannot fit the cap.

The `[symmetry]` block carries two switches. `reorient` (default true)
lets the driver calculate a molecule in a turned orientation when its
symmetry axes are not along the coordinate axes; results are stated for the
input's orientation, and the `orientation` block (§3.1) records the rotation.
`full_group` is the
post-SCF full-group labeling stage. The stage is a pure a-posteriori
classification — the SCF energy and state are untouched — so it runs by
default; it is the only analysis-stage switch that is **on** by default.

The `[memory_instrument]` block carries the per-term
allocation-attribution opt-in: when `enabled = true`, the driver calls
`AllocationInstrumentEnable` at run entry — after the `[resources]` caps
are applied, before any computation — and closes the window on every exit
path (success and error returns alike), so an instrumented run's
tagged-allocation traffic lands in the instrument's stats and, when
`trace_file` is set, streams write-through snapshot rows to the trace.
Fail-closed: an instrumented run whose enable fails (for example the
trace file cannot be opened) refuses at run entry. The trace metadata
carries `memory_cap_gib` in bytes (the cap `ApplyProcessCaps` enforced;
0 when uncapped) and the resolved team size; the run-identity fields stay
empty — the caller names its runs and pairs its own record to the trace.
Purely observational: the instrument never changes what the run allocates
or computes (the bit-parity pins are absolute). Empty `trace_file`
runs the window without the watchdog (stats-only, nothing written).

The `[method]` QFMM knobs (`theta` / `l_mult` / `max_leaf_size` /
`crossover_basis_function_count` / `qfmm_near_field_certified_lane`, the QFMM
fast-multipole track) are the
fields of `QfmmOptions` that exist in the engine but were unreachable from
TOML; each is optional and type-strict when present, parsed strictly with the
engine's own `QfmmJBuilder::Create` validation contract so a bad value is
rejected at parse time **by its schema name** — never parked silently or
deferred to a builder error that names no TOML key. The driver's
`[builder] integral_family = "qfmm"` path is their only consumer; other runs store them inertly (`io` is
a pure schema layer — the `[basis] aux` precedent), and the driver refuses the
keys by name on those runs (§2.3). Schema values: `theta` a
finite double as documented above (the one knob the parse tightens past the
engine's not-NaN check, the `resources.memory_cap_gib` precedent), `l_mult` an
integer in `-1..8`, `max_leaf_size` an integer `>= 1`,
`crossover_basis_function_count` an integer `>= 0` (absent = the engine
default; the `-1` sentinels are internal to `QfmmOptions`), and
`qfmm_near_field_certified_lane` a TOML boolean (absent = the engine's own
request, true).

The three **model parameters** of the same builder — `extentModel`,
`separationMode` and the separation buffer `separationK` — are deliberately
**NOT knobs**, and there is no spelling of them at any key: they are engine
defaults (the product-distribution extent ball and the width-theta separation
test, aimed at each preset's own angle), and a default is the system's
judgement rather than a request (§3.10 records which one ran).
`[method] theta` is a knob of the separation ANGLE, not of the test: it
overrides the angle the default test classifies with and cannot name the
other test. The distinction matters to a writer looking for a switch after
reading §3.10: the midpoint extent and the surface-ball test are reachable
**in the engine's vocabulary and in the record**, not from an input file.
Should a key ever expose one of them,
the §2.3 knob rule's side is already fixed by what such a key would NAME —
all three name a mechanism (the objects the multipole expansion is of; which
pairs are near field), exactly as `theta` names the screening — so all three
belong on the refusal side, not the size-hint side.

On the RHF path `[builder] integral_family = "qfmm"` computes the composed RIJCOSX-style
Fock F = H + 2J_QFMM(rho) - K(rho) (the QFMM fast-multipole track): the
Coulomb half runs through the QFMM near/far split (`QfmmHfFockBuilder`,
integrals/qfmm_hf_build.*) and the exchange half through the exchange-only
direct builder at the same accuracy preset, with one core-Hamiltonian copy
subtracted back (every split result carries its own H — the double-H trap of
the direct-UHF adapter). The result is the fused direct RHF Fock up to the
QFMM far-field approximation and the split-pass summation order. Its accuracy
semantics are the honest split: the recorded per-preset
budgets {1e-5, 1e-7, 1e-8} Eh bound the **QFMM Coulomb half alone** (the J
half vs exact Coulomb, measured inside its budget on the committed sweep's own
rows (`benchmarks/data/qfmm_ladder_sweep_full.csv`): 1.605e-6 C12-kLoose,
3.84e-7 C24-kLoose, 1.9e-9 C24-kNormal). The composed total's exchange half is
the direct builder at the preset's fixed density gate, whose fixed-threshold
screening accumulates dropped mass with the basis — measured class 2.29e-5 at
C12H26/STO-3G (86 functions) to 1.30e-4 composed / 1.50e-4 direct at
C24H50/STO-3G (170 functions, the framework's own parse; the "194" of the code
comments is arithmetic) — so no constant total-method budget is advertised.
The composed rows are reported under the **pre-registered size-class bands**
instead (the driver's `qcx::driver::accuracy_class_report.hpp`, text-only —
the report never enters the result JSON): the run's fixture basis count places
it in a bin (0-99 / 100-199 / 200-399 / 400-799 / 800-1599, identical across
presets, fixed before the measurements and never refit), and the per-bin
aggregates print n_fixtures, the N_basis range, the max/median/95th-percentile
absolute deviation, the worst fixture, and the fitted scaling law deltaE = C *
gate * N_bf^p with p reported when the bin holds >= 3 fixtures (bins below
that are marked underpopulated and carry no fit). The band report is per-run
REPORTING, never a budget, and the discriminator band never chooses a preset
a-posteriori: the advertised ladder stays a prior claim.

On the UHF path the same builder serves both spin channels (the production
track's UHF half): `[builder] integral_family = "qfmm"` computes F_sigma = H + J(P_alpha +
P_beta) - K(P_sigma) per spin — the Coulomb half runs once on the
half-summed density 0.5 (P_alpha + P_beta) (the QFMM far field sees the
spin-summed charge; the J loop's baked 2.0 turns 2J(0.5 P_tot) into
J(P_tot)) and the exchange half once per spin on the raw spin densities,
one H copy subtracted back per channel — the direct-UHF adapter's assembly
(`MakeDirectUhfFockBuilder`) with the QFMM builder in the coulomb
slot. The per-spin K is the same exchange-only direct half as the RHF
path's; only the J half is approximate. The combination is explicit-only
(auto-selection still wires the direct builder for UHF) and gated by the
O2 pin test against the direct-UHF pin; the other builders' per-spin
adapters stay untested (see the §2.3 combination rules).

### 2.1.1 The `scf_trace.stats` row family — column semantics

`[scf] trace_file` writes a DIAGNOSTIC side-channel beside the run record: the
`iter=` lines go to the file, the `call=` lines to `<file>.stats`. Nothing
reads either, and no run number moves because of them. The rows are
presence-driven (a column exists exactly when the wired builder backs it, so an
absent column is not a zero) and they are NOT part of the JSON output schema
below — this subsection exists because the one way they are read wrong is
systematic: a misread column produces a misread cost profile.

**Every span column is either a wall span or a window accumulation, and the
two are not interchangeable.** The rule:

- `wall` is CUMULATIVE seconds since the stream opened. A per-call wall is the
  DIFFERENCE between consecutive rows; the first row's own value is its own
  call's wall (the epoch opens at the first call).
- At `thread_cap = 1` (one row window) every `*_wall_ms` column is a true WALL
  SPAN, and `eri + contract <= wall`, with the remainder the screen + flush +
  reduce residual.
- At `thread_cap > 1` the lean builder splits the row space into
  `window_count` windows and sums each window's OWN spans into the row's
  columns after the join. The windows' intervals OVERLAP, so the columns are
  window-ACCUMULATED totals — per-thread CPU-style sums whose unit is pooled
  thread-work, not wall time. They can exceed `wall` by up to the team size,
  and their shares of `wall` are meaningless there. The one wall-comparable
  quantity in such a row is `wall` itself, plus the per-window spread
  columns.

The pooled thread-work a k > 1 row's shares must be read against is
`window_count x window_wall_mean_ms`, not `wall`. Reading the accumulated
columns against `wall` is exactly the misread named above.

**The lean row's columns.** `total_wall_ms` is one `steady_clock` span around
the whole call on the calling thread — wall-comparable at every k, unlike
everything after it. `eri_wall_ms` is the flush's block-compute span (pair
data + assembly + tile setup + the batch dispatch) and `eri_prep_wall_ms` its
pre-dispatch part, so `eri - prep` is the KERNEL time proper;
`eri_prep_pair_ms` / `eri_prep_assemble_ms` / `eri_prep_tile_ms` are the prep
span's three named parts, disjoint by contract, so they sum to AT MOST the prep
span; `contract_wall_ms` is the per-quartet contraction loop. The counters
`batch_count` (assembled class batches), `pair_builds` (contracted pair
transforms the flush's pair pass actually BUILT), and the quartet column
`nq64` denominate them.

**The kernel-span probe.**
Three disjoint sub-spans subdivide the kernel time and four counters
denominate them. All seven are lean-only — the machinery paths leave them at
zero, and the columns are omitted from a row whose builder does not back them:

| column | meaning |
|---|---|
| `kernel_vrr_wall_ms` | The VRR/Boys phase: one pass-1 group's one ket primitive pair — the pq/acc block zeroing and the `RunVrrQuadruple` recurrence loop of every task of that group |
| `kernel_ket_wall_ms` | The ket transform: the group's one batched strided GEMM, from the close of the VRR phase to its return |
| `kernel_bra_wall_ms` | The bra transform: the whole pass-2 task loop — the per-task transform, its packed-block write and the loop's own per-task bookkeeping |
| `kernel_vrr_quads` | The VRR phase's work denominator: `RunVrrQuadruple` calls, summed over every task, ket primitive pair and bra primitive pair |
| `kernel_gate_seam_calls` | Transform calls that MISSED the micro-gate shape test and reached the linalg batched seam (ket transform calls are `kernel_prim_passes`, bra transform calls `nq64`, so the eligible share is derivable) |
| `kernel_groups` | The pass-1 group census |
| `kernel_prim_passes` | The `(group, ket primitive pair)` iteration count — exactly the ket transform call count |

The three spans are sub-spans of the kernel time, so
`kernel_vrr_wall_ms + kernel_ket_wall_ms + kernel_bra_wall_ms <= eri_wall_ms -
eri_prep_wall_ms` at every k. The inequality is deliberately not an equality:
the remainder — the per-batch scratch layout walk, `scratch.assign`, the group
splitting, the loop increments and the pass-2 clock opens — belongs to no
phase. Above k = 1 these columns follow the window-accumulated convention
above, like every other span in the family.

### 2.2 The `[properties]` block

The block is optional; when present, every analysis key inside it is
optional and defaults to **off**, but is type-strict when present (a wrong
type is a parse error). The population/moment block has no switch
— it always runs.

| TOML key | Valid values / behavior |
|---|---|
| `[properties] hirshfeld` | bool; Hirshfeld stockholder charges. Needs SAD fragment densities; limited to Z <= 19 (see §5) |
| `[properties] voronoi` | bool; Voronoi cell charges |
| `[properties] esp` | string, `"chelpg"` \| `"mk"`; an empty string counts as absent |
| `[properties] eddb` | bool; EDDB delocalized-bond analysis |
| `[properties] fukui` | bool; condensed Fukui indices (driver runs the N+1 / N-1 SCFs) |
| `[properties] nalewajski` | bool; Nalewajski-Mrozek bond orders; limited to Z <= 19 (see §5) |
| `[properties] density_at_nuclei` | bool; the electron density at every nucleus, a point evaluation with no quadrature |
| `[properties] qtaim` | bool; the Bader QTAIM bond critical points: the (3,-1) critical points of rho with their bond paths, ellipticity and laplacian; failed searches are reported in the output, never a run failure |
| `[properties] molden` | string; the path of the Molden-format F-file written from the SCF result: the [Molden Format] [Atoms] (AU) [5D] [7F] [GTO] [MO] sections, RHF one spin block, UHF alpha then beta; an empty string counts as absent, and a file that cannot be written fails the run |
| `[properties] xc_gradient` | bool; the fixed-density exchange-correlation contribution to the nuclear gradient, differentiated at the converged density on the grid the run integrated. A Kohn-Sham key: refused on `rhf`/`uhf`/`rohf` with the `functional` key and the `[grid]` block (see §2.3); on `roks` it consumes the converged per-spin density pair, the same call `uks` makes |
| `[properties] total_gradient` | bool. The total analytic nuclear gradient at the converged reference: the electronic terms, the nuclear repulsion and any `[dispersion]` correction, kept apart in the `total_gradient` record block (§3.4). Admitted on all six SCF methods: the closed-shell lanes `rhf` and `rks` take the closed-shell assembly, and `uhf`, `uks`, `rohf` and `roks` take the spin assembly, which differentiates the same converged reference through its per-spin densities. Refused by name when the SCF did not converge, when the reference is not stationary, and when a `[dispersion]` block of form `d4` names an element its table does not cover. A `d4` gradient takes the dispersion module's charge-relaxed analytic tier: the C6 and C8 coefficients are differentiated through the coordination numbers and the EEQ charges, and the record names that tier as `total_gradient.dispersion_tier = "charge_relaxed"` (§3.4) |
| `[properties] total_hessian` | bool; the analytic nuclear Hessian at the converged reference on `rhf`, `rks`, `uhf` and `uks` (refused on `rohf`/`roks`). Exact direct four-index route only: a fitted, multipole or device `fock_builder` is refused by name. Emits `total_hessian` (§3.4); a requested `[dispersion]` block adds its second derivative |
| `[properties] static_polarizability` | bool; the static electric-dipole polarizability on `rhf`, `rks`, `uhf` and `uks` (refused on `rohf`/`roks`), exact direct route only. Emits `static_polarizability` (§3.4) |
| `[properties] stability` | bool; the orbital-Hessian stability channels on `rhf`, `rks`, `uhf` and `uks` (refused on `rohf`/`roks`), exact direct route only. Closed-shell lanes report the singlet and triplet `plus`/`minus` channels; unrestricted lanes report the unrestricted `plus`/`minus` channels. Emits `stability` (§3.4) |
| `[properties] nocv_fragments` | array of non-empty arrays of non-negative atom indices (0-based, file row order); ETS-NOCV on `rhf`, `uhf`, `rks` and `uks` (a Kohn-Sham run decomposes with the run's own functional); refused on the restricted open-shell pair `rohf`/`roks` (see §5) |

`total_gradient` is the one key in this block that differentiates the run's
**total** energy: it hands the converged closed-shell reference to
`qcx::properties::ComputeTotalGradient` and records every term separately, so
the decomposition and the total cannot disagree. The orbitals' response to a
displaced nucleus enters through the energy-weighted density
`W = 1/2 D F D` at the reference's own Fock, as `-Tr(W dS/dR)`:
no response is solved and no dense two-electron tensor is built. On `rks`
`F` is the Kohn-Sham Fock - the functional's potential and its exchange
fraction - and the record gains the exchange-correlation skeleton term
(§3.4); on `rhf` that term is absent. Its refusals name the key
rather than dropping the request: a non-converged SCF (a last iterate is not
the energy's stationary point), a reference whose `max|2 F_ai|` exceeds the
assembly's stationarity gate (`1e-6`), a reference whose derivative walks do
not reproduce its electronic energy (`1e-8`), and a `[dispersion]` block of
form `d4` naming an element its table does not cover.
A `d4` gradient is the dispersion module's charge-relaxed analytic
derivative: every geometry dependence of the two-body and three-body
coefficients is differentiated, through the coordination numbers and the EEQ
charges, so the term is the derivative of the reported energy. The record
names that tier as `total_gradient.dispersion_tier = "charge_relaxed"`, so a
consumer reads the derivative from the document rather than inferring it from
the form alone. A
`d4` run may still request the energy
alone (§2.4). The stationarity gate compares the
reference against the Fock the assembly rebuilds with the direct builder at
the run's accuracy preset, and it is the orbital term's own precondition:
`-Tr(W dS/dR)` stands for the orbital response only at a stationary point,
with an error first order in `max|2 F_ai|`. An SCF converged against the
same Fock lands far inside the gate, while a
reference converged against an approximate one - the RI-J family fits the
Coulomb term - is refused by name, because the orbitals diagonalize a matrix
the gradient does not differentiate. Tightening the `[scf]` tolerances does
not move an approximate builder's reference. A missing `[dispersion]` block
leaves the dispersion term **absent** in the record, never zero-filled
(§3.4).

### 2.2.1 The `[excited_states]` block

A written table is the request, also without keys.

| Key | Values |
|---|---|
| `coupling` | `"singlet"` \| `"triplet"` (`rhf`, `rks`) \| `"unrestricted"` (`uhf`, `uks`) \| `"spin_flip"` (`uhf`, `uks`, `rohf`, `roks`; multiplicity at least 3). Absent: `singlet`, `unrestricted` or `spin_flip` by method, the first the method serves in this order |
| `method` | `"rpa"` \| `"tda"`. Absent: `rpa`, and `tda` with `spin_flip`, which refuses `rpa` |
| `roots` | integer >= 1, default 5 |
| `residual_tolerance` | number > 0, hartree. Absent: `1e-6`, and `1e-8` with `gradient_root` |
| `gradient_root` | integer >= 1: the state, counted from 1, whose nuclear gradient is calculated; refused with `spin_flip` |
| `batch` | integer 1 to 32. Absent: planned |
| `store` | `"in_memory"` \| `"disk"`. Absent: planned; `disk` needs `store_directory` |
| `store_directory` | string; the directory of the trial-vector files. Absent: disk is not used |
| `disk_limit_gib` | number >= 0; 0 for no limit; needs `store_directory` |
| `resume` | bool, default false; needs `store_directory` |

Refused before the SCF: a pure functional with `spin_flip` (`response.spin-flip-pure-functional`) and
a functional whose gradient is not served (`properties.excited-gradient-functional-unserved`),
`gradient_root` with a fitted, multipole or semi-numerical builder
(`properties.response-reference-route-unserved`), and budgets that no batch and store fit
(`driver.plan.budget-exceeded`). Refused after it: a reference that is not stationary, and a degenerate state with `gradient_root`
(`properties.excited-gradient-degenerate-root`).

### 2.3 Validation and combination rules

**Parse-time (io, fail-fast, one error, exit 1):** TOML syntax/type errors,
missing required keys, the enum vocabularies above (each `Parse*` reports
the valid-value list), `[scf]` numeric ranges, atoms non-empty, atom rows of
shape `[symbol, x, y, z]`, non-empty symbols, non-negative
`nocv_fragments` indices, the `[resources]` ranges, and the `[grid]` block's six keys — each optional, each defaulting to the engine's own compile-time value so an absent block builds exactly the grid every run built before the block existed, and each refusing a nonsense value BY NAME rather than clamping: `radial_points`/`radial_exponent`/`block_target` `>= 1`, `alpha` a finite number `> 0`, `trim_weight` a finite number `>= 0`, `angular_points` one of the shipped Lebedev sizes (the refusal lists them). The block itself is refused on an `rhf`/`uhf`/`rohf` run, which integrates no density functional and so builds no XC grid — the XcKeyPolicy rule `method.functional` and `method.screening_tolerance` already follow, and the one the record's `xc_grid` could otherwise only have reported as a silent absence. Errors of this class
read like:

```
unknown method.fock_builder "x" (direct | ri_j_link | ri_jk | qfmm | gpu | lean | in_memory)
molecule.atoms must be a non-empty array
multiplicity must be at least 1
unknown molecule.units "bohrs" (angstrom | bohr)
each properties.nocv_fragments group must be a non-empty array of atom indices
resources.memory_cap_gib must be a finite number >= 0
resources.thread_cap must be >= 0
memory_instrument.snapshot_interval_ms must be >= 1
method.theta must be a finite number
method.l_mult must be in -1..8
method.max_leaf_size must be >= 1
method.crossover_basis_function_count must be >= 0
"method.qfmm_near_field_certified_lane" must be a bool
unknown method.ri_tensor_mode "ram" (auto | disk)
method.ri_tensor_mode does not take "forced_disk": the forced disk mode is not a rung selection and is not accepted here. Set [diagnostics] force_disk_ri = true instead (the accepted rung words are auto | disk)
"diagnostics.force_disk_ri" must be a bool
method.ri_chunk_bytes must be >= 1
method.ri_orbit_expansion must be a bool
guess.type = "restart" needs a non-empty guess.restart_path
```

**Semantic validation (C1):** after parsing, every atom symbol is resolved
against the element table; unknown symbols, impossible charges, and
multiplicity/electron-count parity mismatches are collected and reported
together before any computation:

```
molecule.atoms[0]: unknown element symbol "Xx"
molecule: charge 5 exceeds the sum of atomic numbers 2
molecule: no electrons (charge equals the sum of atomic numbers)
molecule: multiplicity 2 is incompatible with 2 electrons (multiplicity and
  electron count must have opposite parity)
basis.orbital: <unresolved-basis issue>
```

**Combination rules (driver, before the SCF, `kUnimplemented`):** the
schema's not-yet-wired combinations are rejected up front so a silent
substitution can never run the wrong physics:

```
fock_builder = "ri_jk" is wired for RHF (integrals
  RiFullFockBuilder); the approximation it introduces is DISCLOSED in the run record,
  never silent
UHF is wired with fock_builder = "direct", "qfmm", "ri_j_link" and "ri_jk" (gpu and
  gpu_split have no per-spin adapter; the ri_j_link disk rungs are refused separately, by
  name). The restricted open-shell pair (rohf/roks) runs the same per-spin legs,
  so this whitelist is theirs too
the SAD guess needs the per-element atomic fragment inputs only the UHF path builds in
  v1; RHF supports guess core, gwh and restart (gwh is also the RHF loop's default
  start)
guess restart seeds the RHF solver in v1 (the only solver with a restart-state option);
  uhf supports guess core, gwh and sad
scf.checkpoint_file saves the RHF last-iterate state in v1 (the restart read path is
  RHF-only); a uhf run cannot write a checkpoint nothing could consume
the restricted open-shell ETS-NOCV (ROHF/ROKS) is not served: ... the restricted
  formulation needs a transition-state Fock defined from the ROHF effective Fock operators
  (F_c and F_o) and a channel pairing rule for a spectrum that is not +-nu paired
[symmetry]: full_group is not available on method rohf (the labeling stage symmetrizes the
  occupied space without preserving the closed/open split the method is built from);
  write full_group = false
nocv_fragments atom index 7 is out of range (the file lists 2 atoms)
method.ri_tensor_mode = "disk" needs the budget path: memory_cap_gib = 0 keeps the legacy
  null-budget path, whose engine ladder never refuses - the disk rung (the ladder's last
  rung) can only engage on that refusal. Set resources.memory_cap_gib above the base term
```

The restart read adds one content-dependent check (driver, before the
SCF, `kInvalidArgument`): the checkpoint at `guess.restart_path` is
verified against the run's molecule and basis (storage's fingerprint
group) and refused when it is not an RHF store — a UHF store has empty
`density` on load, and seeding would silently fall back to the GWH
start, making "restart" not a restart:

```
the checkpoint at guess.restart_path stores a UHF state; guess restart seeds the RHF
  solver in v1
```

An unreadable or corrupt file keeps storage's own error code
(`kIOError`), with the schema key named: `guess.restart_path:
<storage message>`.

**The restricted open-shell lanes (`rohf`/`roks`).** They are per-spin runs
with a restricted state: the Fock is built per spin from the pair
`(D_alpha, D_beta)` exactly as on the unrestricted legs, while the loop is the
restricted open-shell one — one spatial orbital set, a closed block of `nC`
orbitals occupied twice and an open block of `nO = multiplicity - 1`
orbitals occupied once, solved through the Roothaan effective Fock, with one
DIIS channel weighted `(2 I_c, I_o)` over the closed and open columns. Their
key rules follow from that one fact and from nothing else:

- the Kohn-Sham key family (`functional`, `screening_tolerance`, `[grid]`,
  `xc_gradient`) is admitted on `roks` and refused on `rohf`, exactly as on
  `uks` and `uhf` — `roks` is a Kohn-Sham lane whose fixed-density
  `xc_gradient` consumes the per-spin pair;
- `[symmetry] full_group` is refused on both (see the §2.1 row): the post-SCF
  labeling stage cannot preserve the closed/open split;
- `guess restart` and `scf.checkpoint_file` are refused on both with the
  per-spin refusal above (the checkpoint read path is the RHF one);
- `[properties] total_gradient` is refused on both: the assembly
  differentiates a closed-shell reference and the open-shell response is not
  implemented;
- `ets_nocv` is refused on both: the restricted reference needs a
  transition-state Fock built from the ROHF effective operators `F_c` and
  `F_o` and a channel pairing rule for a spectrum that is not `+-nu` paired,
  and neither exists; `fukui` runs on both, because its charged species follow
  the run's own method (restricted open-shell species on `rohf`, and ROKS
  species built with the run's functional on `roks`);
- dispersion is method-independent and their default family is `hf` on `rohf`
  and the `[method] functional` name on `roks` (§2.4).

### 2.4 The `[dispersion]` block

An optional block that adds a London dispersion correction to the total
energy. It is geometry-only and method-independent, so it is legal on every
method word — unlike the Kohn-Sham key family, an `rhf`, `uhf` or `rohf` run may carry
it, because both forms ship an `hf` parameter set. A run that writes no block
(or writes an empty one) evaluates no correction, and its record carries no
`dispersion` block.

| Key | Type | Meaning |
|---|---|---|
| `form` | string | `"d3"` (zero damping) or `"d4"` (the Becke-Johnson two-body energy plus, from the preset's `s9`/`alp`, the Axilrod-Teller-Muto three-body term); required when the block is written |
| `preset` | string | a published parameter set of the selected form |
| `s6`, `s8` | number | scale factors, shared by both forms |
| `rs6`, `alpha6`, `rs8`, `alpha8` | number | D3 damping parameters |
| `a1`, `a2` | number | D4 Becke-Johnson damping parameters |

The parameter source is exactly one of three:

- `preset` names a published set. The D3 table carries `b3lyp`, `pbe`, `pbe0`,
  `bp86`, `blyp`, `revpbe`, `pbesol`, `b97d`, `tpss`, `bpbe`, `bhandhlyp`,
  `b3pw91` and `hf`; the D4 table carries its own family names. The two name
  spaces are separate — a D3 name is not automatically a D4 name, and a name
  the selected form's table does not carry is refused by name.
- the selected form's **complete** numeric set: `d3` takes all six of `s6,
  s8, rs6, alpha6, rs8, alpha8`; `d4` takes all four of `s6, s8, a1, a2`. A
  partial set is refused naming every missing key.
- neither, in which case the set defaults to the run method's own family: the
  `[method] functional` name on an `rks`/`uks`/`roks` run, `"hf"` on
  `rhf`/`uhf`/`rohf`.

Refused by name, before any run starts:

- a preset and numeric keys together — two parameter sources for one form;
- a key of the other form (`a1`/`a2` with `form = "d3"`, or `rs6`/`alpha6`/
  `rs8`/`alpha8` with `form = "d4"`);
- `s9` and `alp`, which are preset-carried three-body settings rather than
  input keys (an explicit numeric `d4` set uses the default model's 1.0 and
  16.0, and the record states them) and are refused rather than silently
  ignored;
- a non-finite parameter.

A `d4` energy is evaluated at the molecule's own total charge: the D4 charge
model is solved at that charge, so a charged molecule is evaluated there
rather than refused (`form = "d3"` is charge-independent).

The resolved set the run consumed is recorded in §3.4's `dispersion` block,
and its energy is added to `total_energy_hartree`.

```toml
[dispersion]
form = "d3"
preset = "b3lyp"
```

## 3. Output schema (JSON)

One JSON document per run, pretty-printed with two-space indent (nlohmann's
default object type emits keys in sorted order — key order is **not** part
of the contract). Every document carries `schema_version`, an integer
bumped whenever a consumer must notice a change (§7).

### 3.1 Always-present members

| Key | Type | Meaning |
|---|---|---|
| `schema_version` | int | The schema version; currently 62 (`RunResult::kSchemaVersion`) |
| `build` | object | The image's instruction-set identity: `isa_tiers_carried` — the tiers the binary carries, baseline first (`["baseline"]`, `["avx2"]`, or both in a dispatch image) — and `isa_selected` — the tier this host selected (`"avx2"` or `"baseline"`). **Always present**: every run is produced by an image that can answer both, so a consumer never has to tell an absent block from a baseline one. It is the record's own evidence of which instruction-set lane produced the numbers, which is what the cross-tier claim is checked against |
| `molecule_units` | string | The unit the run's geometry was **read under** — the RESOLVED `[molecule] units` value, `"angstrom"` or `"bohr"`, never a request left for a consumer to apply. **Always present**, and `"angstrom"` is the value an absent key resolves to (the parser's default is a judgement, and the disclosure rule makes a judgement stateable). It exists so a record is self-describing on the one convention that is easy to misread (Ångström versus Bohr): a reader holding the JSON alone can tell at what scale the geometry was read without consulting the input file. It describes the INPUT, not the numbers — the internal geometry is Bohr under either value |
| `converged` | bool | True when a convergence criterion fired |
| `iterations` | int | Iterations spent; the budget when not converged |
| `energy_delta_hartree` | number \| null | The achieved \|E_n − E_{n−1}\| **of the returned iterate** — the gate's own energy operand, recorded to qualify a bare `converged`. **null when no SCF loop filled it** (never a fabricated 0.0). Both gate legs are live on both paths, so a converged result has this below `[scf] energy_tolerance` by construction. |
| `rms_density_delta` | number \| null | The RMS density change the gate compared (Frobenius/n); same null rule; below `[scf] density_tolerance` by construction. On `rohf`/`roks` the operand is the ALPHA density (`D_alpha = D_c/2 + D_o`, the occupied-space projector), not the per-spin pair the `uhf`/`uks` operand sums, so a rohf and a uhf number are not commensurate. Both gate legs are live, so on RHF the stop requires this one AND `energy_delta_hartree` |
| `num_removed_overlap_directions` | int \| null | The **linear-dependence removal**'s count: how many overlap directions the orthogonalizer removed because they fell below `kOverlapEigenvalueFloorTolerance` (1e-8 relative) times the largest overlap eigenvalue. A **system** property — the basis set and the molecule — not a per-method switch, so RHF and UHF report the SAME count for the same inputs. **null when no SCF loop filled it**, never a fabricated 0.0; 0 is the well-conditioned answer. A non-zero value is **not** a smaller calculation: the run happened in the reduced orthonormal space and was mapped back, so `density`, `fock` and the energies are all in the full AO dimension. It exists because a silent truncation would be indistinguishable from a correct run, and a large diffuse basis is exactly where the removal is expected rather than exceptional. It is also the disclosure of **what the removal disengages**, and the only one: a nonzero count means the blocked diagonalization fell back to the plain `n`-dimensional solve and the `symmetry`/`symmetry_beta` blocks are absent **by construction** (§3.7) — a non-C1 run that trips the floor completes and returns the full-space answer instead of refusing the run for non-square coefficients |
| `total_energy_hartree` | number | Electronic plus nuclear repulsion, plus the `[dispersion]` correction when the run wrote one. The SCF loop is dispersion-free, so `electronic_energy_hartree` and the convergence residuals do not carry the correction |
| `electronic_energy_hartree` | number | 1/2 Tr[D (H + F)] |
| `spin_squared` | number \| null | UHF spin-contamination diagnostic; **null on RHF** (not applicable — the key is present with value null, never omitted, never a fabricated 0.0) |
| `populations` | object \| null | The population block (§3.2); null only when never computed |
| `moments` | object \| null | The electric moments (§3.3); same gating |
| `timings_ms` | object | `{ "total": <whole-run wall ms>, "scf_loop": <the Run*Scf call ms> }` |
| `resources_resolved` | object | The caps the run was actually executed under (§3.6) |
| `guess` | object | The initial guess: `ran` (**always present**) — the start the SCF actually used, `"gwh" \| "sad" \| "restart"`; `type` — the input's own word (`"core" \| "gwh" \| "sad" \| "restart"`), present exactly when the file wrote `[guess] type`; and `restart_path` — the checkpoint a restart read, present exactly when the run seeded from one. `type` and `ran` are two facts: `core` names the method's **default start**, which both paths run as the GWH guess, so a `type = "core"` run records `"ran": "gwh"` — publishing `"core"` there would name a zero start the run never built. An absent `type` is not a request and has no word (the null-honesty rule), and an absent `restart_path` is never an empty string |

`term_counters` (an instrumented ri_j run only) is documented in §3.8,
`certified_bound` (the direct family's machinery members only) in §3.9,
`qfmm_model` (a run that wired the composed-QFMM builder) in §3.10,
`symmetry`, `symmetry_beta` and `symmetry_blocking` in §3.7 — all **absent**
(never null) when their gating conditions do not hold.

In v1 the driver computes the population/moment block for **every completed run** —
converged or last-iterate density — so real output carries the
`populations`/`moments` objects; `null` is the not-computed state (covered
by the serializer's unit tests, not reachable from a completed run).

### 3.1.1 `orientation`

Present exactly when the run was calculated in a turned orientation
(`[symmetry] reorient`). `rotation` is a 3x3 matrix R, by rows: the run used
the coordinates R x for the positions x of the input. Every other result is
stated for the input's orientation and its atom order, except what belongs to a
solver or an orbital basis: the iterations and residuals of each response
column, and `hessian_salc` of `total_hessian`. Files with orbitals or
densities are in the turned orientation; multiply their positions and vectors
by the transpose of R to turn them back. A `Calculation` evaluation keeps the
molecule as given, runs as if `reorient = false`, and carries no orientation
block.

### 3.2 `populations`

Per-atom values in the molecule's canonical atom order, in **electrons**.

```json
"populations": {
  "mulliken": { "alpha": [...], "beta": [...], "total": [...], "spin": [...] },
  "lowdin":   { "alpha": [...], "beta": [...], "total": [...], "spin": [...] },
  "mayer": {
    "bond_orders":    [[...], [...]],   // nAtoms x nAtoms, symmetric, zero diagonal
    "free_valences":  [...],            // zero for RHF by construction
    "total_valences": [...]
  },
  "gopinathan_jug": {
    "bond_orders":    [[...], [...]]    // nAtoms x nAtoms, symmetric, diagonal included
  }
}
```

**RHF convention:** alpha == beta == D/2, so the spin arrays are identically
zero **by construction** — a consumer unfamiliar with the codebase could
misread an all-zero spin-population array as a bug; it is the documented,
correct RHF behavior.

### 3.3 `moments`

```json
"moments": {
  "dipole":     [0.0, 0.0, 0.0],                 // (d_x, d_y, d_z), e*a0
  "quadrupole": [[0.0, 0.0, 0.0],                // 3x3 symmetric, traceless
                 [0.0, 0.0, 0.0],                // Theta = 3M - Tr(M) I, e*a0^2
                 [0.0, 0.0, 0.0]]
}
```

The origin convention is the run input's coordinate origin **as given** — no
automatic recentering (recenter the molecule in the input file first if a
center-of-mass dipole is wanted).

### 3.4 Opt-in blocks

Each opt-in analysis block is emitted **only when the run requested the analysis**;
an unrequested block's key is **absent from the document** (not null — see
§3.5). This is the one asymmetry with `spin_squared`/`populations`/`moments`,
which are always present and use null.

| Key | Members | Units |
|---|---|---|
| `charges` | `hirshfeld`: array \| null, `voronoi`: array \| null — per atom, each flag-gated independently | electrons |
| `esp` | `charges` (per atom), `rms_error`, `point_count` | electrons; hartree; count |
| `eddb` | `total_population`, `atomic_populations`, `nobd_occupations` (descending), `central_atom_count`, `two_center_orbital_count` | electrons; counts |
| `fukui` | `nucleophilic` (f_A+), `electrophilic` (f_A-), `radical` (f_A0) — per atom, each vector sums to one | electrons |
| `nalewajski` | `bond_orders` (B(a,b)), `diatomic_covalent` (v_ab), `atomic_ionic_valence` (v_i_a), `atomic_covalent_valence` (v_c_a), `total_valence` — matrices symmetric, zero diagonal | electrons |
| `nocv` | `reference` (`"closed-shell"` for `rhf`/`rks`, `"unrestricted"` for `uhf`/`uks`), `electrostatic`, `pauli`, `orbital`, `orbital_unrestricted`, `binding_energy` (= E_mol - sum E_frag = elstat + pauli + orb), `fragment_energies`, `orbital_components`, `nocv_eigenvalues` (the +nu_k of each pair, signed tail), `nocv_eigenvalues_negative` (the -nu_k partners, same order), `orbital_components_alpha`/`beta`, `nocv_eigenvalues_alpha`/`beta`, `nocv_eigenvalues_alpha_negative`/`beta_negative` (the partners per spin). Which channel arrays are filled follows the reference: on `rhf` both the sign-paired closed-shell resolution (`orbital_components`) and the per-spin resolution of the same relaxation (`_alpha`/`_beta`) are filled; on `rks` the functional is spin-summed, so the closed-shell arrays carry the resolution and the per-spin arrays are empty (`orbital_unrestricted` repeats `orbital`); on `uhf` and `uks` the decomposition is the two spin channels, so `orbital_components` and `nocv_eigenvalues` are empty and only the `_alpha`/`_beta` arrays carry it (`orbital` equals `orbital_unrestricted`) | hartree; eigenvalues electrons |
| `density_at_nuclei` | `values` — rho(R_A) per atom in the molecule's canonical atom order | electrons/bohr³ |
| `qtaim` | `bond_critical_points` (each: `atom_a`, `atom_b`, `position_bohr`, `density`, `laplacian`, `ellipticity`, `eigenvalues` ascending, `bond_path` — the two gradient rays BCP -> nucleus), `other_critical_points` (`position_bohr`, `rank`, `signature_sum`), `unconverged_seeds` (3 each) | electrons/bohr³; electrons/bohr⁵ |
| `molden` | `file` — the path of the written Molden-format F-file | path |
| `xc_gradient` | `gradient` — dE_xc/dR at the converged density, 3 per atom in the molecule's canonical atom order; `energy_hartree` — the exchange-correlation energy the walk integrated. **Fixed density**: this is the exchange-correlation contribution to the nuclear gradient and never a total gradient | hartree/bohr; hartree |
| `total_gradient` | The total analytic nuclear gradient at a converged reference (`rhf` and `rks` closed-shell; `uhf`, `uks`, `rohf` and `roks` through the spin assembly): `gradient` (the terms summed, in the documented order), `terms`, `energies`, `sizes`, `counts`, `stationarity_residual`, `energy_residual_hartree`, and the spin reference's `reference_kind`, `spin_squared`, `num_occupied_beta` — the key table below | hartree/bohr for every gradient vector; hartree for the energies and residuals |
| `total_hessian` | The analytic nuclear Hessian at a converged reference: `hessian` (3N x 3N, atom-major), `response_contraction`, `response_asymmetry`, `path` (`"c1"` or `"irrep"`), `grid_symmetric`, `stationarity_residual`, `right_hand_side_skeleton_norm`, `right_hand_side_orbital_norm`, `right_hand_side_density_norm`, `response_iterations`, `response_residuals`, `counts` (`one_electron_pairs`, `two_electron_quartets`, `response_builder_calls`, `response_quartet_passes`, `response_densities`, `response_kernel_calls`, `response_grid_passes`), optional `hessian_salc`, `irrep_labels`, `irrep_block_sizes`, `reference_kind`, `spin_squared`, `num_occupied_beta` | hartree/bohr^2 for the matrices; hartree for residuals |
| `static_polarizability` | The static electric-dipole polarizability: `tensor` (3 x 3, atomic units), `response_asymmetry`, `response_iterations`, `response_residuals`, `response_builder_calls`, `response_densities`, `response_kernel_calls`, `response_grid_passes`, optional `reference_kind` | dipole^2/energy (atomic units); hartree for residuals |
| `stability` | Array of channel records, each with `coupling` (`"singlet"`, `"triplet"` or `"unrestricted"`), `symmetry` (`"plus"` or `"minus"`), `lowest_eigenvalue`, `lowest_eigenvector`, `residual`, `iterations`, `builder_calls`, `densities`, `kernel_calls`, `grid_passes` | hartree for the eigenvalue; hartree for the residual |
| `excited_states` | `coupling`, `method`, `reference_kind` (`"closed_shell"`, `"unrestricted"`, `"restricted_open_shell"`), `residual_tolerance`, `states`, `iterations`, `builder_calls`, `densities`, `kernel_calls`, `grid_passes`, `stationarity_residual`, `response`, and `gradient` with `gradient_root`. **Present** exactly when the input has an `[excited_states]` block; the three tables below | hartree unless named |

Each entry of `excited_states.states`:

| Key | Meaning |
|---|---|
| `state` | number, from 1 in the order of the energy |
| `energy_hartree`, `energy_ev` | energy relative to the reference; can be negative for spin-flip states |
| `total_energy_hartree` | the run's total energy plus `energy_hartree` |
| `relative_energy_hartree` | energy above the lowest computed state; spin-flip only |
| `residual` | residual norm, hartree |
| `oscillator_strength`, `transition_dipole` | from the dipole matrix element, atomic units; from the ground state, and for spin-flip states from the lowest computed state |
| `oscillator_strength_velocity` | from the gradient matrix element; absent for spin-flip states |
| `spin_squared` | `<S^2>`; absent when not computed (`rpa` on an unrestricted reference) |
| `multiplicity` | 2S + 1; absent for a mixed state and for unrestricted states |
| `irrep`, `irrep_group` | the symmetry label and its point group, for the orientation of the calculation; absent when undetermined |
| `nto_weights` | weights of the natural transition orbitals, descending |
| `pairs` | orbital pairs with weight at least 0.1: `spin` (`"spatial"`, `"alpha"`, `"beta"`, `"alpha_to_beta"`), `occupied`, `virtual` (orbital numbers from 1, all orbitals of the spin counted), `weight` |

`excited_states.gradient`:

| Key | Meaning |
|---|---|
| `state`, `total_energy_hartree` | the state and its total energy |
| `gradient` | total gradient, hartree/bohr, 3 per atom in the canonical atom order; the sum of the next two |
| `ground_gradient`, `excitation_gradient` | the gradient of the reference, and the derivative of the excitation energy |
| `dipole`, `unrelaxed_dipole` | dipole moment of the state with and without orbital response, atomic units |
| `reconstructed_energy_hartree` | the excitation energy recalculated by the derivative code |
| `lagrangian_asymmetry` | remaining derivative with respect to orbital rotations, hartree |
| `z_vector_iterations`, `z_vector_residual` | the solution of the orbital-response equation |

`excited_states.response`, all counts except the two times:

| Key | Meaning |
|---|---|
| `coulomb`, `exchange` | builder families of the response and of the reference Fock built again for it: `"direct"`, `"ri_j"`, `"qfmm"`; `"direct"`, `"link"`, `"ri_k"`, `"sn_k"` |
| `store`, `batch` | place of the trial vectors, and trial vectors per operator call |
| `resumed_iterations` | iterations taken over from a checkpoint |
| `coulomb_densities`, `exchange_densities` | Coulomb and exchange matrices built |
| `quartets` | four-index shell blocks evaluated |
| `fitted_elements` | three-index elements contracted by RI-J and RI-K |
| `grid_potential_blocks` | potential blocks evaluated by sn-K |
| `coulomb_seconds`, `exchange_seconds` | wall time; a pass that builds both counts as exchange |
| `vectors_written`, `vectors_read`, `bytes_written`, `bytes_read` | traffic of the trial-vector files |
| `peak_memory_bytes`, `peak_disk_bytes` | largest size of trial, image and work vectors in memory, and of the files |
| `checkpoints` | states written to continue from |

The three property blocks (`total_hessian`, `static_polarizability`,
`stability`) are opt-in: each is present exactly when its `[properties]` key
was requested and is absent otherwise. In particular, the spin-reference
members `reference_kind`, `spin_squared` and `num_occupied_beta` on a
`total_hessian` block are present only for a spin-resolved reference, and
`hessian_salc`, `irrep_labels` and `irrep_block_sizes` only on the
symmetry-adapted path. The `total_hessian` block also lists the response
contraction and the asymmetry before symmetrisation, so a reader can see the
exact numeric Hessian the run reports.
| `dispersion` | `form` (`"d3"` \| `"d4"`), `parameter_source` (`"method"` \| `"preset"` \| `"explicit"`), `parameter_set` (the preset name for `"preset"`, the method family for `"method"`; **absent** for `"explicit"`), `parameters` (the form's own key names: `s6, s8, rs6, alpha6, rs8, alpha8` for d3; `s6, s8, a1, a2, s9, alp` for d4 — the last two state the Axilrod-Teller-Muto term the evaluation sums), `energy_hartree` (the correction's own contribution to `total_energy_hartree`) | hartree; parameters are the form's published values |
`dispersion` is present exactly when the input wrote a `[dispersion]` block,
and absent otherwise — never a zero-filled block standing in for a correction
that was never evaluated. It carries the **resolved** values rather than the
input's words, so the number is reproducible from the document alone even when
the source was a preset lookup or the method family (§2.4).

`total_gradient` is present exactly when the input wrote
`[properties] total_gradient = true` and the run converged, and absent
otherwise — never a zero-filled block standing in for a gradient that was
never computed. It is admitted on all six SCF methods: the closed-shell lanes
(`rhf`, `rks`) take the closed-shell assembly and the open-shell lanes (`uhf`,
`uks`, `rohf`, `roks`) take the spin assembly. A request the assembly refuses
(a non-converged SCF, a non-stationary reference, a charged D4 molecule or one
with an element the D4 table does not cover) fails the run by name rather than
being recorded as an absent block.

| `total_gradient` key | Type | Meaning |
|---|---|---|
| `gradient` | array of 3N numbers | The total gradient, atom-major, in the molecule's canonical atom order |
| `terms.one_electron` | array of 3N | `d Tr(D h)/dR` at the fixed reference density |
| `terms.nuclear_repulsion` | array of 3N | `dE_nuc/dR`, the analytic pair sum |
| `terms.coulomb` | array of 3N | `dE_J/dR` |
| `terms.exchange` | array of 3N | `-(1/2) dE_K/dR`, the exchange as the closed-shell energy subtracts it |
| `terms.energy_weighted` | array of 3N | `-Tr(W dS/dR)`, `W = 1/2 D F D` the energy-weighted density at the reference's own Fock (the Kohn-Sham Fock on `rks`): the orbitals' coordinate response at a stationary reference.. At a stationary reference it equals the solved response term to first order in `stationarity_residual` |
| `terms.xc` | array of 3N | `dE_xc/dR` at the fixed reference density, the exchange-correlation skeleton term. **Present** exactly when the reference integrates a density functional (`rks`); **absent** on `rhf`, where no such term exists — a term nobody computed is absent, never a zero vector |
| `terms.dispersion` | array of 3N | `dE_disp/dR`. **Present** exactly when the input wrote `[dispersion]`; **absent** otherwise — a term nobody requested is absent, never a zero vector |
| `dispersion_tier` | string | The derivative tier the dispersion term was taken at: `"charge_relaxed"` for a `d4` correction (its C6 and C8 coefficients are differentiated through the coordination numbers and the EEQ charges). **Present** exactly when `terms.dispersion` is present and the form is `d4`; **absent** for `d3`, whose single zero-damping derivative has no variants, and when no correction was requested |
| `energies.electronic_hartree` | number | The reference SCF's electronic energy |
| `energies.reconstructed_electronic_hartree` | number | The derivative walks' own reconstruction of that energy; `energy_residual_hartree` is the difference |
| `energies.nuclear_repulsion_hartree` | number | The nuclear repulsion at the reference geometry |
| `energies.dispersion_hartree` | number | The correction's energy. **Present** under the same rule as `terms.dispersion` |
| `energies.total_hartree` | number | `electronic + nuclear_repulsion + dispersion` |
| `sizes` | object | `atom_count`, `num_basis_functions`, `num_occupied`, `num_virtual` |
| `counts.one_electron` | object | `orbital_pairs`, `overlap_tuples`, `kinetic_tuples`, `nuclear_tuples` — the one-electron derivative walk's counted cost |
| `counts.two_electron` | object | `bra_pairs`, `ket_pairs`, `quartets`, `screened_quartets` — the two-electron skeleton walk's counted cost |
| `stationarity_residual` | number | `max\|2 F_ai\|` at the emitted reference, hartree; at or below the assembly's `1e-6` gate on every emitted block |
| `energy_residual_hartree` | number | `\|E_reconstructed - E_electronic\|`, hartree; at or below `1e-8` on every emitted block |
| `reference_kind` | string | The spin reference's kind: `"unrestricted"` for UHF/UKS or `"restricted_open_shell"` for ROHF/ROKS. **Present** exactly when the gradient was assembled from a spin reference; **absent** on the closed-shell assembly |
| `spin_squared` | number | The spin reference's `<S^2>`; present under the same rule as `reference_kind`, absent on a closed shell |
| `num_occupied_beta` | int | The beta occupied count; present under the same rule as `reference_kind` (`num_occupied` stays the alpha count) |
| `terms.one_body` | array of 3N | The electrostatic embedding's gradient on the nuclei: the basis-center and Hellmann-Feynman derivatives of `Tr(V D)` for the point charges and the field, and the nuclei's classical interaction with them. **Present** exactly when `embedding` is present |
| `embedding` | object | The embedding the reference was converged in. Every key below is written and required on read (`ValidateEmbeddingRecordJson`); a missing key is refused as `io.embedding-key-missing`, an unknown one as `io.embedding-key-unknown`, a value outside its domain as `io.embedding-value-invalid`, a digest that is not the digest of the stored charges and field as `io.embedding-digest-mismatch`, and a block with neither charges nor field as `io.embedding-empty`. **Present** exactly when the run carried an embedding |
| `embedding.charges` | array | One object per charge, in term order: `position_bohr` (3 numbers, bohr), `charge` (e), `gaussian_exponent` (bohr^-2; `0` is a point charge) |
| `embedding.field` | object or null | `field_au` (3 numbers, hartree/(e bohr)) and `origin_bohr` (3 numbers); **null** when the run had no field |
| `embedding.kernel` | string | `"coulomb"`. The erfc (Ewald real-space) kernel is named and refused as `integrals.point-charge-kernel-erfc` |
| `embedding.digest` | string | 16 hex digits: the one-body term-list digest the gradient reference was stamped with; recomputed and compared on read |
| `embedding.charge_charge_energy_included` | bool | Always `false`: the charges' mutual energy is in no recorded energy |
| `embedding.external_gradient` | array of 3K | `dE/dC` for every charge position, hartree/bohr - the force a QM/MM driver adds to its own |
| `embedding.constant_energy_hartree` | number | The terms' density-free energy (nuclei in the external potential), included in `energies.total_hartree` |

The `total_gradient` block of a UHF/UKS/ROHF/ROKS run differs from a
closed-shell one by the spin reference's three keys (`reference_kind`,
`spin_squared` and `num_occupied_beta`). An electrostatic embedding adds the
`terms.one_body` gradient contribution and the `embedding` block (the charge
list, the field, the term-list digest and the force on the charges), both
present exactly when the run carried an embedding.

### 3.5 Null vs absent — stated precisely

A JSON consumer must distinguish three cases:

1. **Key present with a value** — computed, real output.
2. **Key present with null** — applies to `spin_squared` (RHF: not
   applicable), `populations`/`moments` (block never computed), and the
   inner `charges.hirshfeld`/`charges.voronoi` members (that analysis not
   requested). The key exists; the value is null.
3. **Key absent** — applies to the opt-in analysis blocks (`charges`, `esp`,
   `eddb`, `fukui`, `nalewajski`, `nocv`, `density_at_nuclei`, `qtaim`,
   `molden`, `xc_gradient`, `total_gradient`, `total_hessian`,
   `static_polarizability`, `stability`, `excited_states`) when the run did not request the
   analysis, to the inner `terms.xc` member of a present `total_gradient`
   block on `rhf` (the reference integrates no functional), to the inner
   `terms.dispersion`/`energies.dispersion_hartree` members of a present
   `total_gradient` block when the input wrote no `[dispersion]` block, to
   `dispersion` when the input wrote no `[dispersion]` block, to
   `certified_bound` (§3.9) when no Fock build reported the quantity, and to
   `qfmm_model` (§3.10) when the run wired no composed-QFMM builder. The key
   does not exist at all.

The serializer never emits a placeholder number for an unset value — null
(or absence) means "not computed", never "zero".

### 3.6 `resources_resolved`

The caps the run was actually executed under — the `[resources]` block
resolved (the resource caps).
Always present, defaults included, so a JSON consumer can always see the
enforcement state of a run.

| Key | Type | Meaning |
|---|---|---|
| `memory_cap_gib` | number | The process-memory ceiling in GiB the run was executed under (16.0 default; 0 = no input cap) |
| `thread_cap` | int | The OpenMP team ceiling the run was executed under (0 = all detected hardware threads; 1 = the serial path) |
| `in_process_cap_applied` | bool | Whether the driver's own hard cap was actually applied (false when already inside an external job — the benchmark harness gate or a CI runner — or on platforms without Windows job objects) |
| `cap_note` | string, present only when the cap was not applied | Why the hard cap was not applied (an audit note, never a failure) |
| `workspace_budget` | object, present on the budget path | The cap-minus-base workspace budget granted to the engine (the admission arithmetic): the capacity and the cumulative Create-time commit — ri_j_link, the direct family's adaptive seam, and the composed-QFMM runs (one shared budget reaches both nested halves, so the commit covers both Creates). Absent on the null-budget path (cap 0, or a cap at/below the modeled base) and for the gpu family |
| `mode_record` | object, present on the budget path | The engine's Create-time rung decision with its firing estimate terms — the budget path's executed-peak evidence (mode, predicted bytes, exclusions). On the composed-QFMM runs the record is the Coulomb (QFMM) half's decision; the exchange half rides the same shared budget (its commit is inside `workspace_budget.committed_bytes`, and the UHF run surfaces it under `exchange_mode_record`) |
| `exchange_mode_record` | object, present on UHF runs that reached the budget path | The UHF exchange half's rung decision (the UHF Fock builds from TWO builders — the direct coulomb/exchange pair or the composed-QFMM halves — and both admission-gate observations must be visible) — same shape as `mode_record`; absent on RHF runs (single-builder direct/ri_j_link; the composed-QFMM RHF half is not surfaced separately) and on the null-budget path |
| `selection` | object, present on every run that reached the resolution (the last member of the block) | The builder resolution record: what the run wires without an explicit key, why, and how an explicit request diverged from it, if at all. The pick follows the size ladder (`picked`) |
| `ri_tensor_mode` | object, present whenever the input NAMED either request key (`method.ri_tensor_mode` or `[diagnostics] force_disk_ri`) | The requested-vs-ran pairing of the RI tensor mode: `requested` / `resolved` / `outcome` / `reason` / `forced` (the block paragraph below, with the four outcome words). It exists because the mode record alone cannot answer what the input asked for on the paths where a request would otherwise leave no trace — a run with no `mode_record` (the lean arm, the null-budget path) and every family with no RI disk rung (a `disk` request on a direct/qfmm/gpu/lean run). Absent when both keys were omitted: an omitted key is the default request, and the disclosure rule makes a default the system's judgement rather than a request to record |
| `compute_profile` | object, present on every run that resolved a compute profile | The hardware input the certified fp32 lane's default was RESOLVED against, with the verdict read off it and the threshold it was compared against — the lane's *decided* record, where `certified_bound` is the same lane's *delivered* one (the block paragraph below). Unlike `ri_tensor_mode` this records no request — with ONE exception, and it is the exception that keeps the block readable: `certified_lane_forced` says the run's lane state did NOT come from this machine's verdict, because the input forced it (`[method] force_certified_lane`). A caller's explicit `use_certified_mixed_precision` request still resolves at one point and is not a property of the machine; the flag is the statement that it was made |
| `ri_chunk_bytes` | object, present whenever the input NAMED `method.ri_chunk_bytes` | The `ri_chunk_bytes` request record: `requested_bytes` / `outcome` / `reason` (the block paragraph below, with the two outcome words). It exists for the same reason its sibling does, on the key that had no record at all: the size hint is read at exactly ONE site — the `ri_j_link` family's disk-rung construction, where it lands in `DiskRiFockOptions.chunkBytes` — so on every other family, and on `ri_j_link` when a fitting in-memory rung rides, the run proceeded and the key was dropped without a word anywhere in the document. Refusing a size hint on a family with no chunking to size would be pedantic, so the run drops the request and the disclosure is this block. Absent when the key was omitted: an omitted key is not a request |
| `ri_orbit_expansion` | object, present whenever the input NAMED `method.ri_orbit_expansion` | The orbit-expansion request record: `requested` / `outcome` / `reason` (four outcome words below). It exists for the same reason its siblings do, on a key whose consumption is one branch deep: the engine it drives is inert until the `ri_j_link` arm hands it a reduction, so without this block a run that asked and engaged, a run that asked on a trivial group and engaged nothing, and a run that asked on another family altogether would serialize identically. `requested` is always written (a false request is a fact about the input); `reason` is absent when the outcome is `engaged` (the null honesty policy). Absent when the key was omitted: an omitted key is not a request |
| `eri_cache` | object, present whenever the input NAMED `method.eri_cache_bytes` | The in-memory ERI cache budget request's requested-vs-ran pairing (`RunEriCache`): `requested_bytes` — the input's value, verbatim; `granted_bytes` — the per-lane budget the driver handed the engine's options, equal to the request on every honoured route, recorded separately so a future lowering of the grant stays visible beside what was asked; `effective_bytes` — the budget the engine's Create-time decision actually FIRED: the `mode_record` cache term divided by three (the two payload lanes plus the entry map, the same quantity the engine's sure-fit clamp compared against the remaining workspace), taken as the minimum across the half-builds that made a mode decision so a UHF/UKS run reports its tightest half; `0` means the cache did not engage (the class-aware path, the LightPath), and the member is absent, never a fabricated zero, when no mode decision was made to read; and `clamped` — true when the fired budget fell below the grant (a Create-time sure-fit clamp, or a path that disengages the cache), false when the grant fired whole. The grant is what the driver handed over and the effective budget is what the engine did with it, so a consumer never reads the two as one number. **Presence rule:** present exactly when the input wrote the key, absent when it was omitted — including on the unrestricted legs, whose cap-derived grant is the system's own judgement rather than something the file asked for (the null-honesty rule its sibling request blocks follow). A request REFUSED BY NAME is a run that never reached serialization, so it has no block here |

The `workspace_budget` object — bytes, both monotone
cumulative counters of the engine's Create-time reservation:

| Key | Type | Meaning |
|---|---|---|
| `capacity_bytes` | int | The cap-derived capacity granted: `memory_cap_gib`·2³⁰, floored at 0 |
| `committed_bytes` | int | The engine's cumulative Create-time commit against the capacity (the admission arithmetic's final state) |

The `mode_record` object — the engine's rung decision and its firing estimate
terms (absent on the null-budget path, where no decision was made).
`mode` is the rung that fired; the byte keys are the admission arithmetic's
firing terms, `predicted_bytes` the firing estimate. On the driver's disk
route the record is DRIVER-SYNTHESIZED — no engine record exists there (the
ladder refused before deciding, and integrals cannot link storage): `mode` is
`"kDisk"`, `disk_bytes` the modeled dense on-disk payload,
`budget_bytes`/`remaining_at_decision` the budget context the refusal left
untouched, all other terms zero. Two admissions reach that route and the
record names which one did: `forced_disk` is `true` only on the
forced route and `false` on the ladder's own fallback, so a measurement cell can never
be read as a run the ladder sent to disk:

| Key | Type | Meaning |
|---|---|---|
| `mode` | string | `"kFastPath"` \| `"kLightPath"` \| `"kDisk"` — the rung that fired (the engine's enumerator vocabulary; `kDisk` appears only on the driver's disk route — no engine sets it). The two admissions of that route are told apart by `forced_disk`, not by a second mode word: the store that ran is the same one, and a consumer that filters disk cells keeps working |
| `forced_disk` | bool | Whether this record came from the FORCED diagnostic route rather than from a decision: `true` on the forced route — where the driver skipped the composed in-memory ladder entirely, so no `RiJkFockBuilder::Create` ran and `predicted_bytes`/the engine terms carry no decision (zero, as on the ladder's disk fallback) — and `false` on every engine rung decision and on the ladder's own disk fallback. Always present on a serialized record: an absent member could not distinguish the two admissions |
| `predicted_bytes` | int | The full footprint estimate of the admitted rung — the estimate the mode decision was made against, not the executed peak (the first-iteration tensor-class allocations are unmodeled) |
| `reserved_bytes` | int | Bytes actually reserved |
| `budget_bytes` | int | The workspace capacity the decision saw |
| `remaining_at_decision` | int | Capacity − committed at the decision point |
| `max_batch_bytes` | int | The largest shell-pair batch |
| `pair_store_bytes` | int | The pair store |
| `pattern_bytes` | int | The pattern-space table |
| `scratch_bytes` | int | The engine scratch |
| `structural_bytes` | int | The shell/block structures |
| `cache_bytes` | int | The ERI cache (0 when off) |
| `light_store_bytes` | int | The light rung's pair store |
| `chunk_arena_bytes` | int | The light rung's chunk arena |
| `chunk_pattern_bytes` | int | The light rung's pattern table |
| `chunk_index_bytes` | int | The light rung's chunk index |
| `light_shells_bytes` | int | The light rung's shell table |
| `chunk_pairs` | int | The light rung's chunk pair count |
| `disk_bytes` | int | The disk rung's modeled dense on-disk (uv\|P) payload `8·n²·nAux` (chunk stores are dense, so this is also the store file's payload). Zero on in-memory records; named in the model but never reserved from RAM (the driver's disk route synthesizes the record) |
| `tensor_bytes` | int | The dense ri_j tensor |
| `ri_matrix_bytes` | int | The retained n^2 x nAux Eigen copy of the tensor (the Create-time riMatrix); the metric factorization is `metric_bytes` |
| `task_list_bytes` | int | The SCF task list |
| `metric_bytes` | int | The metric factorization |
| `orbital_aux_bytes` | int | The aux-orbital intermediates |
| `outer_store_bytes` | int | The outer-shell store |
| `exchange_bytes` | int | The direct exchange |
| `exchange_scratch_bytes` | int | The exchange scratch |
| `pattern_excluded` | bool | Whether the pattern term was excluded from the estimate (the exclusion rules) |
| `tensor_excluded` | bool | Whether the tensor term was excluded (the C24H50/C60 light-path evidence: tensor excluded → the light rung) |
| `class_table_bytes` | int | The class-path table's footprint at Create: the on-demand restructured class table the admission gate sized. The sure-fit evidence — the class path disengages (see `class_path_disengaged`) rather than let this table overrun the budget |
| `class_path_disengaged` | bool | Whether the class path disengaged at Create: the symmetry-reduced class table could not fit the budget, so the plain screened path runs — never a hard failure, never a silent one (this flag is the record) |
| `concurrent_slots` | int | the Create-time authorized concurrent batch slots (the bounded-concurrency batch loop's k); 1 when the slots were never authorized; 0 only on the driver-synthesized disk record (no engine decision produced it). The runtime per-pass kEff can sit below it — the *observed* per-call concurrency is a FockBuildStats read (`FockBuildStats::concurrentSlots`), not part of this record |
| `default_team_size` | int | the decision's clamp-origin team read — `DefaultOmpTeamSize()` at Create on the budgeted path, the team the `k = min(...)` decision clamped against. A record with `concurrent_slots == default_team_size` ran team-clamped (k = the whole ceiling-bounded team, the k=5 reading of that diagnosis); one below it ran budget-clamped. 0 on the no-budget path (no decision, no read) |

The `exchange_mode_record` object — the UHF exchange half's rung decision.
UHF Fock builds from TWO builders — the direct coulomb/exchange pair or
the composed-QFMM halves — and both admission-gate observations
must be visible, so the exchange half's record serializes under its own
key with the same object shape as `mode_record`. Absent on the RHF runs
(single-builder direct/ri_j_link; the composed-QFMM RHF run's exchange
half is not surfaced separately) and on the null-budget path.

The `selection` object (absent members are omitted — the null honesty
policy of §3.5). Its shape is the selection record's. With no builder key the
run follows a size ladder: the direct family's lean (Schwarz-only) member at
n ≤ 1000, `ri_j_link` up to 2000, and `qfmm` above; a non-hybrid Kohn-Sham
run promotes `ri_j_link` above the lean member. `direct` (the budgeted
machinery), the disk routes and `gpu` run only as explicit opt-ins. One choice
spans two keys: `builder` names the FAMILY, `builder_member`
the member of it that actually ran:

| Key | Type | Meaning |
|---|---|---|
| `builder` | string | The builder the run actually wired — the FAMILY word |
| `builder_member` | string, present on every run that reached the resolution | The within-family MEMBER the run wired — the key `builder` cannot carry, since the family word stays the family word. `"lean"` when the direct family wired its lean (Schwarz-only) member (the auto-lean default at nBasis ≤ 1000, or the explicit `[builder] storage_tier = "lean"`); the family word itself on every other run (the machinery — an explicit `[builder] integral_family = "direct"`, its alias `in_memory`, or the absent key above the ceiling — and the RI-J/QFMM/GPU families). Always one of the two, so a consumer READS the member; `explicit_builder`'s absence is not that signal (the lean carve-out leaves it absent by design). Pinned against the family word by the driver's consistency test |
| `picked` | string, present on every run that reached the resolution | The builder the run wires WITHOUT an explicit `fock_builder` — the size ladder's pick. The driver-synthesized disk record carries no resolution and sets none |
| `reasoning` | string | The resolution's why, verbatim, one line. The opener names the request: `no fock_builder given: ...` for an omitted key, `explicit fock_builder <word> honored ...` for a request — the lean request carries its own text (it names no family word, so it must not borrow the omitted-key opener) |
| `explicit_builder` | string, present when the input named a builder family word | The input's explicit builder-family word (the request that won or fell back), in its CANONICAL spelling: `in_memory` is an accepted alias of `direct` (§2.1, the tier axis), both resolve to `kDirect`, and `kDirect` is spelled `direct` — so this member names the family that owns the requested tier, and an author who wrote the tier word reads back the family word for the same tier (`ToString`'s note, `io/include/qcx/io/run_input.hpp`). The lean carve-out: `[builder] storage_tier = "lean"` is the direct family's within-family member, not a family word, so it leaves this member ABSENT by design — the request is carried by `reasoning` and the choice it makes by `builder_member` |
| `warning` | string, present when the run diverged from the pick | The divergence text, written by three producers: the no-fock_builder size ladder walking down from the tier the size names to one this run can wire; the device-less `gpu` fallback ("no CUDA device is present"), whose explicit request is retargeted at the ladder's tier; and `method.enforce_certified_bound = true` rewriting a restricted run onto the direct family's machinery member (§2.1), the one divergence that overrides an explicit family or tier word. Apart from those, an explicit request is honoured as written. The driver also prints it to stderr as `qcx: warning: ...` — never a silent substitution |
| `approximation` | object, present when the run wired an approximate exchange builder **or** the aux selection carries a notice | The exchange-approximation disclosure: a run whose exchange half is not the exact two-electron kernel must say so, or a consumer reads an energy built from an auxiliary fit as though it came from exact quartets. Members: `exchange` — the contraction form the exchange was built in (the member word, so this and `builder_member` name the same thing), reading `"exact"` on a notice-only block; `aux_basis` — the auxiliary basis name IN EFFECT (the explicit `[basis].aux` when the input carried one, else the resolved auto-selection); `aux_notice` — the auxiliary-basis selection notice when the selection warns for its region (minimal bases, bases without polarization, diffuse-augmented bases, ECP/relativistic bases, and a JK request with no matched JK fit), **absent rather than null** when the selection is in no weak region; and `exchange_error` — the measured-error disclosure, present exactly when `exchange` names an approximated contraction. `exchange_error` members: `measured_per_atom_hartree` — the achieved per-atom exchange error of the path, measured against exact screened exchange at the same preset; `measured_on` and `measured_aux_basis` — the fixture and the auxiliary fit that measurement was taken on; `bar_per_atom_hartree` — the per-atom error budget of the preset this run is read against; and `bar_preset` — the preset word that bar belongs to. The measured number is a measurement, **not a bound**: a run on an uncharacterized fixture may sit on either side of it. **The block's `aux_basis` is the error class, and `[method] accuracy` does not bound it:** on an approximated-exchange run the preset governs the screening co-term only, so read the run's accuracy from the auxiliary fit this block names rather than from the preset. |
| `coefficients` | object, present only when a coefficients file was loaded (no current run loads one) | Provenance of the loaded coefficients file: `file_version`, `machine_class_key`, `basis_family_id`, `preset_id`, `borrowed`, and `scores` (always an empty array). `cell_key` is present when the best candidate's score came from a measured cell; `inflation` is present when `borrowed` is true. The builder actually chosen is in `builder` / `builder_member` / `picked` / `reasoning`. |

The `ri_tensor_mode` object — the
requested-vs-ran pairing of the RI tensor mode. It is written whenever the
input named EITHER request key — `[method] ri_tensor_mode` or
`[diagnostics] force_disk_ri` — whatever ran and whichever path the run took,
because the enforcement
contract's question ("did the request get what it asked for?") cannot be
answered by the mode record on the runs where a request would otherwise leave
no trace at all: the lean arm and the null-budget path carry no
`mode_record`, and a family with no RI disk rung never had one for this
question. `requested` is the request's word — `auto` or `disk` for the rung
selector, `forced_disk` for the force, which keeps the word because it names
the REQUEST, not a rung word; `resolved` is `"disk"`
when the storage-module disk-backed builder was wired and `"in_memory"` on
every other path (the engine's own rung is `mode_record.mode` where that
record exists); `outcome` relates the two, and `reason` explains it — present
unless the outcome is `"honoured"` (an absent reason is never a fabricated
"fine"). `forced` names the KEY the request came from: `true`
exactly when `[diagnostics] force_disk_ri` carried it, `false` for a rung
word — always present, so a reader can tell the two request sources apart
without the input file (a demoted forced request still reads `forced: true`;
`outcome` states what happened to it). The four outcome words:

| `outcome` | Meaning |
|---|---|
| `honoured` | The request got what it named: `auto` → in-memory, and `disk` / `forced_disk` → disk. The REQUEST did not have to change |
| `ladder_fit` | `disk` was permitted and a fitting in-memory rung rode. **Not a demotion**: the knob's documented inert-by-design contract — `disk` permits the ladder's last rung, it does not demand it — so a run that stays in memory is exactly what the request prescribes. Reporting it as a fallback would be the record lying in the direction opposite to the one this block exists to fix |
| `not_applicable` | The request had nothing to select on this run: the RI disk rung is the `ri_j_link` family's route, so a `disk` request on a direct / qfmm / gpu / lean run is recorded rather than silently dropped (the row the disclosure audit found missing) |
| `demoted` | The request could not be honoured and the best runnable arrangement ran instead, stated as such (a disclosed demotion is the expected outcome; a silent substitution is the forbidden one). `forced_disk` on a family with no `ri_j_link` disk route is the case in v1 |

The `ri_chunk_bytes` object — the outcome of the disk rung's
chunk-size hint, and the disclosure half of the key-split rule. It is written
whenever the input named `method.ri_chunk_bytes`, whatever the family and
whatever the run did with it: the hint's only consumer is the `ri_j_link`
family's disk-rung construction, so on a direct / qfmm / gpu / lean run — and
on `ri_j_link` when a fitting in-memory rung rides — the run proceeds exactly
as it would have without the key, and this block is the only place the
document says so. `requested_bytes` is what the input asked for, in bytes,
recorded in BOTH outcomes (a disclosure that did not say *what* was dropped
could not be told apart from any other key's drop); `outcome` is `"honoured"`
(the storage-module disk-backed store was constructed and took this chunk
size) or `"dropped"` (the run proceeded without it); `reason` explains a drop
— present on `"dropped"`, absent on `"honoured"` (an absent reason is never a
fabricated "fine").

The block deliberately does **not** reuse the sibling's four outcome words.
`ladder_fit` on `ri_tensor_mode` means the request was NOT lost — a fitting
memory rung is what a `disk` request prescribes — while the same physical run
DROPS this hint, because the rung that would read it never engaged. One word
with opposite polarity in two sibling blocks would have to be decoded rather
than read, and the two blocks are read side by side: one run emits
`ri_tensor_mode.outcome = "ladder_fit"` and `ri_chunk_bytes.outcome =
"dropped"`, and each statement is true of its own key. The two drop texts
follow the sibling's discipline (two facts, two texts): a family with no disk
rung at all, and the `ri_j_link` route that has one but did not engage.

The `compute_profile` object — the machine's measured fp32/fp64
FMA-throughput ratio, and the verdict the certified fp32 lane's default was
read off it. The quantity is a RATIO and never a label: the certified lane's
enablement asks whether fp32's throughput premium covers the lane's routing
and conversion overhead, and a label answers a different question — this tree
has already had a wrong label in exactly this place (the FMA flag read from
the wrong CPUID leaf, which made the whole AVX2 micro-GEMM tier dead code on
a machine that has FMA). A measured ratio cannot be wrong that way; it can
only be noisy, which is why its noise rides along.

| Key | Type | Meaning |
|---|---|---|
| `source` | string | Which probe produced the numbers: `"host"` (the CPU-side register-bound SIMD FMA micro-benchmark, `backend/host_compute_profile.hpp`) or `"device"` (the CUDA probe, read behind its `GpuProbeFloorGiB` cap gate). The driver selects it from the family the run WIRES — the host arm for a CPU family, the device arm for a GPU one — so a device number can never arrive as a host reading or the reverse. That inversion is not hypothetical: a device ratio of 31.2 reaching a CPU builder would turn the *host* lane ON on a machine that measured 2 |
| `fp32_gflops` / `fp64_gflops` | number | The measured per-precision FMA throughput, scalar FLOP and SIMD lane width included (0.0 = unmeasured). Clock- and core-dependent: never compare them across machines. The ratio below is the portable quantity |
| `ratio` | number | `fp32_gflops / fp64_gflops` (1.0 = unmeasured). On a mainstream x86 host the peak is a SIMD lane-width fact — 8 fp32 lanes against 4 fp64 lanes under AVX2 — so it reads ~2, half the lane's 4.0 threshold; a scalar host reads ~1 |
| `measured` | bool | Whether an actual measurement produced the numbers above. This is what keeps a MEASURED 1.0 (a scalar machine, no fp32 premium) apart from the UNMEASURED 1.0 (no probe at all). The verdict is off either way — the record is not |
| `simd_lane` | bool | Whether the host probe ran its SIMD lane (256-bit AVX2 FMA) or its scalar reference lane. Always false for a `"device"` source |
| `pairs` / `ratio_spread` | int / number | The timed lane pairs the ratio was estimated from, and the spread of the per-pair ratios (max − min). The estimator is a min-of-pairs peak; the spread is the instrument's own noise, recorded so a reading can be judged rather than trusted. Both are 0 for a `"device"` source, whose probe measures once |
| `certified_lane_default` | bool | The verdict: the lane's default for this machine, i.e. `ratio > certified_lane_min_ratio`. The lane's DEFAULT, never a caller's explicit request — not the lane's state on a forced run: read `certified_lane_forced` beside it |
| `certified_lane_forced` | bool | `true` when the input FORCED the lane through `[method] force_certified_lane` rather than letting the verdict above decide it — the one member of this block that is not a property of the machine. **Always present**, on the `mode_record.forced_disk` rule: an absent member could not distinguish a forced run from a probed one. The block keeps publishing what the probe measured and what its verdict would have been, so a forced run reads `certified_lane_forced: true` BESIDE its own `certified_lane_default` — never infer the lane's state from `certified_lane_default` alone |
| `certified_lane_min_ratio` | number | The threshold the ratio was compared against — `qcx::integrals::kCertifiedLaneMinRatio` (4.0), carried rather than copied so a consumer does not have to re-derive the rule. io cannot include the integrals policy; the driver fills it from the one definition |

The block is present on every run that resolved a profile and absent when none
applied. A device-arm run whose cap gate closed still carries the block with
`source: "device"` and `measured: false` — the arm applied and measured
nothing, which is a different statement from "no probe applies".

### 3.7 `symmetry`, `symmetry_beta`, `symmetry_blocking`

The post-SCF full-group labeling record (`[symmetry] full_group` is
on by default). `symmetry` carries the RHF channel or the UHF alpha
channel; `symmetry_beta` the UHF beta channel (UHF runs only). Both are
**absent** when the stage did not run — a C1 molecule (the trivial group
carries no information), `[symmetry] full_group = false`, a group the
stage cannot realize, or **the linear-dependence removal** (§3.1) — never a
fabricated C1 record. The fourth cause is the one a reader cannot infer from
this block alone, and it is stated in the form the record is read in:

> **Point-group blocking was requested for this run and DEMOTED.** The
> linear-dependence removal left the working space `numKept`-dimensional, so
> the blocked diagonalization fell back to the full `n`-dimensional solve and
> the full-group labeling/symmetrization stage did not run. **Reason:** the
> removal is a numerical threshold on the overlap spectrum and does not
> respect the group action, so the kept space is a union of irreps only by
> accident — the stage's contract (one label per MO column of the
> `n`-dimensional set, the full-group average of the `n x n` density) is a
> full-space contract. **Evidence:** this run's own
> `num_removed_overlap_directions`, nonzero exactly when the demotion
> happened; a run that removed nothing is UNUSED-AND-UNCHANGED, and its count
> is 0.

That is the whole record of the demotion: the count is the fact and this block
is its consequence, so nothing is stated twice. The MO coefficients
are not repeated here: the Molden export (§3.4) carries them; the labels
and the subspace records reference MO columns in coefficients order.

| Key | Type | Meaning |
|---|---|---|
| `full_group` | string | The detected full point group (`"C2v"`, `"Dinfh"`, ...) |
| `abelian_reduction` | string | The computational (Abelian) group the SCF actually used — the reduction of the full group |
| `labels` | array of strings | The per-MO Mulliken labels, one per coefficient column, in coefficients order |
| `irrep_indices` | array of ints | The irrep index of each MO (the Abelian-group column of the labels) |
| `canonicalized` | array of objects | The degenerate subspaces the stage canonicalized (rotated to diagonalize the Fock sub-block): `{ "irrep_label": "E", "mo_indices": [..] }` |
| `straddled` | array of objects | The degenerate subspaces that straddle a canonicalization boundary and kept the SCF's arbitrary partners: `{ "irrep_label": "E", "mo_indices": [..] }` |
| `symmetrization_subset` | array of strings | The finite irrep subset the density symmetrization averaged over |
| `averaged_element_count` | int | The number of elements averaged by the symmetrization |
| `degeneracy` | object | The degeneracy check the labels support (§3.7.1) |

#### 3.7.1 The `degeneracy` check

The labelling stage labels every MO by its full-group irrep. A full irrep of
dimension `d >= 2` forces its MOs into degenerate sets whose cardinality is a
multiple of `d`; a calculation whose group mandates degenerate partners and
whose Fock expectations do not show them has broken numerical symmetry, and this
object makes that break explicit: it is the run's own verdict on its own
labels.

| Key | Type | Meaning |
|---|---|---|
| `verdict` | string | `"passed"` (at least one irrep-mandated set found, every set intact), `"failed"` (at least one set's cardinality is not a multiple of its irrep's dimension) or `"no_multiplets"` (nothing to judge: every irrep of the detected group is one-dimensional, or no energy cluster grouped two columns under one multi-dimensional irrep — never a pass borrowed from an empty test) |
| `tolerance_hartree` | number | The energy-clustering cut the check ran under (`kManifoldEnergyTolerance`, 1e-06), emitted so the verdict is readable without the source |
| `multiplet_count` | int | The number of mandated sets recorded (intact and broken alike) |
| `broken_multiplet_count` | int | The subset of the above whose cardinality is not a multiple of the irrep dimension |
| `multiplets` | array of objects | Every mandated set, in ascending order of its lowest MO column: `{ "irrep_label": "E", "dimension": 2, "mo_indices": [4, 5], "spread_hartree": 4.2e-09, "intact": true }` |

The check is a REPORT, never a refusal: the SCF's numbers and the
canonicalized density are untouched by it. It partitions the energy-sorted
columns into clusters whose consecutive gaps are within `tolerance_hartree`,
groups each cluster by irrep label, and records every group of one of those
irreps — **including a singleton**. A singleton record is how a split partner
appears: two one-column records of dimension two, each with `"intact": false`,
which is the numerical-symmetry-breaking signal. `spread_hartree` is the
largest minus the smallest Fock expectation of the set within its cluster; a
singleton's spread is 0 and it is the CARDINALITY that carries the break
there. Clusters whose only members are one-dimensional irreps produce no
record, so a C2v molecule (every irrep one-dimensional) reports
`"no_multiplets"` rather than a vacuous pass.

The object is filled by the SAME pass that canonicalizes the degenerate
partners, so the check and the rotation read one partition of the same
energy-sorted columns — the two can never disagree. It is present on every
present `symmetry`/`symmetry_beta` block (the stage always runs its check),
and absent with the block.


The **`symmetry_blocking`** object beside them is the blocking guard's own
decision record — whether the irrep blocks were actually USED — and its shape
follows the method's channels. On the **unrestricted** path (UHF/UKS) it is `{ "alpha": <report> | null, "beta": <report> | null }`, both channel
keys written whenever either channel disclosed. On the **restricted** path the object IS the single report — the keys below at the
object's own level — with no channel wrapper, because the restricted path has
one Fock and therefore one channel. A document carries one shape or the other:
the restricted path never emits `alpha`/`beta`, and the unrestricted path never
emits the bare form.

| Key | Type | Meaning |
|---|---|---|
| `action` | string | The guard's decision, one of `"kUsed"` (every diagonalization ran on the irrep blocks), `"kDemoted"` (some ran blocked and some ran the plain solve — the run walked both paths), `"kRefused"` (blocking was requested and never ran) or `"kUnavailable"` (the linear-dependence removal left a non-square orthogonalizer, so no blocked solve could be served and no Fock was measured). `"kNotRequested"` is never a word: that state is the block's absence. The word is the DECIDING code's own (`scf/src/rhf.cpp` on the restricted path, `scf/src/uhf.cpp` per spin on the unrestricted one, through the driver's `MakeRunSymmetryBlocking`), never re-derived from the counts beside it |
| `blocked_solve_count` | int | Diagonalizations that ran on the irrep blocks |
| `plain_solve_count` | int | Diagonalizations that ran the plain `n x n` solve — the guard's refusals, and the finalizer's re-diagonalization |
| `generator_commutator_norms` | array of numbers | The relative commutator norms `‖[F_orth, A(g_j)]‖_F / ‖F_orth‖_F` of the WORST measurement of the channel, one per generator of the computational group, so a reader can VERIFY the decision instead of taking it; they always explain `max_generator_commutator_norm`. Empty when nothing was ever measured (`"kUnavailable"`) |
| `max_generator_commutator_norm` | number | The largest relative commutator norm the channel measured; read it against `tolerance`. 0 when nothing was measured |
| `tolerance` | number | The threshold the norms were compared against (`kSymmetryAdaptationTolerance`, 1e-08), emitted so the numbers are readable without the source |

**Presence rule:** the object is absent when the guard's decision is
`kNotRequested` — no basis set supplied, a C1 molecule, an unrealizable group
— and, inside a present unrestricted block, a channel that disclosed nothing
is **null**, never a fabricated `kUsed`. A consumer therefore cannot read
blocking-was-used off a run that never asked, and an `action` word cannot be
present without a report behind it. The blocked
diagonalization equals the plain one only while the spin Fock commutes with the
group — a property of the SOLUTION, not of the nuclear framework — so the
run's own JSON must record when blocking was demoted mid-run; otherwise the
record would read as though the irrep blocks had been used.

### 3.8 `term_counters`

The cost-calibration block of an instrumented `ri_j_link` run:
the engine-emitted subset of the cost-table backbone's `ri_j` term vector
(the record contract's `EMITTED_COUNTER_VECTORS["ri_j"]`). Exactly five
keys, all non-negative INTEGER per-run totals over the whole SCF run (not
per iteration); a term whose work never occurred reports 0 — never
omission, never null:

```json
"term_counters": { "x": 1726, "p3": 118820, "g3": 16682642, "qx": 4017936, "gx": 25281856 }
```

| Key | Meaning |
|---|---|
| `x` | The 3-center machinery's aux pair-class engagements |
| `p3` | The screened 3c orbital pair-class engagements |
| `g3` | The 3c ERI kernel weight (the primitive-pair-product sum) |
| `qx` | The nested direct exchange's screened quartet count |
| `gx` | The nested direct exchange's ERI kernel weight |

The exact count moments are defined by the engine instrument
(`ri_engine.hpp` `RiTermCounters`); the vector's `s`/`p` geometry terms
and the `qx_occ` occupancy product are model terms — derived by the fit,
never emitted. The block is **present** exactly when the run was
instrumented: the `ri_j_link` builder with a `[scf] trace_file` set (every
main-SCF BuildFock call then carried the per-call stats sink the exchange
counts ride — the snapshot is complete). Absent on every other run — a
non-ri_j kind or a trace-less ri_j run — never a fabricated block.

### 3.9 `certified_bound`

The certified mixed-precision bound block of a run on the direct
family's **machinery** members: the fp32 lane's accumulated
density-weighted kernel-bound sum, in hartree. The builder computes this
per Fock build (each fp32-routed quartet's kernel bound times its
max-|D| block weight — an upper bound on the Fock-element error that
quartet's fp32 arithmetic delivered, per `fock_build.hpp`); the driver
hands the recorder's per-call reduction to the record instead of
discarding it, which is what this block adds:

```json
"certified_bound": { "calls": 20, "last_call_ha": 1.3e-3, "max_call_ha": 2.1e-3,
                     "enforced": false, "demoted": false, "budget_ha": 0.0,
                     "routed_ha": 0.0, "routed_quartets": 0, "fell_back_to_fp64": false }
```

| Key | Type | Meaning |
|---|---|---|
| `calls` | int | Main-SCF Fock builds the block summarizes — every build that carried the bound out-parameter, converged or last-iterate. Never 0 in a serialized block |
| `last_call_ha` | number | The final observed call's bound sum: the build whose Fock matrix the reported energy belongs to. This is the per-call quantity a preset sweep's "bound sum" column records |
| `max_call_ha` | number | The largest bound sum over the observed calls — the conservative single-call reading |
| `enforced` | bool | The global budget enforcement's comparison ran on the final observed call ([method] enforce_certified_bound, §2.1). False = it did not run: either the key was not set, or the route demoted it (`demoted` below). On false the four measured members below are the enforcement's zero defaults, **not** measurements |
| `demoted` | bool | The final observed call's route could not carry the comparison (the LightPath chunk loop, an engaged precision ladder), so the comparison was skipped and the build ran exactly as an enforcement-off build. `enforced` stays false on such a call - `demoted` is what separates "the key was not set" from "the key was set and this route could not carry it". Always written inside a present block |
| `demoted_reason` | string | Why the comparison was skipped, in the engine's own words. Present exactly when `demoted` is true - the verdict is always written, the reason only when there is one |
| `budget_ha` | number | The budget the accuracy preset derived for that call: `PresetEnergyBudget(accuracy)` less the call's screened-out bound sum less the ladder's slack (`CertifiedBoundBudget`). `0.0` is a real budget — the screening co-term consumed the preset's target |
| `routed_ha` | number | The final observed call's **routed** bound sum — the routing gate's own a-priori bound units, summed over the quartets the gate admitted. This is the quantity compared against `budget_ha`, and it is **not** `last_call_ha`: that one is the delivered kernel-bound sum, roughly four to five orders larger per routed quartet on the measured fixtures (`certified_budget_test.cpp` prints both) |
| `routed_quartets` | int | The final observed call's **admissions** — the fp32 task list the routing pass produced, i.e. what the comparison was run on, not what survived it. Stays positive on a fall-back; `0` only when the gate admitted nothing |
| `fell_back_to_fp64` | bool | The comparison's verdict on the final observed call: the routed sum exceeded the budget, so the build ran its whole quartet set on the fp64 lane — the same quartet set on the same code path as a lane-disabled build, and the two agree **bit for bit**: since the fixed-order join (`internal/fixed_order_reduce.hpp`) a direct build of one density on one code path is deterministic, and `certified_budget_test.cpp` measures that identity rather than assuming it. That determinism is the BUILDER's; a whole SCF trajectory can still move between runs at the eigensolver/DIIS level, and that is a different, separately measured floor |

**The enforcement members are one reading, not two blocks.** They answer
the question the delivered bound cannot: whether the lane was *allowed* to
run. A run at the operating presets reads `enforced: true`,
`routed_ha` ≈ 7.5e-5 against `budget_ha` ≈ 7.7e-11,
`routed_quartets` ≈ 6.1e5 and `fell_back_to_fp64: true`
(`last_call_ha: 0.0`) on the 106-BF C4H10/def2-SVP fixture — the
preset-derived budget refuses the lane by about six orders of magnitude on
the bound sum, which is what the measured enforcement verdict is
(`certified_budget_test.cpp`).
A consumer must therefore never read a zero `last_call_ha` on an enforced
run as "the lane had nothing to do": the block's `fell_back_to_fp64` says
the budget refused it, and `routed_quartets` says how much it refused.

**A demoted call is not an unenforced one, and the block says which.**
When `[method] enforce_certified_bound` is set but the final call's route
cannot carry the comparison — the LightPath chunk loop, an engaged
precision ladder — the build is not refused: it skips the comparison,
records `demoted: true` with `demoted_reason`, and runs exactly as an
enforcement-off build. `enforced` is false there because the comparison
did not run; `demoted` is what keeps that reading apart from a run that
never set the key. `demoted` and `demoted_reason` describe the same final
observed call as `enforced`.

The block is **present** exactly when the seam observed at least one Fock
build that actually carried the bound out-parameter, and **absent**
everywhere it cannot be backed: the direct family's lean member (the
Schwarz-only builder computes no such bound at all — it has no fp32 lane),
the RI-J/QFMM/GPU families (no bound out-parameter), and the UHF branch —
never a fabricated block, and never a fabricated 0.0 that would read as
"certified with zero error". The seam observes *inside* the branch that
selects the out-parameter form (the `requires` test on `BuildFock`), so a
shorter-form builder — one whose `BuildFock` is never handed the pointer,
and which therefore never writes it — cannot contribute an observation at
all: the fields are filled from the builders that reported them and from
no others.

A **present** block whose bound reads `0.0` is a true zero, not an
absence: the machinery builder ran and its certified lane delivered
nothing. That is the expected reading at `accuracy = "kTight"` (the
routing threshold `MixedPrecisionThreshold(kTight)` is 0.0, so the gate
routes no quartet), and it is also the reading on small systems at the
looser presets, where the a-priori gate `C_class·1e-7·Q_bra·Q_ket·dMax`
exceeds the preset threshold for every quartet. The gate is a **routing
criterion, not an error cap** — a `0.0` bound records that the fp32 lane
contributed nothing to this run, never that the run is exact.

### 3.10 `qfmm_model`

The model the composed-QFMM builder's Coulomb half **actually ran**, and the
accuracy the far field was held to.
Present in a document exactly when the run wired that builder —
`[builder] integral_family = "qfmm"`, however it was reached (the explicit
family word or the size ladder's own tier), on both method types, and on
the null-budget path as well as the budget path. Absent on every other
family, never a fabricated block (the `certified_bound` rule); deliberately a
member of the result rather than of `resources_resolved.mode_record`, which
is absent on exactly one of those paths.

The block exists because the builder's model parameters are **defaults**, not
input keys: two runs that agree on every input key could otherwise differ in
the objects under the multipole expansion, the far-field sets, and the Fock
matrices, with nothing in the record to say so. The defaults are the
product-distribution extent ball and the width-theta separation test aimed at
each preset's own angle; the midpoint-padded extent and the surface-ball test
remain in the engine's vocabulary but are not defaults. The model is not
selectable from any input key (§2.3), so it cannot be requested, refused or
dropped — it can only be stated here.

| Key | Type | Meaning |
|---|---|---|
| `extent_model` | string | The geometry model the octree and the interaction lists were built over: `"kProductBall"` (the centre and radius of the pair's significant product distribution — the object the multipole expansion is actually of; the default) or `"kMidpointBound"` (the conservative midpoint-padded bound, reachable from the engine's vocabulary only). |
| `separation_mode` | string | The well-separatedness test: `"kWidthTheta"` (distance × theta against the nodes' box half-widths — the default, and the form the preset ladder's own angles were derived against) or `"kSurfaceBall"` (surface-to-surface — distance against the nodes' charge radii plus a buffer — the engine's other form, which no input key reaches; `[method] theta` overrides the ANGLE and cannot name a test). |
| `separation_k` | number | The surface-ball buffer, in units of max(rA, rB): 0 the bare touching test, positive the multipole error bound's buffer, **negative the degenerate gate** (nothing well separated — the far field is empty and the build is the exact restricted near-field direct build). Read it under `"kSurfaceBall"` ONLY: the engine records the parameter of the test that RAN and writes 0.0 here under `"kWidthTheta"` — a don't-care of a test that never read it, not a claim that the touching test ran. Every run this driver wires takes the default test, so the block a run document carries names `"kWidthTheta"` and reads 0.0 here; the surface-ball value comes from the engine's own callers. |
| `theta` | number | The resolved theta of the built octree — the centre-to-width parameter, and the angle the build classified with. Read it under `"kWidthTheta"` only, and read it WITH `separation_mode` rather than alone. Three inputs resolve here: `[method] theta` absent is `ThetaForPreset(accuracy)` — the rung's own aim, 0.45 at kLoose, 0.3 at kNormal, 0.0 at kTight; a written theta > 0 is that value; a written theta < 0 is the degenerate gate, 0.0. **theta <= 0 is "never well separated"**: the far field is empty, and `geometric_far_pair_count` reads 0 beside it. The member reads 0.0 under `"kSurfaceBall"`. |
| `error_aware_admission` | bool | Whether the error arm was armed: admission consulted the preset's error budget as well as the separation test, so the interactions the far field admitted are the ones the budget certifies rather than everything the geometry admitted. `false` on every build that did not ask for the arm, which is the default at every preset — and `false` is then a statement about the **arm**, never about the budget: the keys below record the bound's verdict on that build either way. |
| `far_field_budget` | number | The preset's far-field error budget, in hartree — the whole budget the far field was held to, of which `per_interaction_budget` is one interaction's share. |
| `per_interaction_budget` | number | The error share each far interaction was allowed, in hartree: `far_field_budget` split over the geometrically admissible pairs. It reads 0 when there are no far pairs — the absence of a share, not a share of zero. |
| `geometric_far_pair_count` | int | The far field's own interaction count: the pairs the separation test admitted, and the denominator `per_interaction_budget` was split over. It is the **geometric** count — the far field the build would have had without the error arm — so it is unchanged on a run whose arm moved pairs away; `pairs_moved_to_near_field` carries that beside it. |
| `pairs_moved_to_near_field` | int | How many pairs the separation test admitted and the budget refused, computed into the near field instead. 0 on a build that did not arm the error arm, and on an armed build whose budget admitted the whole geometric far field. |
| `fell_through_to_cap` | int | How many far interactions ran at the order cap with their a-priori truncation bound still above their share of the budget — the count of interactions that missed their share of the budget. **0 while `error_aware_admission` is `true`**, because that arm admits only what the bound certifies; a nonzero count therefore names a build the bound does **not** certify. It is not the measured error: the bound is a worst-case-over-distributions bound rather than a prediction, so a nonzero count beside an inside-budget energy is the honest record of exactly that and not a contradiction between the two. |
| `worst_truncation_bound` | number | The worst interaction's truncation bound at the order cap, in hartree: the largest bound over the far field, and the number to read `per_interaction_budget` against — **divide it by that share** for how far outside the budget the worst interaction sits. It reads 0 when there are no far pairs: the absence of a worst interaction, never a certified one. |
| `certified_near_field_lane` | bool | Whether the near-field direct builder the run **constructed** had the certified mixed-precision (fp32) lane enabled: `QfmmOptions::useCertifiedMixedPrecision` (default true) resolved against the preset's own gate (`MixedPrecisionThreshold`: 1e-8 at kLoose, 1e-10 at kNormal, 0.0 at kTight — that preset's strict pins are fp64-only). Written on every present block, so `false` states the lane (switched off, or the kTight gate) rather than leaving it to an absent-key inference. It is the builder-creation **policy**, not a per-quartet delivery tally: the nested builder still routes each quartet by its own density-weighted bound, so `true` means the lane was enabled for the near field, not that every pair took it. The far field is fp64 by construction and is not this member's subject. |

**The seven budget keys say whether the far field met the accuracy it was
held to.** The far field's accuracy control compares each interaction's
a-priori truncation bound against that interaction's share of the preset
budget; an interaction whose bound still exceeds the share **at the order
cap** runs at the cap with the budget missed. Without these keys, two runs
whose JSON differed only in the energy would be indistinguishable, and a
reader would have no way to tell that the model named beside them had run
outside its accuracy. `fell_through_to_cap` is that count and `worst_truncation_bound` is
the size of the worst miss; `per_interaction_budget` is the share to read the
bound against, and `geometric_far_pair_count` the denominator that share was
split over. `pairs_moved_to_near_field` and `error_aware_admission` say
whether the error arm acted on the admission at all. **The keys are written on
every present block**, with the arm's own flag as the answer for the builds
that did not arm it — the `certified_bound` rule: a consumer takes the flag as
the state of the arm rather than inferring it from an absent key, and never
reads an absent budget key as "the budget was met".

**The near-field lane is a separate disclosure**. The near field
of a composed-QFMM build is a nested restricted direct builder, and whether it
was created with the certified mixed-precision lane enabled is a decision
`QfmmJBuilder::Create` makes — the `QfmmOptions` request against the preset's
own gate — where the request is the engine's default (true) unless the input
writes `[method] qfmm_near_field_certified_lane`, and the gate itself is never
an input. Two runs with
the same model and the same budget can differ in the arithmetic that served
the near-field pairs, so the record states which lane policy was used: without
it, an energy from a lane-enabled near field and one from an fp64 near field
would be indistinguishable. `certified_near_field_lane` is written
on every present block — `true` at kLoose/kNormal by default, `false` at
kTight's fp64-only gate or when the input's lane key is `false` — and it is
the lane's POLICY at builder creation, never a per-quartet tally: the nested
builder still routes each quartet by its own density-weighted bound. The QFMM
near field passes no precision ladder into that builder, so the policy is
complete. A run that wired no composed-QFMM builder carries no block, and
therefore no lane statement at all.

**Both words are written, because they are independent facts.** The extent
model and the separation test are separate choices (the engine's vocabulary
holds all four combinations); a record carrying one word would make the other
invisible in the place it lives. The values keep the engine's
**enumerator vocabulary** — the `mode_record.mode` precedent
(`"kFastPath"`/`"kLightPath"`, not a new lowercase vocabulary) — so a reader
can grep the word a record carries in the source that chose it.

**The values are the engine's, not the driver's.** The block is filled from
`QfmmJBuilder::ModelRecord()`, forwarded through `QfmmHfFockBuilder::
ModelRecord()` (the composed builder is the one the driver holds), because the
theta resolution — the preset's value, the explicit override, and the gate
that every absent-theta run at a gate-preset resolves to — is decided inside
`QfmmJBuilder::Create`. A driver that recomputed it could disagree with the
build it describes, which is the rule the `ri_orbit_expansion` block states
for the same reason.

The states a reader must be able to separate, as the driver tests assert them
(H2/STO-3G, `[builder] integral_family = "qfmm"`; the count column is the far-pair count
that fixture's own geometry admits, and this fixture admits none — the count
is what moves on a chain: the driver's chain runs on the shared alkane
fixture record 0 at kTight (all three chains), 9 (C6) / 2080 (C12) / 73785 (C24)
at kLoose and 0 (C6) / 517 (C12) / 33404 (C24) at kNormal. Four of those
cells are pinned in the driver's chain runs — C6 kTight, C12 kLoose, C24
kLoose, C24 kNormal — each to the number its own run recorded):

| Input | `extent_model` | `separation_mode` | `separation_k` | `theta` | `geometric_far_pair_count` |
|---|---|---|---|---|---|
| `accuracy = "kNormal"`, no `theta` | `kProductBall` | `kWidthTheta` | `0.0` | `0.3` | `0` |
| above + `theta = 0.5` (the angle overridden) | `kProductBall` | `kWidthTheta` | `0.0` | `0.5` | `0` |
| above + `theta = -1.0` (the degenerate gate) | `kProductBall` | `kWidthTheta` | `0.0` | `0.0` | `0` |
| `accuracy = "kTight"`, no `theta` (the rung's own gate) | `kProductBall` | `kWidthTheta` | `0.0` | `0.0` | `0` |

### 3.11 `fock_plan`

The Fock-build planner's decision, present exactly when the input wrote
`[builder] coulomb_half`, `[builder] exchange_half` (§8.6) or
`[builder] exchange_screen` (§8.7):

```json
"fock_plan": {
  "coulomb":  { "role": "coulomb", "provider": "direct", "provider_class": "direct_screened",
                "kernel": "exact", "accounting": "H+2J" },
  "exchange": { "role": "exchange", "provider": "ri_jk", "provider_class": "density_fitted",
                "kernel": "density_fitted", "accounting": "K",
                "aux_basis": "def2-universal-jkfit" },
  "same_provider": false,
  "mixed": true,
  "constraints": ["auxiliary_basis", "option_scope", "exchange_capability"],
  "reasoning": "..."
}
```

- `provider` is the family word of the provider that supplies the half;
  `provider_class` is its equivalence class (`direct_screened`, `density_fitted`,
  `combined`, `fast_multipole`); `kernel` is the half's kernel class (`exact`,
  `density_fitted`, `fast_multipole`).
- `accounting` is the provider's NATIVE convention (`H+2J`, `2J`, `H-K`, `K`) —
  what the family's own builder returns, before the driver's half adapter
  converts it to the composition contract. The converted output is always the
  contract's `H+2J`/`H-K`, so this word is what tells the families apart; a
  reader assembling the Fock applies the adapter's documented conversion (the
  ri_j_link Coulomb half gains H; the full-RI pair gains H on both halves and
  its Coulomb half is doubled).
- `aux_basis` is present only when the half's provider consumes one.
- `same_provider` is true when one family supplies both halves — one builder,
  one Create and one shared shell-quartet pass; `mixed` is true only when both
  halves exist and come from different families (two builders, no shared
  intermediate). A Coulomb-only plan (a pure Kohn-Sham functional) is neither.
- `exchange` is **absent** exactly when the run builds no exchange term (a pure
  Kohn-Sham functional), never zero-filled.
- `constraints` lists the constraint words the planner evaluated, in check
  order: `coulomb_matrix` (the Kohn-Sham energy seam's separate J[D]),
  `per_spin_adapter`, `auxiliary_basis`, `disk_rung`, `device_boundary`,
  `option_scope` and `exchange_capability`.
- The block records a DECISION the wiring then executes. A plan the v1 wiring
  cannot execute — a mixed pair other than direct-with-`ri_j_link`/`ri_jk`, or
  any mixed plan on a per-spin lane — is refused by name before serialization,
  so a present block is a block whose providers ran.

### 3.12 `xc_screening`

The exchange-correlation grid's screening counters, summed per SCF
iteration, present exactly when a Kohn-Sham run performed at least one
iteration and absent on every Hartree-Fock run (or a Kohn-Sham run that
stopped before its first Fock build). The counts describe WORK, not time —
they are valid under any machine load, and no timing cell exists beside
them.

The example below is measured from a C10H22/STO-3G PBE run (72 contracted
basis functions). Its first two rows are shown: the first sums the seed and
first-iterate integrations, the second a single iterate.

```json
"xc_screening": {
  "per_iteration": [
    { "iteration": 1, "evaluations": 2, "points": 1097784, "batches": 44446,
      "density_weight_terms": 10368, "shell_tests": 57084768, "shell_keeps": 31384946,
      "ao_fetches": 1074978, "ao_slots_evaluated": 46551734, "ao_slots_dense": 79040448,
      "contraction_pairs": 4230267500, "contraction_pairs_dense": 11381824512 },
    { "iteration": 2, "evaluations": 1, "points": 548892, "batches": 22223,
      "density_weight_terms": 5184, "shell_tests": 28542384, "shell_keeps": 15697308,
      "ao_fetches": 537572, "ao_slots_evaluated": 23279672, "ao_slots_dense": 39520224,
      "contraction_pairs": 2115413856, "contraction_pairs_dense": 5690912256 }
  ]
}
```

- `iteration` is the 1-based SCF iteration the row is attributed to — the
  Fock build count. A row opens when the iteration's Fock build begins and
  closes when the next one begins, so it carries EVERY grid integration made
  between the two builds: the Fock build's own evaluation and the energy
  path's evaluation of the density the build produced. `evaluations` says how
  many integrations were summed into the row (at least one), so a row whose
  attribution a reader doubts can be audited rather than trusted. On an
  ordinary converging run the first row carries two integrations (the seed
  density and the first iterate) and each later row one; an SCF that reruns a
  trajectory adds rows, because the counts measure the work done.
- `points` is the number of LIVE (nonzero-weight) grid points integrated;
  `batches` the point batches walked. Both are properties of the grid alone,
  so per integration they repeat across the rows of one run; a row that summed
  two integrations carries twice their value, which is the first row of an
  ordinary converging run.
- `density_weight_terms` counts the shell-density-weight setup terms per
  evaluation: `AOCount^2` on a closed-shell evaluation (one shared pass over
  one density matrix) and `2 * AOCount^2` when the two spin densities differ.
  A row sums its evaluations, as every count in the row does.
- `shell_tests` counts every significant-shell test, `shell_keeps` the tests
  that kept the shell.
- `ao_fetches` counts the live points that kept at least one shell (the
  points that entered the AO tier); a point with no significant shell
  contributes to `points` but not to `ao_fetches`.
- `ao_slots_evaluated` is the AO-slot count actually evaluated over the kept
  shells, `contraction_pairs` the kernel's work `2 * slots^2` over those
  slots. `ao_slots_dense` and `contraction_pairs_dense` are the DENSE
  denominators the same integration would cost with no screening at all
  (`points * AOCount` and `2 * points * AOCount^2`), so the two pairs state
  the screened fraction beside the work. The identities
  `ao_slots_dense == points * AOCount` and
  `contraction_pairs_dense == 2 * points * AOCount^2` hold by construction.
- The block is the run's own account of the grid term's cost: it exists
  because the screening's saving was measurable only in-process, and a record
  that named the grid it built could not say what that grid did.

### 3.13 `exact_exchange`

Present exactly when a Kohn-Sham run integrated a functional whose exact exchange
carries a long-range `erf(omega r)/r` term (`cam_b3lyp`); absent on global
hybrids, pure functionals and Hartree-Fock runs. It states the functional's
`ExactExchangeParts()` and what the combined-kernel exchange walk did, summed
over the SCF's calls:

| Key | Type | Meaning |
|---|---|---|
| `full_range` | number | The `1/r` exact-exchange fraction (`0.19` for `cam_b3lyp`) |
| `long_range` | number | The extra `erf(omega r)/r` fraction (`0.46` for `cam_b3lyp`) |
| `omega` | number | The range-separation parameter in bohr^-1 (`0.33` for `cam_b3lyp`) |
| `kernel_fingerprint` | int | `TwoElectronKernel::Fingerprint` of the combined kernel (ordered terms and exact coefficient/parameter bits) |
| `coulomb_pair_bound_count` | int | Canonical pairs in the Coulomb Schwarz table held by the exchange builder (the K walk's Coulomb channel; a direct J half uses the same table, RI-J does not) |
| `exchange_pair_bound_count` | int | Canonical pairs in the combined-kernel `Q^K` Schwarz table the K walk used |
| `j_screened_quartets` | int | Screened quartets of a direct J half, summed over the SCF's Fock calls (0 on an RI-J Coulomb half, which contracts no screened quartets) |
| `j_block_visits` | int | J-half contraction visits counted through the call stats |
| `k_candidate_quartets` | int | The K walk's kernel-neighbour-list quartets, summed over calls |
| `k_union_quartets` | int | The K walk's evaluated-union quartets, summed over calls |
| `k_quartets_evaluated` | int | K-walk integral blocks evaluated, summed over calls |
| `coulomb_blocks_evaluated` | int | K-walk blocks in which the Coulomb channel was evaluated |
| `erf_blocks_evaluated` | int | K-walk blocks in which the `erf` channel was evaluated |
| `k_block_visits` | int | K-walk contraction visits, summed over calls |
| `kernel_walks` | int | Combined-kernel K-walk calls in the run |
| `screening_preset` | string | The run's accuracy preset word (`kTight`, `kNormal` or `kLoose`) |
| `screening_threshold` | number | The density screening threshold of that preset |

The J and K halves are separate walks in this build: the J half is the pure
Coulomb build (direct machinery or RI-J), and the K half is the direct builder's
attenuated kernel walk with `Q^K` bounds. `coulomb_blocks_evaluated` and
`erf_blocks_evaluated` count each evaluated block once per channel whose
coefficient is non-zero, because the dual-channel recurrence evaluates both
channels in the same block.

### 3.14 `plan`

The resolved algorithm plan: the SCF axes the run chose, where each value came
from, the deterministic planning pass's counted work, and one human log line.
Present on every run that reached the plan resolution.

```json
"plan": {
  "version": 2,
  "source": "fallback",
  "calibration": null,
  "axes": [
    {"name": "coulomb", "value": "direct", "source": "fallback"},
    {"name": "exchange", "value": "direct", "source": "fallback"},
    {"name": "exchangeScreen", "value": "quartet", "source": "fallback"},
    {"name": "integralStore", "value": "lean", "source": "fallback"},
    {"name": "device", "value": "cpu", "source": "fallback"}
  ],
  "nIter": null,
  "crossoverIterations": null,
  "counts": {"pairs": 0, "w_q": [0, 0, 0, 0, 0, 0, 0, 0, 0], "visits": 0,
             "w_3c": [0, 0, 0, 0, 0, 0, 0, 0, 0], "farPairs": 0, "m2l": 0, "storeBytes": 0},
  "admissible": [],
  "log": "plan: direct/direct/quartet integralStore=lean device=cpu by the size ladder (no calibration installed); no time prediction"
}
```

- `source` is `"model"`, `"mixed"` or `"fallback"`. Without an installed
  calibration it is `"fallback"`, `calibration` is null, and no prediction key
  (`estimatedSeconds` on the block, `predictedSeconds` on an axis or an
  admissible entry) is emitted - the fallback claims no prediction rather than
  reporting a zero.
- `axes` lists every SCF axis in the fixed order: `coulomb` (`direct` | `ri_j`
  | `qfmm`), `exchange` (`direct` | `ri_jk`), `exchangeScreen` (`quartet` |
  `link` | `none`), `integralStore` (`lean` | `in_memory` |
  `blocked` | `disk`), `device` (`cpu` | `gpu` | `gpu_split`). Each axis's `source` is `user`,
  `preset`, `model` or `fallback`.
- `counts` is the deterministic planning pass's integer work count (no
  timing): `pairs` canonical shell pairs, `w_q` the quartet work unit summed
  per L bucket, `visits` the candidate visits (for a mixed plan such as
  ri_j_link the sum of the RI candidate triples and the direct exchange
  candidate quartets), `w_3c` the 3-index work unit summed per L bucket,
  `farPairs` and `m2l` the QFMM far-field interaction and M2L term counts, and
  `storeBytes` the counted integral-store bytes (store bytes only, not a
  peak-resident estimate).
- `admissible` lists the admissible plans the model considered; empty in the
  fallback.
- `response` is present exactly when the input has an `[excited_states]` block.

Version 1 listed `responseStore` and `responseBatch` among the `axes` of every run, always with the
same values. Version 2 replaces them with `response`:

```json
"response": {
  "axes": [
    {"name": "coulomb", "value": "ri_j", "source": "reference"},
    {"name": "exchange", "value": "direct", "source": "reference"},
    {"name": "store", "value": "in_memory", "source": "fallback"},
    {"name": "batch", "value": "32", "source": "fallback"}
  ],
  "dimension": 3600, "densitiesPerVector": 1, "vectorsPerIteration": 8,
  "calibration": null, "nIter": null,
  "candidates": [
    {"store": "in_memory", "batch": 32, "memoryBytes": 0, "diskBytes": 0, "builderCalls": 1,
     "readBytes": 0, "writtenBytes": 0, "fits": true}
  ],
  "log": "response plan: ri_j/direct store=in_memory batch=32 by the fixed order (no calibration installed); no time prediction"
}
```

- `coulomb` and `exchange` have the source `reference`: the response is the derivative of the SCF
  energy and takes its approximations. `store` and `batch` are `user`, `model` or `fallback`.
- `candidates` are the two stores with 32, 16, 8, 4, 2 and 1 trial vectors per call, in memory
  first; an input key reduces them, and without `store_directory` there are none on disk.
  `memoryBytes` counts trial, image and work vectors and the density, Coulomb and exchange
  matrices of one call; the work buffers of the integral code are not in it. `readBytes` and
  `writtenBytes` are per iteration, the first at a full subspace. `fits` compares with
  `resources.memory_cap_gib` and `excited_states.disk_limit_gib`.
- Without an applied calibration the first candidate that fits is taken. With one, every candidate
  has `predictedSeconds` and the smallest is taken. A calibration is applied only when it was
  measured on the same processor, build and thread count and has rates for the preset and the
  families; `log` says what is missing. This build installs none.

## 4. Units

| Quantity | Unit |
|---|---|
| Energies (`*_energy_hartree`, `rms_error`, all `nocv` energies) | hartree |
| Coordinates in the input file | Ångström by default; **`[molecule] units` names the unit**, and the parser converts to Bohr ONCE at the file boundary. Every coordinate the record reports (QTAIM, `density_at_nuclei`) is Bohr |
| Dipole | e·a0 |
| Quadrupole | e·a0² |
| Populations, charges, valences, ESP fit charges, Fukui, EDDB, NOCV eigenvalues | electrons |
| Density at the nuclei (`density_at_nuclei.values`), QTAIM `density` | electrons/bohr³ |
| QTAIM `laplacian`, `eigenvalues` | electrons/bohr⁵ |
| `timings_ms` | milliseconds, wall clock |

## 5. Limits and unsupported combinations

The errors below are what a user actually sees when a limit is tripped.

**Element-count limits:**

- **Hirshfeld and the `sad` guess: Z <= 19.** The promolecular fragment
  densities and the SAD guess come from the same atomic-multiplicity table:
  `the SAD atomic-multiplicity table (v1, Z <= 19) does not cover element Z = <N>`
- **Nalewajski-Mrozek and NOCV: Z <= 19.** Both use the Aufbau
  shell-degeneracy table:
  `the Nalewajski-Mrozek Aufbau table covers Z = 1..19` /
  `the Aufbau table covers Z = 1..19`
- **DFT grids: Z <= 94.** The Bragg-Slater radii are tabulated for
  Z = 1..94; a heavier atom is refused by name
  (`grid.becke-partition.bragg-slater-radius`).
- **Dispersion: D3 Z = 1..94, D4 Z = 1..85.** The D3 reference-data table covers
  Z = 1..94 and excgrid refuses elements above it (translated to `kUnimplemented`
  with the dispersion context); D4 refuses radon and heavier elements by name:
  `dispersion: form "d4" does not cover element Z = <N> (the D4 data cover
  Z = 1..85)`. The limit is a table's end, not a design boundary — a higher
  element is refused rather than answered from a partial table.

**Dispersion limits:**

- **D4 evaluates at the molecule's own total charge.** The D4 charge model
  is solved at the request's total charge, so a charged molecule is evaluated
  at its own charge rather than refused; `form = "d3"` is charge-independent.

**Method limits (v1, rejected before any computation):**

- **Range-separated exact exchange:** `cam_b3lyp` is wired on the `direct`
  FastPath and `ri_j_link` builders (and the mixed `direct` Coulomb plus
  `ri_j_link` exchange pair) only; `lean`, `qfmm`, `ri_jk`, the device builders
  and the size-ladder default on a small molecule are refused by name
  (`driver.range-separated.builder-unserved`). Requests for the certified fp32
  lane or certified-bound enforcement are refused
  (`driver.range-separated.precision-request-unserved`, the kernel walk runs
  fp64), and properties that still consume only the full-range scalar -
  ETS-NOCV (`driver.range-separated.nocv-unserved`) and analytic gradients
  (`driver.range-separated.gradient-unserved`, including the fixed-density
  `properties.xc_gradient` block) - are refused before SCF rather than built
  with the long-range part dropped.

- `ri_jk` runs on RHF (`integrals RiFullFockBuilder`, the composed `F = H
  + 2 J_RI - K_RI` with no nested direct-exchange call), on UHF through its
  per-spin adapter, and on the Kohn-Sham lanes (`MakeRiFullKsHalf`: H added to
  both halves and the factor of two onto the Coulomb one). What still refuses
  on those lanes is `gpu`/`gpu_split` and the `ri_j_link` disk rungs.
  **On this path `[method] accuracy`
  governs the SCREENING CO-TERM ONLY**: the preset's budgets bound the
  screening truncation, while the run's error against exact K is the error of
  the auxiliary fit named in
  `resources_resolved.selection.approximation.aux_basis` — tightening the
  preset does not improve that fit, and no reading of this key may infer
  otherwise. **What that key DOES stage on this path is the path's own preset
  mapping, stated once in code**
  (`integrals/include/qcx/integrals/accuracy.hpp`): the screening thresholds
  are the preset's `SchwarzThreshold` and — once the auxiliary-pair density
  screen lands — its `DensityThreshold`, never a second table; the auxiliary
  QUALITY is **not a preset knob**, because `RiExchangeRequiresJkFit` returns
  true at all three presets (a JK-optimized fit is required at every rung, and
  a J-only fit is refused outright), so `accuracy` may never be read as a
  request for a better or a coarser fit; and the per-atom error the path is
  measured against is the preset's own `RiExchangeErrorBudgetPerAtom`. The
  measurement against that bar is taken per preset, both sides at the same
  one, in that validation cell (`integrals/tests/ri_jk_validation_test.cpp`).
  **That measurement reaches the run record**: an
  approximated-exchange run emits the achieved per-atom error beside this
  run's preset bar in
  `resources_resolved.selection.approximation.exchange_error` (§3.6), with the
  fixture it was measured on, so a reader of an energy this path produced can
  size it from the JSON alone. The value's own home is
  `RiExchangeWorstMeasuredPerAtomError`, in this same mapping file.
- UHF with `gpu` or `gpu_split` (no per-spin adapter), and the `ri_j_link`
  disk rungs on UHF and the Kohn-Sham lanes.
- RHF with a `sad` guess (the SAD fragment inputs are UHF-only in v1). RHF
  accepts `core`, `gwh`, and `restart`; `core` and `gwh` take the RHF loop's
  default start, the GWH guess — `core` means "the method's default start",
  not the zero matrix. `restart` is the run-restart read (seeds the
  last-iterate density plus DIIS history); it replaces the guess entirely, so
  a resumed run's first iteration is the saved iterate's continuation.
- UHF with `guess restart` or `scf.checkpoint_file` — both the restart read
  and write are RHF-only in v1 (the RHF solver is the one whose options carry
  the `ScfRestartState` seed); UHF supports guess `core`, `gwh`, and `sad`.
- RHF `guess restart` of a checkpoint that is not an RHF store (UHF store,
  or a store of another molecule/basis — the fingerprint group check), or
  of a missing/corrupt file: refused before the SCF, never a silent
  fallback to the GWH start.
- ETS-NOCV on a restricted open-shell run (`nocv_fragments` + `rohf`/`roks`)
  — the restricted reference is one spatial orbital set, so the per-spin
  formulation cannot run on it, and no transition-state Fock exists from the
  ROHF effective operators (`F_c`/`F_o`); the missing formulation is named in
  the refusal, and the combination is rejected up front.
- A `nocv_fragments` index outside the file's atom rows.
- `enforce_certified_bound` on an **unrestricted** run (`uhf`/`uks`) —
  the per-spin wiring never assigns the enforcement option, so no route on
  those legs can report the bound the claim asserts; the run fails with
  `kUnimplemented` naming the method. A RESTRICTED run is never refused for
  its builder: a route that cannot carry the enforcement is demoted to the
  direct family's machinery member with the divergence in
  `resources_resolved.selection` (§2.1), and inside `BuildFock` the
  LightPath chunk loop and an engaged precision ladder run with the
  comparison skipped and the demotion recorded in `certified_bound`
  (§3.9) — the key is never silently dropped on any run that serializes.
- `force_certified_lane` on a route that runs no reachable fp32 lane — the
  direct family's **lean** member (the default at `nBasis <= 1000`, whose
  builder has no fp32 lane and no such field), and the RI-J/QFMM/GPU
  families (whose own lanes do not read the request). The key is never
  silently dropped: the run fails with `kUnimplemented` naming the route
  and the remedy instead of computing as if it were absent. Unlike
  `enforce_certified_bound` above, the refusal also fires at
  `accuracy = "kTight"` on the routes that COULD honour it: that preset's
  `MixedPrecisionThreshold` is 0.0 by construction, so the lane is off
  there whatever the request says — accepting the key would be the silent
  no-op the enforcement contract forbids.

## 6. Worked example

The input below is the H2 STO-3G fixture of `driver/tests/run_driver_test.cpp`
(`kH2Toml`). The JSON below shows the result blocks described here for that
input, with some always-present blocks omitted for brevity (timings vary by
machine):

```toml
[molecule]
charge = 0
multiplicity = 1
atoms = [
    ["H", 0.0, 0.0, 0.0],
    ["H", 0.74084809526419992, 0.0, 0.0],
]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
accuracy = "kTight"

[builder]
integral_family = "direct"
storage_tier = "in_memory"

[scf]
max_iterations = 100
energy_tolerance = 1e-8
density_tolerance = 1e-6
use_diis = true
```

```json
{
  "converged": true,
  "electronic_energy_hartree": -1.8310000394614827,
  "iterations": 2,
  "moments": {
    "dipole": [
      4.440892098500626e-16,
      0.0,
      0.0
    ],
    "quadrupole": [
      [
        0.6258891072758024,
        0.0,
        0.0
      ],
      [
        0.0,
        -0.31294455363790163,
        0.0
      ],
      [
        0.0,
        0.0,
        -0.31294455363790163
      ]
    ]
  },
  "populations": {
    "gopinathan_jug": {
      "bond_orders": [
        [
          0.4999999999999991,
          0.4999999999999991
        ],
        [
          0.4999999999999991,
          0.4999999999999991
        ]
      ]
    },
    "lowdin": {
      "alpha": [
        0.49999999999999956,
        0.49999999999999956
      ],
      "beta": [
        0.49999999999999956,
        0.49999999999999956
      ],
      "spin": [
        0.0,
        0.0
      ],
      "total": [
        0.9999999999999991,
        0.9999999999999991
      ]
    },
    "mayer": {
      "bond_orders": [
        [
          0.0,
          0.9999999999999996
        ],
        [
          0.9999999999999996,
          0.0
        ]
      ],
      "free_valences": [
        0.0,
        0.0
      ],
      "total_valences": [
        0.9999999999999996,
        0.9999999999999996
      ]
    },
    "mulliken": {
      "alpha": [
        0.4999999999999999,
        0.4999999999999999
      ],
      "beta": [
        0.4999999999999999,
        0.4999999999999999
      ],
      "spin": [
        0.0,
        0.0
      ],
      "total": [
        0.9999999999999998,
        0.9999999999999998
      ]
    }
  },
  "schema_version": 57,
  "spin_squared": null,
  "timings_ms": {
    "scf_loop": 0.839,
    "total": 21.0072
  },
  "total_energy_hartree": -1.1167143251757685
}
```

What to notice in this output:

- `spin_squared` is present with value `null` — the RHF case (§3.1). The
  O2 UHF pin below shows the value case.
- `mulliken`/`lowdin` totals are exactly 1.0 per hydrogen and the spin
  arrays are identically zero — the RHF convention (§3.2), not a bug.
- `mayer.free_valences` is zero — RHF by construction.
- The dipole is the zero vector to within floating-point residue (the
  x-component is ~4.4e-16, the pin test asserts 1e-7); the quadrupole is
  present, nonzero, and traceless (0.6259... − 2 × 0.3129... = 0) — both
  moments are always emitted (§3.3).
- `gopinathan_jug.bond_orders` carries the diagonal (0.4999... everywhere)
  — the G-J matrix includes the diagonal, unlike `mayer.bond_orders`.
- No opt-in analysis key (`charges`, `esp`, `eddb`, `fukui`, `nalewajski`,
  `nocv`, `density_at_nuclei`, `qtaim`) appears anywhere — none was
  requested (§3.4).

### Other pin fixtures

| Run | Pin values |
|---|---|
| H2O STO-3G RHF (`kH2oToml`) | total −74.96292827; dipole y 0.67898079210 e·a0; O mulliken total 8.3663559645 |
| O2 STO-3G UHF SAD (`kO2Toml`) | total −147.63394678545018; `spin_squared` 2.0034108576810308; mulliken spin [1.0, 1.0] (one unpaired electron per oxygen); dipole zero by symmetry |

## 7. Schema version

Every JSON result carries an integer `schema_version`. Consumers should key on
it and ignore keys they do not use: fields may be added in later versions. The
number increments when a JSON consumer must notice a change: a key added or
removed, a unit changed, or a nullability rule changed. An input alias that
resolves to an existing canonical value does not change the record and does not
increment it. This build writes `schema_version` **62**.

## 8. Builder selection

A run selects three independent axes, one question each:

| Axis | Values | Input key |
|---|---|---|
| `integral_family` | `direct` \| `ri_j_link` \| `ri_jk` \| `qfmm` | `[builder] integral_family` |
| `storage_tier` | `lean` \| `in_memory` \| `blocked` \| `disk` | `[builder] storage_tier` (`lean` and `in_memory` only) |
| `execution_backend` | `cpu` \| `gpu` \| `gpu_split` | `[builder] execution_backend` |

`integral_family` chooses where the integrals come from; `storage_tier` chooses
where the working set lives; `execution_backend` chooses which processor runs
the build. `in_memory` is an alias of `direct`; `lean` leaves the family slot
empty (the size ladder still picks the family) and selects the direct family's
lean member. `storage_tier = "disk"` is requested through
`[method] ri_tensor_mode` (or forced with `[diagnostics] force_disk_ri`), and
`blocked` is reported by the full-RI engine's own rung; both are refused at
`[builder] storage_tier`. `gpu_split` is reported but not requestable as a
whole builder.

### 8.1 The single-word key

`[method] fock_builder` is accepted as a single-word shorthand for these axes:
`direct` (or `in_memory`), `lean`, `ri_j_link`, `ri_jk`, `qfmm` or `gpu`.
Writing it together with any `[builder]` key is refused by name, because the
two forms express one request. Prefer the `[builder]` axes. Unknown words on
any axis are refused with the accepted list.

### 8.2 The `builder_axes` record

Always present, at the top level beside `method` and `functional`:

| member | type | meaning |
|---|---|---|
| `integral_family` | string | `direct` \| `ri_j_link` \| `ri_jk` \| `qfmm` — what ran |
| `storage_tier` | string | `lean` \| `in_memory` — the tier the selection resolved |
| `execution_backend` | string | `cpu` \| `gpu` — what ran |
| `requested_by` | string | `axes` \| `fock_builder` \| `ladder` — which input form produced it |
| `legacy_spelling` | string | the single-word `[method] fock_builder` setting when that form was used; absent otherwise |
| `deprecated_key` | string | `method.fock_builder`; present exactly with `legacy_spelling` |
| `exchange_screen` | string | `quartet` \| `link` \| `none` — the exchange screen the run used |
| `link_threshold` | number | present for `link`: the preset's density threshold tau |
| `link_walk_threshold` | number | present for `link`: tau/4, the LinK walk's internal threshold |
| `link_quartets` | integer | present when the LinK screen ran: the run's total kept canonical quartets |

All members are read from the resolved selection, not from the input. The rung
records under `resources_resolved` report the disk and blocked tiers; this
block reports only the selection's tier.

### 8.3 Per-half keys

Two optional keys refine the whole-builder selection per half:

| key | values | meaning |
|---|---|---|
| `[builder] coulomb_half` | `direct` \| `ri_j_link` \| `ri_jk` \| `qfmm` | the family whose half adapter supplies J |
| `[builder] exchange_half` | the same four words plus `sn_k` | the family whose half adapter supplies K; `sn_k` is the exchange-only semi-numerical provider |

An unwritten half defaults to the resolved whole-selection family (the
`integral_family` axis if written, otherwise the size ladder's pick), so one
key can split a default selection without restating it. `storage_tier = "lean"`
remains legal when a direct family supplies at least one half and governs that
half's member. A family axis naming one family beside a half key naming another
is a refinement, not a contradiction: the family axis supplies the unwritten
half.

Example: direct Coulomb with density-fitted exchange:

```toml
[builder]
coulomb_half = "direct"
exchange_half = "ri_jk"
```

`ri_jk` is the tree's density-fitted K (occ-RI-K from the full-RI builder).
`exchange_half = "ri_j_link"` is also accepted and names the RI-J link
family's exchange half, the nested direct kernel; the record's
`fock_plan.exchange.kernel` says `"exact"` there. `exchange_half = "sn_k"` names
the semi-numerical exchange provider (provider class `semi_numerical`, kernel
`semi_numerical`, bare `K` accounting); it is exchange-only, so
`integral_family = "sn_k"` and `coulomb_half = "sn_k"` are refused. The provider
table entry carries `capabilities.secondDerivatives = false`, so a plan that
needs second derivatives (Hessian, CPHF-on-nuclei) is refused before costing.

A half key is refused together with `[method] fock_builder`, and a pair that breaks
a constraint is refused naming the constraint and the half: the separate
Kohn-Sham J[D] energy seam, a per-spin lane whose provider has no per-spin
adapter, a fitted half with no auxiliary basis, the RI disk rung, the device
backend, and the whole-builder keys `method.ri_orbit_expansion` and
`method.eri_cache_store` on a mixed plan. Mixed pairs run only on the
restricted lanes (`rhf`, `rks`): a `direct` Coulomb half against a `ri_j_link`,
`ri_jk` or separate `direct` exchange half, or an `ri_j_link` or `qfmm` Coulomb
half against a separate `direct` exchange half; other mixed pairs are refused by
name rather than substituted. The record's `fock_plan` block (§3.11) states the
resolved plan.

### 8.7 The exchange screen key: `exchange_screen`

| key | values | default | meaning |
|---|---|---|---|
| `[builder] exchange_screen` | `quartet` \| `link` \| `none` | `quartet` | the screen that chooses the exchange quartets |

`quartet` is the density-weighted gate over the Schwarz neighbour list (the
direct builder's default). `link` is the LinK exchange screen: the sorted
shell-list candidate walk over the exchange-only density gate, whose kept
quartet set equals the default exchange-only gate's and whose routing is
unchanged. It needs the direct exchange kernel (`exchange_half = "direct"` or
`"ri_j_link"`, whose exchange is the nested direct kernel) and pairs with a
separate Coulomb half: `coulomb_half = "ri_j_link"`, `"qfmm"`, or a separate
direct J (`coulomb_half = "direct"` with `exchange_half = "direct"` runs two
direct builders on the restricted lanes). All three pairings are executed by the
restricted-lane mixed wiring. A fused J+K request is refused with
`integrals.link-coulomb-unserved`; the device builder with
`integrals.link-device-unserved`; the LightPath chunk loop and the precision
ladder with `integrals.link-route-unserved`; and attenuated or Gaussian exchange
kernels with `integrals.link-kernel-unserved`. `none` is the exact unscreened
exchange reference on an exchange-only build (the general kernel's comparison
arm). A custom screen on a pure Kohn-Sham functional that builds no exchange is
refused (`driver.fock-plan.exchange-half-on-pure-kohn-sham`), and `storage_tier =
"lean"` is refused with it because the lean member has no alternative exchange
screen.

The record's `builder_axes` block carries `exchange_screen` (the screen actually
used) and, for `link`, `link_threshold` (the preset's density threshold tau),
`link_walk_threshold` (tau/4, the walk's internal threshold) and
`link_quartets` (the run's total kept canonical quartets over its exchange
builds). The per-call `.stats` trace line carries `exchange_screen`,
`link_quartets`, `link_walk_visits`, `link_emitted`, `link_list_entries` and
`link_density_kind` (`scf-full` or `scf-increment`, the density provenance of
the driver's SCF rows; the CI-lite library test labels its own synthetic row
`model_banded`, so it never reads as converged-SCF evidence).


### 8.8 The semi-numerical exchange block: `[snk]`

The `[snk]` block configures the sn-K grid and fit when `[builder] exchange_half =
"sn_k"`; on any other plan the block is refused rather than silently ignored.
Every key is optional and defaults to the sn-K catalogue defaults:
`level = 2` (1 coarse, 2 default, 3 fine), `fit = "symmetric"` (`symmetric` or
`none`, the recorded negative control), `trim_weight = 1e-15`,
`tau_ao = 1e-10`, `tau_density = 1e-8`, and `point_batch = 128`. The key
`start_level` is reserved for a later multi-grid start and is refused with
`integrals.snk-start-level` when written.
