# Phase 2 replan of record — 2026-12-13

Status: **adopted**. This document is the executable plan for the stretched Phase 2. It supersedes
the ordering and the item definitions of `phase2-plan-2026-11-29.md` wherever the two differ; that
plan and `phase3-8-plan-2026-11-29.md` remain the records of the earlier decisions, and their debt
registers are re-homed in §8 here. The owner took the decisions D1–D12 on 2026-12-13; the design answers are archived in the
working records. Every design below is the reviewer's, checked against the tree where this
document says so; every item's first PR must
re-verify the API it touches (the answer's code sketches are sketches, not compiled code).

No day or week figures are carried from the answers: the order is by dependency and acceptance
(owner ruling 2026-10-23).

## 1. Owner decisions adopted

| # | Decision | Owner's choice |
| --- | --- | --- |
| D1 | Phase numbering | Stretch Phase 2 with milestones **M-A** and **M-B**; no renumbering |
| D2 | RO scope | RO ground state (energy, gradients, FD frequencies) **plus collinear spin-flip TDA** |
| D3 | Disk | SCF, RI, excited-state subspace and Hessian blocks may spill to disk; no disk-stored exchange |
| D4 | GPU | A complete portable device path; speed claimed only where measured |
| D5 | Anharmonic | Semi-numerical VPT2 **plus variational resonance treatment (GVPT2)** |
| D6 | Optimiser | Minima, constraints, transition states, thermochemistry; IRC stays Phase 6 |
| D7 | Correlated methods | Out of this phase |
| D8 | Excited properties | Spectra, NTOs, excited gradients, excited-state optimisation; ECD/NAC/SOC later |
| D9 | New session | Owns a new geometry/vibrations library repository |
| D10 | sn-K / COSX | In for SCF, TDDFT and gradients; Hessian refused by name |
| D11 | ECPs | Next phase (Phase 3 tail); the old Phase 2 item is amended |
| D12 | qcx lane | Serial: one feature PR at a time plus one maintenance PR |

## 2. Verified tree state and corrections to the consult package

The Q-705 package's state section contained two errors, found by the reviewer and re-checked here
on 2026-12-13 against `origin/main` = `02875795`:

- **`docs/architecture.md` does not exist.** `docs/` holds `api-guide.md`, `input-guide.md`,
  `mainpage.md`, `maintainer-guide.md`, `output-guide.md`, `qcx-run-schema.md` (verified with
  `git ls-tree`). The module DAG's only authority is `tools/check_dag.py` `ORDER`; the
  `CONTRIBUTING.md` prose omits `response` (the known prose-drift row).
- **No device AO evaluator is in the tracked tree.** There is no `.cu` under `grid/`; the CUDA
  translation units are `backend/src/cuda_backend.cu`, `backend/src/gpu_compute_profile.cu`,
  `integrals/src/eri_cuda.cu`, `integrals/src/eri_cuda_fock.cu` and two benchmark files. C3 must
  build the device AO evaluator or bring it in through a PR before C3.

Findings re-verified here and adopted:

| Finding | Evidence re-read on 2026-12-13 |
| --- | --- |
| No true LinK | The exchange is a density-weighted Schwarz screen over the candidate quartets (`integrals/src/internal/fock_screen.hpp`); `ri_j_link` is RI-J plus direct exact exchange (`integrals/src/ri_engine.cpp`, the "RIJCOSX combination" comment); `aux_basis.hpp` calls that direct exchange "LinK", which is a name, not the algorithm. L1 is a new item. |
| Response is closed-shell, singlet, static A+B, single-vector | `response/include/qcx/response/response_operator.hpp`: `OrbitalHessianOperator`, single-vector `Apply`; `grid/include/qcx/grid/xc_kernel_action.hpp`: closed-shell singlet only, `D_s = D/2`. S4 is all new. |
| `BuildJkMany` with three symmetries exists | `integrals/include/qcx/integrals/jk_many.hpp`: `DensitySymmetry{kSymmetric, kAntisymmetric, kAsymmetric}`; host tensor only. This is the batching substrate S4 needs. |
| Module DAG: `storage` is right of `response` | `tools/check_dag.py` ORDER: `core, backend, memory, linalg, molecule, symmetry, basisset, grid, dispersion, integrals, scf, response, storage, io, properties, driver`. Response/properties cannot reach `storage/`; `tensorstore` (Q-619) is the only legal out-of-core path for response and Hessian data. It is now critical-path. |
| Disk SCF/RI partly exists | `storage/eri_store.hpp`, `screened_eri_store.hpp`, `disk_ri_fock_build.hpp`, `ri_tensor_chunk_store.hpp`; input keys `eri_cache_store` and `ri_tensor_mode = "disk"` are documented. Missing: disk response, disk Hessian, disk RI-K. |
| Harmonic analysis exists; no Hessian provider | `molecule/include/qcx/molecule/harmonic.hpp` carries `HarmonicInterface`, `HarmonicPoint`, `ComputeHarmonicData`, the mode/phase conventions and FD cubic/quartic machinery. Frequencies need a Hessian provider, not a new analysis. |
| The size ladder is unmeasured | `docs/input-guide.md`: the up-to-1000 / 1000–2000 / above-2000 ladder, and "the upper cutoff is a chosen value ... not measured here". Planner P1 replaces it only behind an installed calibration. |
| RO lane restrictions | `docs/input-guide.md`: restart/checkpoint, device builders, RI disk rungs and `full_group = true` are refused on `rohf`/`roks`. An optimiser needs the in-process warm start; lifting these is part of O1/H4. |
| In flight, not in the tree | `Calculation`, the refusal-id registry, `tensorstore`, `tools/opt_check.py`, `tools/phase2_close_check.py` are not at `02875795`; they are Q-618/Q-619 and items 29/31. |
| Pins | `external/boys` = v5.3.6 (`634f6474`), `external/excgrid` = v0.14.0 (`47a744c1`) at `02875795`. Boys v5.4.0 exists; excgrid v0.25.0 (tag `b7f415a1`, peeled `1db9886e`), **v0.26.0 (tag `4b78139c`, peeled `e9db3d6`)** and **v0.26.1 (tag `7f4e0ca2`, peeled `7c749084`)** are released; pin moves are queued. |

## 3. Phase boundary and milestones

Phase 2 stretches to the owner's 2026-12-12 end state. Later phases keep their numbers and shrink.
Two milestones split the phase:

- **M-A — ground state complete.** Every SCF reference on every builder family the planner can
  choose (direct + LinK, RI-J + LinK, RI-JK, QFMM-J, sn-K), in-core and out-of-core; the measured
  planner; analytic Hessians for RHF/RKS/UHF/UKS; frequencies, IR and thermochemistry for all six
  references (RO through FD of analytic gradients); the built-in optimiser (minimum and TS) through
  the new library. M-A is a tagged, verified stopping point if the phase is ever cut.
- **M-B — excited states complete.** CIS, TDA and RPA for R and U (plus collinear spin-flip TDA),
  transition properties, excited-state gradients and optimisation, VPT2/GVPT2, the complete
  portable device path, the extended validation sweep and the close gate (sections A and B).

Out of the phase, each with a named refusal and an owning phase (the registry registers these in the
Q-618 refusal work):

| Capability | Refusal id (proposed) | Owning phase |
| --- | --- | --- |
| RO excitations other than spin-flip | `response.ro-excitation` | 4 |
| Non-collinear spin-flip; SF-RPA | `response.spin-flip-noncollinear` | 4 |
| ECP runs (elements past Kr with def2) | `basisset.ecp-unserved` | 3 (D11) |
| Analytic ROHF/ROKS Hessian | `properties.ro-analytic-hessian` | 4 (R2) |
| Excited-state analytic Hessian | `properties.excited-hessian` | 4 |
| Non-adiabatic couplings; ECD; quadratic response; irrep-blocked response | `response.nonadiabatic-coupling`, `response.magnetic-perturbation`, `response.quadratic`, `response.irrep-blocking` | 4 |
| TDDFT gradient without excgrid tier 3 | `response.xc-third-derivative-absent` (exists) | 2, lifted per functional |
| RI-K / QFMM / sn-K Hessians | `properties.hessian-builder-unserved` | 7 |
| Device Hessian, device excited gradients | `properties.device-second-derivative` | 7 |
| Device ROHF/ROKS | `scf.device-restricted-open-shell` | 4 |
| IRC | `geometry.irc` | 6 (D6) |
| VPT2 at a non-minimum; anharmonic IR intensities | `vibration.vpt2-not-minimum`, `vibration.anharmonic-intensity` | 7 |
| SF gradients and SF optimisation | `properties.spin-flip-gradient` | 4 (D2) |

**R2 is amended:** RO frequencies are served by finite differences of the existing analytic RO
gradient; the analytic RO Hessian stays refused and owned by Phase 4.

## 4. The ordered item list

The qcx lane is serial. "Gate" is the acceptance summary; the full ladders and code sketches are in
the archived Q-705 answer (§3–§4 there). Items with disjoint dependencies may be reordered when a
peer tag is late, and the reorder is recorded.

### Owner priority (2026-12-20): F1 first

The owner has pulled F1 forward; see §22. This supersedes the block order for the items named.
- **Lane X:** X8 is the first item after v0.28.2, ahead of X5, X2, X6, R-C and X7.
- **qcx:** after the work already in flight (1.4, 0.3, the Q-713 pin and #34), the queue takes the
  F1 chain **2.1 → 2.2 → 2.3 → 2.3a → 2.3b**. The prepared PR A (1.8) and device C2b/C2c (4.2)
  branches are frozen until the chain lands; the rest of Block 1 and Block 2 follow.

### Block 0 — in flight, lands first

| # | Item | Repo | Session | Deps | Gate |
| --- | --- | --- | --- | --- | --- |
| 0.1 | R6 electrostatic embedding (PR #28) → v0.19.0 | qcx | qcx | — | Green matrix at `ddd2f208`; head's own run 47419667859 attempt 2 = success; merges on the owner's word |
| 0.2 | `Calculation` + refusal-id registry (Q-618) → v0.20.0 | qcx | qcx | 0.1 | As designed (S1, S11); `tests/seams/` |
| 0.3 | Refusal migration: all remaining unnamed `kUnimplemented` sites in one PR | qcx | qcx | 0.2 | `check_refusal_ids.py` clean; no number moves |
| 0.4 | `tensorstore` (Q-619) → v0.21.0 | qcx | qcx | 0.2 | As designed; **now critical-path** (DAG finding) |
| 0.5 | CPU `DeviceBuffer` double allocation (own PR) | qcx | qcx | 0.4 | Peak-memory tripwire + link-mode comparison |
| 0.6 | Boys pin move to v5.4.0 (maintenance; profile migration if needed) | qcx | qcx | — | No number moves; the consumer-profile include migration is its own maintenance PR if it does move |
| X0 | excgrid v0.25.0: CUDA backend, device tier 2, measured-bounds gate, compile-only job | excgrid | excgrid | — | As in Q-704/Q-705 |
| X0b | excgrid v0.26.0: D4 reference conventions + analytic-Hessian fix | excgrid | excgrid | X0 | Generators fixed (`refcn` binning, `xElement`, `xReferenceCharge`, zero clip, three-body curvature); all 425 probe rows ≤ 9.8e-8; FD ladder ≤ 4.7e-14; 54 fixtures unmoved; record + 425-row oracle test; tag object + peeled SHA |

### Block 1 — ground-state foundations (M-A)

**Owner priority 2026-12-20:** items 1.5–1.9 and 1.11–1.14 wait behind the F1 chain 2.1–2.3b (§22).

| # | Item | Repo | Session | Deps | Gate |
| --- | --- | --- | --- | --- | --- |
| 1.1 | X-pin **v0.23.0** (third-derivative first tranche; numeric contract green) | qcx | qcx | X release | Pin rule: the released excgrid's full numeric-contract matrix passed; every moved qcx number re-recorded old/new |
| 1.2 | N4b D3(BJ) exposure | qcx | qcx | 1.1 | As planned |
| 1.3 | E1j open-shell J-half strong form | qcx | qcx | — | As planned |
| 1.4 | C1 MPI driver half | qcx | qcx | — | As planned, **extended**: the distributed Fock entry also serves `BuildJkMany` (2/4-rank row with six densities at 1e-12) |
| 1.5 | C2a CUDA compile-only leg | qcx | qcx | — | Q-704 rules: control + planted pair, device-link step, an honest job name |
| 1.6 | **L1 LinK exchange** (new) | qcx | qcx | — | K within 1e-10 of unscreened at threshold; counted-quartet slope ≤ 1.15 on C10–C80; Schwarz-only control slope ≥ 1.8; asymmetric density equals the dense general kernel at 1e-12; record `exchange_screen = "link"` |
| 1.7 | G1 QFMM crossover calibration and presets | qcx | qcx | 1.6 | ≤ 10 % model error on six cases; held-out residuals; versioned preset; also measures the per-unit rates the planner needs |
| 1.8 | **P1 planner v1** (SCF axes, new) | qcx | qcx | 1.7 | Determinism (identical plan bytes); explicit never demoted; ≤ 10 % of the cheapest admissible plan on 12 held-out runs; without a calibration record, `plan.source = "fallback"` and says so |
| 1.9 | N3q QFMM gradient | qcx | qcx | 1.7 | As planned |
| 1.10 | X-pin: X2 r2SCAN/SCAN + X3 RSH recipes + pruning levels | qcx | qcx | X2, X3 | Pin rule as 1.1; excgrid **0.27.0** (RSH) then **0.28.0** (pruning), per the Q-707 answer (0.26.0 is the D4 fix release, X0b) |
| 1.11 | D1 range-separated hybrids, qcx half (CAM-B3LYP) | qcx | qcx | 1.10 | T1–T9 ladder; pyscf 1e-8 Eh; consumes excgrid 0.27.0; qcx builds K[erf(ωr)/r] from the Boys function (ρ → ρω²/(ω²+ρ)) |
| 1.12 | E2 adapted-grid wedge decision; pruning adoption | qcx | qcx | 1.10 | Q-636 budget; consumes excgrid 0.28.0 (the pruned level and the level-aware derivative provider) |
| 1.13 | **SK sn-K / COSX exchange** (new, D10; Q-711) | qcx | qcx | 1.6, 1.12 | **Symmetric overlap fit only** (the energy stays a quadratic form in D and the gradient is closed-form); K(sn-K) against pyscf's COSX on the same grid 1e-11; energy: the small set ≤ 1e-5 Eh total, the alkane ladder ≤ 5e-7 Eh/atom (a fixed 1e-5 total fails at ~C11), the finest level's exact-K limit ≤ 1e-6/2e-6 Eh (the limit is not monotone); gradient with **full grid response** against moving-grid FD 1e-6 Eh/bohr (the frozen-grid part 1e-8; net force ~1e-9); counted work on C40–C160 slope ≤ 1.2 with the no-density-screen control ≥ 1.8; the fit-negative control runs on alkanes (22× over the per-atom bar; on water it proves nothing); the response uses the energy-consistent K̂; **adoption measurement:** the sn-K vs LinK crossover on C40–C160 def2-TZVP at matched error — if sn-K does not beat LinK ≈2× at C80, the fallback planner never selects it; Hessian refused by name |
| 1.14 | **Molecule orientation into the symmetry frame** (S5, owner 2026-12-13) | qcx | qcx | — | The centre of mass and principal axes are aligned to the computational group's axes; the input orientation is recorded and the results are rotated back; aligned inputs recover the symmetry savings and non-aligned inputs behave as today |

### Block 2 — second derivatives, frequencies, geometry (M-A)

**Owner priority 2026-12-20:** items 2.1–2.3b are the first qcx chain after the in-flight items (§22).

| # | Item | Repo | Session | Deps | Gate |
| --- | --- | --- | --- | --- | --- |
| 2.1 | G4a public second-derivative walks | qcx | qcx | 0.4 | As planned, **amended**: the walks accept asymmetric density pairs; cross-pair test `½(L·R + R·L)`; **new code, not a wrapper** — the tree has no second-derivative walks |
| 2.2 | **B2a RHF/RKS Hessian + frequencies + IR**, with **S4 born here** (`PairedResponseOperator::ApplyMany(kPlus)`, block CPHF, `tensorstore` batches); the dispersion Hessian consumer (D3/D4) enters with it so frequency runs with dispersion work | qcx | qcx | 2.1, 0.4 | L0–L6, L9; one `BuildJkMany` pass per block iteration (counted); disk = in-core at 1e-12; out-of-core peak flat; frequencies with D4 = FD of the D4 gradient at the Hessian bar; the `ResponseReference` carries the Fock blocks (not orbital energies), the AO `XcKernelMany` is the kernel, and H1 (FD of analytic gradients) is written before the assembly |
| 2.3 | B2b UHF/UKS Hessian + stability + polarizability (S4 `kMinus`, `SpinCoupling`, `RotationSpace`) | qcx | qcx | 2.2 | L7; H2 instability row; polarizability vs finite field 1e-6 |
| 2.3a | **R-B certified fp32 SCF error bound** (Q-709) | qcx | qcx | 2.3 | The Theorem-1 bound with a certified μ at P̃; the reported energy evaluated once in fp64 at the re-orthonormalised P̃; coverage on every offered case; min(B, B₂) within 10× at 18-bit degradation on ≥90 % (at fp32 the claim is coverage plus the fp64 evaluation term); named refusals for μ ≤ 0 or a failed radius; the broken controls (fixed-density only, uncertified μ, orbital energies for Fock blocks) fail |
| 2.3b | **CPU fp32 J/K and XC lanes** (new, P3) | qcx | qcx | 2.3, 2.3a | fp32 path equals fp64 within the R-B bound on every fixture; the measured speed is reported (F1's CPU speed case) |
| 2.4 | **H3 RI-J Hessian** (new) | qcx | qcx | 2.2 | FD of the RI-J gradient 1e-6 Eh/bohr²; exact-fit limit equals the exact Hessian 1e-9; metric-second-derivative control fails |
| 2.5 | **H4 RO frequencies by FD of analytic gradients** (new; analytic RO Hessian stays P4) | qcx | qcx | 2.2 | Step convergence 1e-5 Eh/bohr²; closed-shell limit equals the analytic RHF Hessian to 1e-5; every displaced SCF converged and stationary; one-sided control fails |
| 2.6 | **O1 geometry library pin + `CalculationSurface` (S13) + `[optimization]`** | qcx | qcx | G v1, 0.2 | Matches `opt_check` at 1e-4 Bohr at verytight (force bar tied to λ_min); one SCF per step; symmetry-detection row; warm-start counted; sign-flipped control fails |
| 2.7 | `tools/opt_check.py` (item 29), now the independent cross-check of O1 | qcx | qcx (maint.) | 2.6 | As planned |
| 2.8 | **O3 thermochemistry** + `[frequencies]` output | qcx | qcx | 2.2, G v2 | Independent numpy RRHO at 1e-10 relative on identical inputs; 1 bar default; imaginary-mode refusal |
| 2.9 | **O2 transition-state search** (P-RFO + Bofill, mode following) | qcx | qcx | 2.6, 2.2 | Model saddle; HCN↔HNC one imaginary mode; FD Hessian at the TS agrees 1e-5 |
| 2.10 | N10 NOCV ROHF/ROKS | qcx | qcx | — | As planned |
| 2.11 | D3s double-hybrid seam | qcx | qcx | 1.10 | As planned |

M-A closes here; the close gate gains section A.

### Block 3 — excited states (M-B)

| # | Item | Repo | Session | Deps | Gate |
| --- | --- | --- | --- | --- | --- |
| 3.1 | **T1 CIS/TDA** (RHF/RKS singlet+triplet, UHF/UKS) + **T3 transition properties** (μ length+velocity, f, NTOs, ⟨S²⟩, labels) | qcx | qcx | 2.3 | Dense oracle 1e-10; pyscf TDA 1e-7 (HF) / 1e-6 (DFT) asked with ≥12 roots (pyscf skips roots at small nstates); f 1e-6; kernel-drop and singlet/triplet controls fail |
| 3.2 | **T2 RPA** (TDHF/TDDFT), paired solver | qcx | qcx | 3.1 | Dense oracle 1e-10; pyscf 1e-7/1e-6; the **in-space sum rule** Σf_L = (4/3)Σμᵀ(A−B)μ at 1e-10 (TRK is not a finite-basis identity); the length/velocity gap is recorded, not gated; instability refusal |
| 3.3 | **T5 response builder families** (RI-J, RI-K, LinK, sn-K, QFMM-J) + **planner v2** (response axes) + out-of-core subspace | qcx | qcx | 3.2, 1.8 | Each family vs its own dense oracle 1e-10; cross-family deltas recorded; one J/K pass per Davidson iteration; **the sn-K response exchange is the energy-consistent K̂ = ½[K_sn(P) + K_sn(Pᵀ)ᵀ]** (the B block is not symmetric as evaluated; the K_sn-as-evaluated control must fail the RPA symmetry row); the ground state and the response must share the exchange family and the grid level |
| 3.4 | **T4a HF-based excited gradients** (CIS, TDHF, TDA/RPA on HF) | qcx | qcx | 3.2 | Five-point FD 1e-7; pyscf TDHF gradient 1e-6; relaxed dipole vs field 1e-6 |
| 3.5 | **T4b TDDFT gradients** (tier-3-complete functionals; R and U; TDA and RPA) | qcx | qcx | 3.4, 1.1 | FD 1e-6 on the fixed grid (weight derivatives in); pyscf 1e-6; missing tier 3 refuses before SCF; dropped-term and symmetrized-density controls fail |
| 3.6 | **O4 excited-state optimisation** (root following by overlap) | qcx | qcx | 3.5, 2.6 | Formaldehyde S1 minimum 1e-4 Bohr; root-flip fixture; root loss refuses |
| 3.7 | **V1 VPT2 + GVPT2** (semi-numerical; D5) | qcx | qcx | 2.2, G v3 | Morse exact; independent numpy VPT2 1e-6 cm⁻¹; independent GVPT2 1e-6; no-resonance reduction exact; Coriolis-drop control fails |
| 3.8 | **SF-TDA** (collinear spin-flip on high-spin ROHF/UHF/ROKS/UKS; D2) | qcx | qcx | 3.1 | Dense oracle 1e-10; independent numpy SF-TDA 1e-7/1e-6; ⟨S²⟩ recorded; pure functional refused; Coulomb-wrong control fails |

### Block 4 — device (M-B; D4 scope)

| # | Item | Repo | Session | Deps | Gate |
| --- | --- | --- | --- | --- | --- |
| 4.1 | X-pin v0.25.0 (device XC available) | qcx | qcx | X0 | Pin rule; CUDA opt-in both sides |
| 4.2 | C2b–e device SCF + gradient, device-resident | qcx | qcx | 1.5, 4.1 | Device = CPU at the certified tolerance per family; `transfer_bytes.per_iteration_max ≤ 4 KB` (counted in the lowest copy layer) |
| 4.3 | C3 device XC + device AO evaluator (new; the evaluator is absent today) | qcx | qcx | 4.2 | Device XC = CPU at the excgrid measured bounds propagated |
| 4.4 | C4 device response: `ApplyMany` on device for TDA/RPA and CPHF | qcx | qcx | 4.3, 3.2 | ω device = CPU at 1e-8 (fp64) or the certified bound (fp32); transfer budget per Davidson iteration recorded |

### Block 5 — close

| # | Item | Repo | Session | Deps | Gate |
| --- | --- | --- | --- | --- | --- |
| 5.1 | A3 NEON tier (only if boys ships its NEON tier; otherwise Phase 7) | qcx | qcx | boys | As planned |
| 5.2 | G2 validation sweep, **extended** to Hessians, TDA/RPA, excited gradients, VPT2 | qcx | qcx | all | §4.10 of the answer; every functional × {TDA,RPA} × {R,U} × {singlet,triplet} served or refused; every Hessian route; cross-code columns |
| 5.3 | G3 Stage 15 close | qcx | qcx | all | As planned |
| 5.4 | Close gate (`tools/phase2_close_check.py`), sections A and B | qcx | qcx | all | Every checklist line true at one tag |

### Lane G — new library repository (session `vibgeo`)

| # | Item | Gate (model surfaces; no qcx dependency) |
| --- | --- | --- |
| G1 | Repository bootstrap: CMake package, CI, Doxygen gate, error-as-value type, `Surface` interface | Out-of-tree consumer job links the package |
| G2 | Coordinates: Cartesian, redundant internals, TRIC (default); B and derivatives, back-transformation; constraints; the symmetry seam (Q-710) | Q-710 ladder: C1–C5 (round trip 1e-12; B vs **Richardson** FD 1e-9; rank = 3N), K1–K7b, Y1–Y8 |
| G3 | Minimisers: RFO/BFGS with the four Q-710 step-control rules, trust radius, the profiles `loose`/`default`/`tight` (default)/`verytight`, L-BFGS (identity, m = 20; Lindh opt-in), `Invariance` | Q-710 ladder: M0–M6, F1–F5, L1–L6; Rosenbrock/LJ/Morse gates; recorded LJ Cartesian floor (oracle exact Hessian) |
| G6 | TS search: P-RFO, Bofill update, mode following — **already released (v0.5.0); promised in v1** (owner 2026-12-13) | Müller–Brown; quadratic saddle one step; v1 smoke gates on the released search |
| **v1** | → consumed by qcx 2.6 | |
| G4 | Thermochemistry: RRHO, symmetry number, optional quasi-RRHO | Analytic partition identities; independent numpy RRHO |
| G5 | FD surfaces: Hessians from gradients; cubic/quartic from Hessians | Polynomial surfaces exact; step ladder |
| **v2** | → consumed by qcx 2.8 | |
| G7 | VPT2 engine: X matrix, Coriolis, resonance detection/deperturbation, GVPT2 | Morse exact; independent numpy GVPT2 |
| **v3** | → consumed by qcx 2.9, 3.7 | |
| G8 | Excited-state root-following helper; IRC integrator (Phase 6) | Model crossings |

### Lane X — excgrid (session `excgrid`), in order

**Owner priority 2026-12-20:** X8 is first after v0.28.2, ahead of X5, X2, X6, R-C and X7 (§22).

| # | Item | Why it is in the phase |
| --- | --- | --- |
| X0 | v0.25.0: CUDA backend, device tier 2, measured bounds, compile-only job (in flight) | Device XC for 4.3 |
| X0b | **v0.26.0: D4 conventions + Hessian fix** | qcx D4 re-baseline |
| X3 | RSH recipes + pruning level manifest | D1; TDDFT charge transfer |
| X8 | **Interval-arithmetic tier-2 XC build** (Q-709; owner 2026-12-13; designed in Q-712; **now first after v0.28.2**, owner 2026-12-20) | The F1 DFT admission rule: a new `TierInterval` pass emitting one monomialised energy program per functional, evaluated over a bivariate truncated Taylor type (order 6, outward-rounded interval coefficients) in the centred Lagrange form; the existing derivative trees are not reused; meta-GGA refused; **acceptance includes the tightness gate `C_xc < μ`** — measured on water 6-31G PBE at the 18-bit radius: 0.141 vs 0.58 (4.1×), naive hull 164 (the negative control), rows G1–G7 and the validity row V1 |
| X5 | **Third-derivative tranche 2** (remaining GGA kernels and the composites that become complete; meta-GGA tier 3 stays refused) | T4b admission per functional |
| X2 | r2SCAN + SCAN (tiers 0–2; tier 3 refused) | Ground state; TDDFT energies only |
| X6 | Batch second-derivative API (Q-704 §3), host and device | Response kernel action; C4 |
| R-C | **Conditioning harness** for excgrid functionals (Q-706; D-P4) | F2 conditioning study; F1 |
| X7 | Device tier 3 (optional; only if T4b on device enters scope) | Out by default |

## 5. Sessions, ownership and protocol

| Lane | Repository | Session | Owns | Must not touch |
| --- | --- | --- | --- | --- |
| Q | `myamlak/bladawiec` | **qcx** (this session) | The qcx feature queue and maintenance slot, the schema, the refusal registry, the run record, input keys, docs, the verification matrix, the pins of all libraries; **orchestration and review of the other lanes** | excgrid, boys, vibgeo |
| X | `myamlak/excgrid` | **excgrid** | X0, X0b, X3, X8, X5, X2, X6, R-C (and X7 if chosen) | qcx; qcx's pin (qcx moves it) |
| G | `myamlak/procrustics` | **procrustics** (currently named `vibgeo`) | G1–G8; its CI, records, docs | qcx; qcx's schema and refusal ids (it proposes ids in its integration note; qcx registers them) |
| B | `myamlak/boys` (+ harness) | supplier | Released Boys tags only | the other lanes |

**Interfaces.** `vibgeo` exposes a `Surface` interface over plain arrays (energy/gradient/Hessian at
Cartesian coordinates in Bohr; atom-major), its own error type; qcx adapts it in one class
(`CalculationSurface`, S13) and never shares an error type. excgrid and boys reach qcx as released
tags only. qcx reviews every peer release (its record and evidence) before pinning it.

**Rules (all sessions).**

1. One writer per repository. Cross-repo needs travel as a message, never as a commit or a PR into
   another session's repo.
2. Hand-off by annotated release tag only: tag object and peeled SHA, full, to the owner session,
   plus what the consumer must re-record. Never move a published tag.
3. The pin move belongs to the consumer: qcx opens every pin PR. A pin that moves no number is a
   maintenance PR; one that moves numbers is a feature PR with old/new values recorded.
4. Schema and refusal ids are qcx's alone. Other sessions propose ids and record keys in their
   integration notes; qcx registers them.
5. Records live with the code that produced them; a release carries its own records; qcx's
   integration PR records the consuming side and cites the tag.
6. No shared working trees or scratch. Shared state is releases, tags and the protocol files.
7. Breaking interface changes go one way: a MINOR bump with a migration note; qcx adapts in the pin
   PR; never patch a vendored copy.
8. The owner's process rules bind every session: full local verification before a push; quote the
   command/revision/exit code; no tool attribution; no `--no-verify`; no force-push; no heavy agentic
   work after 01:00; background work never justifies idling.
9. **Consult rule (owner 2026-12-13):** if a session needs a consult on something hard or unclear,
   it writes a self-contained, paste-ready package into
   `C:\Users\myaml\dev\bladawiec\.claude\agent-protocol\T1\` as the next free `Q-NNN.md` (the single
   Q sequence is shared with T2; check both directories), tells the owner it is ready for relay, and
   records the answer beside the lane record. No consult is hand-written from memory; the facts come
   from the tree, and anything not in a public repository is embedded in the package.

**PR title and description rules (all sessions, no exceptions).**

- **Title:** one clear sentence stating the change, sentence case, no type prefix, no ticket number,
  no tooling name. Examples from the repo: "Build J and K for many densities in one pass and
  differentiate the builder the SCF ran"; "Make the dispersion derivatives the energy's own".
- **Description:** a handful of plain bullets — what changed, the measured evidence as numbers, the
  acceptance rows that now pass, and the version bump. No headings, no tables, no test/CI-status
  narrative, no history, no attribution.
- One feature PR per repository at a time, plus one maintenance PR that moves no number and no
  public signature. A version bump once per feature PR. Merge only on the head's own
  completed-success CI run (an empty check list is not green). Tag after the merge, annotated, never
  moved; report the tag object and peeled SHA.
- **Autonomy (owner delegation, 2026-11-29 and restated 2026-12-13):** opening a PR, merging it when
  CI is green and the rules are met, and tagging are allowed for every session. The owner is
  informed of each tag through the session's report.

**Merge order.** X and G run in parallel with Q from day one; Q's queue is serial. The first coupling
points are 1.10 (needs X3), 2.6 (needs G v1), 4.1 (needs X0). If a tag is late, Q skips forward to
the next item with no unmet dependency (2.10, 2.11, 1.13 and 4.x are the fillers) and records the
reorder. 
## 6. The new repository

**Yes, one repository is needed: the geometry/vibrations library.** The owner chose **Procrustics**
on 2026-12-13 (Lem's *Summa Technologiae* term for fitting a system to its constraints — the
library's job). The repository is `myamlak/procrustics`, the CMake package `procrustics`, the
namespace `procrustics::`, the headers `procrustics/...`; the session should be renamed from
`vibgeo` to `procrustics`. **Public** (the owner's choice, 2026-12-13). The session token cannot
create repositories, so the owner creates `myamlak/procrustics`; the session then bootstraps it as
G1.

Bootstrap requirements (G1):

- CMake package with an install/export config, C++23, no qcx dependency; the library owns its error
  type; `Surface` as the adapter interface (design in the archived answer §2.3).
- CI on GitHub Actions, the house pattern: Linux gcc and clang (Debug and Release), Windows MSVC,
  macOS arm64, ASan/UBSan, a Doxygen/docs gate, and an out-of-tree consumer job that installs the
  package to a clean prefix and links it.
- `CONTRIBUTING.md` with the house rules: errors as values, implementation from the published
  algorithm, evidence per PR, no tool attribution, no internal references in code, one feature PR at
  a time, annotated tags, immutable tags.
- Model-surface oracle suite written **before** any optimiser: Rosenbrock, Müller–Brown, LJ7/LJ13, a
  Morse triatomic with a known minimum, a quadratic saddle, and a separable Morse sum for VPT2.
- Release **v1** after coordinates + minimiser (G2–G3) and the released TS search (G6, owner
  2026-12-13: kept working and promised in v1); **v2** after thermochemistry and FD surfaces
  (G4–G5); **v3** after the VPT2 engine (G7). qcx consumes v1 at 2.6, v2 at 2.8, v3 at
  2.9/3.7. An integration note (proposed input keys, record keys, refusal ids) accompanies v1 for
  qcx to register.


## 8. Amendments to the older plans and debt re-homing

| Item | Was | Now |
| --- | --- | --- |
| TDA/RPA, dynamic CPKS | Phase 4 | Phase 2, M-B (3.1–3.3); Phase 4 keeps EOM-EE, quadratic response, irrep blocking |
| `(A−B)`, antisymmetric K | Phase 4 debt | Phase 2 (2.3); the antisymmetric K is already served by `BuildJkMany` |
| TDDFT gradients | Phase 4 | Phase 2 (3.4–3.5); the tier-3 refusal stays per functional |
| excgrid third-derivative tier | Phase 4 debt | Shipped first tranche; tranche 2 is X5 |
| Device response/polarizability | Phase 4 debt | Phase 2 (4.4); device Hessian stays out |
| Optimiser, internal coordinates, TS, thermochemistry | Phase 6 | Phase 2, in the new library (G2–G6, 2.6–2.9); IRC stays Phase 6 |
| VPT2 | Phase 7 | Phase 2 (G7, 3.7), semi-numerical; anharmonic intensities stay Phase 7 |
| FiniteDifferenceSurface | Phase 6 | Phase 2 (G5) |
| S4 birth | B2b | **B2a** (`kPlus`); B2b adds `kMinus`, spin coupling, `RotationSpace` |
| LinK, planner, sn-K, RI-J Hessian, RO FD frequencies | not planned | Phase 2 (1.6, 1.8/3.3, 1.13, 2.4, 2.5) |
| ECPs | Phase 2 item 19 or Phase 3 tail | Phase 3 tail (D11); `basisset.ecp-unserved` in the migration |
| RO analytic Hessian | Phase 2 refusal, debt P4 | unchanged (R2); RO frequencies now served by FD |

The old plan's item numbers no longer govern; the Block/item numbers of §4 do. The old plans carry
banners pointing here, and their consult amendments remain the design record.

## 9. Verification ledger

Verified against the tree on 2026-12-13 (evidence in §2): the absence of `docs/architecture.md` and
of a grid device AO evaluator; the closed-shell singlet response operator and kernel action; the
three-symmetry `BuildJkMany`; the DAG order with `storage` right of `response`; the existing disk
stores and their input keys; `molecule/harmonic.hpp`; the unmeasured size ladder; the RO lane
refusals; the pins; the in-flight items absent from `02875795`.

To verify at each item's first PR (the answer's sketches are not compiled): every signature that
touches the Q-618 refusal API against the `myamlak/qcx-q618` branch; the derivative-walk signatures
in `properties/src/gradient.cpp` before G4a; the RI-J derivative internals before H3; the
`aux_basis` labels before the planner's aux choice; every citation against its record before it
enters `CITATION.bib`; the QFMM and MPI entry points before the L1/P1/C1 claims; the device
counter placement before the transfer budget. Any item whose verification fails is amended here
before its implementation starts.

## 10. Open questions for the owner

1. **Procrustics repository:** the name is chosen (`myamlak/procrustics`); the open decision is
   creation and visibility (private first recommended) and who creates it.
   queued behind it).
3. **Start of Block 0:** may this session execute it now (Q-616 merge + v0.19.0, then Q-618, Q-619)?

## 11. Archive and provenance

- Q-705 answer: `.claude/lane-status/phase2-consults-2026-12-13/q705/Q-705-answer.md` (plus
  `parts/`, `notes.md`, `RESTART.md`).
- Q-706 answer: `.claude/lane-status/phase2-consults-2026-12-13/q706/Q-706-answer.md` (plus
  `parts/`, `notes.md`, `RESTART.md`).
- The packages as sent: `T1/Q-705.md`, `T1/Q-706.md`, built by
  `T1/_build_q705_q706_2026-12-13.py`.
- Tree read by the reviewer: `myamlak/bladawiec` `02875795` (qcx 0.18.0); excgrid `39322cb`;
  boys `0524a66`; boys-harness `2ee828d`; claimgate `97c4105`.

## 12. Q-707/Q-708 amendment (answered 2026-12-13)

The two answers are archived at `.claude/lane-status/phase2-consults-2026-12-13/q707/` and `q708/`;
the consumption record is `q707-q708-consumption.md` beside them. Owner decisions in the answers:
Q-707 **W** (defer ωB97X), **P** (pruning with gradient support), **R** (two releases: RSH, then
pruning — numbered 0.27.0 and 0.28.0 after the D4 fix release took 0.26.0, per X0b); Q-708 **S1** (keep the old operator as an oracle for one release, then delete),
**S2** (frozen core off by default for TDA, opt-in key), **S3** (refuse a Hessian on a
non-stationary reference by name, printing the residual and the SCF setting), **S4** (the first B2a
Hessian PR is fully irrep-blocked with symmetry-adapted displacements; it ships both the C1
Cartesian path and the per-irrep path, and its gate runs H1 on the C1 path first, then Y4
(per-irrep = Cartesian at 1e-10) and H1 on the symmetric path) and **S5** (qcx reorients
molecules into the symmetry frame — item 1.14).

**Q-707 (excgrid X3).** 0.27.0 ships the `ExactExchange{fullRange, longRange, omega}` contract,
`ResolveFunctional` with `ConsumerSupport`, the generalised folding rule (`kShortRangeGgaExchange`),
`xc_math::erf`, the spin-piecewise skeleton and `SrBecke88ExchangeW033` (tiers 1–3), with CAM-B3LYP
as `0.35 B88 + 0.46 SR-B88(ITYH, ω = 0.33) + 0.19 VWN5 + 0.81 LYP` (Libxc id 433; composition
verified to 0.0, ITYH to ≤3.4e-16) and explicit host-only device refusal rows. 0.28.0 ships
shell-wise SG-1/NWChem pruning as a property of a level (`fine-pruned`), the level-aware derivative
provider extension and budget suite v2. The ITYH kernel uses the closed form for a < 1 and a
12-term series in 1/(2a) for a ≥ 1 (the closed form loses 3% at a = 100). The answer corrects a
stale premise: the level-aware derivative provider exists since excgrid 0.18.0, and the 0.17.0
record's "What remains" is fixed in the same PR. qcx item 1.11 consumes 0.27.0 and builds
K[erf(ωr)/r] from the Boys function; item 1.12 consumes 0.28.0.

**Q-708 (S4 response core).** The design supersedes the Appendix A sketch where they differ:
- `ResponseReference` owns per-spin MO coefficients and **Fock blocks** (F_oo, F_vv), not orbital
  energies: the SCF results carry no Fock matrix and the Kohn–Sham seam orbitals are not F[D]
  eigenvectors, so S4 rebuilds F[D] (`BuildReferenceFock`) and uses the full blocks; Δε is a
  preconditioner only.
- The XC kernel action is rebuilt in AO form as `grid::XcKernelMany` (batched, spin-resolved;
  singlet/triplet/unrestricted patterns), with the existing MO closed-shell action kept as the
  oracle; the triplet curvature factor is `e_αα − e_αβ + e_ββ`.
- The folding onto one `BuildJkMany` call per application is exact: kPlus symmetric J+K; kMinus
  antisymmetric K only; kTamm asymmetric J+K; unrestricted J on Pα+Pβ plus K per spin. The builder
  caps 32 requests per call, so batches are floor(32/requests-per-trial).
- Solvers: block CPHF with deflation and `tensorstore` scratch; Davidson with the Fock-block
  diagonal (`F_aa − F_ii`), `max(2n, n+8)` guesses, and the oracle asked with ≥12 roots (pyscf
  skips roots at small nstates); CPHF and Davidson do not share a subspace.
- **Two Appendix A gates are replaced:** TRK (Σf = N) and length = velocity are not finite-basis
  identities; the in-space identity Σf_L = (4/3)Σμᵀ(A−B)μ holds to 1e-14 and is the sum-rule row,
  while the length/velocity gap is recorded as a diagnostic.
- **No second-derivative walks exist in the tree:** G4a (2.1) is new code and is the critical path
  ahead of B2a; S4 reuses the first-order reference builders for its Fock blocks.
- New traps adopted: the explicit `fock_builder = "gpu"` fallback in `selection_resolution.cpp`
  contradicts "explicit never demoted" (fix when the device response lands); frozen core is refused
  for CPHF (`response.frozen-core-in-cphf`); `BuildJkMany` refuses symmetry-reduced builders, so the
  response uses its own plain-path builder; the **first B2a PR is fully irrep-blocked with
  symmetry-adapted displacements** (owner S4), with the H1 finite-difference row still gating the
  assembly.
- The plan's Block 2/3 gates are amended accordingly: G4a is new code; B2a writes H1 first; T1/T2
  use the ≥12-root oracle policy and the in-space sum rule.



## 13. Q-709 amendment (R-B / F1, answered 2026-12-13)

Answer archived at `.claude/lane-status/phase2-consults-2026-12-13/q709/`, consumption record
`q709-consumption.md`.

- **HF is complete.** The HF energy is exactly quadratic in the density; Theorem 1 bounds
  `E(P̃) − E(P♯)` with the orbital gradient `g`, a **certified** μ on the orbital Hessian **at P̃**,
  and Γ (a two-electron norm). No Newton–Kantorovich argument and no third derivative; the theorem
  proves a local minimum inside a computed radius, so "same basin" is not an assumption. Measured:
  B within 2.2–10.0× and min(B, B₂) within 1.0–4.3× at degraded precision; fp32 relaxation
  4e-13–8e-12 Eh; stretched N₂ (1.6 Å) refused with μ < 0.
- **The reported energy is evaluated once in fp64 at the re-orthonormalised P̃.** The fixed-density
  term then leaves the error; F1's core claim covers the relaxation (plus the fp64 evaluation term).
  The fixed-density contract survives only for a mode that certifies an energy never evaluated in
  fp64; it is not the core claim.
- **The certified μ** costs about one stability analysis (dense/Weyl for the test set; inertia up to
  a dimension ceiling; a Davidson λ̂_min above it, with the bound labelled "conditional on λ_min").
  The stability record carries μ and its certificate.
- **10× is judged at 18-bit degradation**, where the relaxation is resolvable; at true fp32 the
  claim is coverage plus the fp64 evaluation term.
- **DFT needs an interval-arithmetic tier-2 build** (Lane X item **X8**), not the tier-3 existence
  rule: the mean-value remainder needs a bound of the XC second derivative over a neighbourhood of
  each grid point's density. The admission rule is the interval kernel; meta-GGA is refused.
- **F1 scope (owner, 2026-12-13): HF + LDA/GGA with X8.** The interval-arithmetic tier-2 build is
  active in Lane X *(ordering superseded 2026-12-20: X8 is first after v0.28.2, see §22)*; the HF
  result is written now, the DFT result follows X8.
- **F1's GGA half is two-stage (owner, 2026-12-13, after the PBE enclosure measurement).** The
  stage-1 claim is HF + LDA, rigorous: the LDA certificate passes on both bases (C_xc 0.02–0.14 Eh,
  B2 1.0–2.1×), with the density-variation bound taken in the S metric
  (`|drho| ≤ 2‖dP‖·‖S^{-1/2}φ‖²`; the raw AO norm understates it by up to 4.7× on water). GGA (PBE)
  is admitted only when the enclosure is tight enough: plain interval arithmetic on the PBE
  derivative expressions inflates the hull variation to 4.4e7 against the true ~9e3 on water 6-31G
  at 18 bits, so `C_xc = 4.95e2 Eh` against `μ = 0.58` and the radius condition refuses although the
  true variation (~0.15 Eh) is compatible with the theorem. **X8's acceptance therefore carries the
  tightness gate `C_xc < μ` on the gate set**: the interval build is necessary but not sufficient,
  and the stage-2 claim is "LDA now, GGA once the tight enclosure exists" (affine arithmetic,
  Taylor models, or algebraically de-dependency-ified expressions), not a date.

## 14. Q-711 amendment (sn-K, answered 2026-12-13)

Answer archived at `.claude/lane-status/phase2-consults-2026-12-13/q711/`, consumption record
`q711-consumption.md`.

- **Owner decisions:** D1=A, the sn-K gradient carries the full grid response (point and weight
  motion); D2=A, the energy bar is 1e-5 Eh total up to about 20 atoms plus 5e-7 Eh/atom on the
  alkane ladder (a fixed total fails at ~C11 because the error is one-signed and extensive).
- **The symmetric overlap fit is the method.** `Y = X·Q_s`, `Q_s = ½(1 + S_num⁻¹S)`; the energy is a
  quadratic form in `D`, the SCF Fock is `½(K_sn + K_snᵀ)`, and the gradient is closed-form. The
  one-sided (published) fit is not variational and has no closed-form gradient: it is not used. The
  fit metric's smallest eigenvalue decides the `integrals.snk-grid-too-coarse` refusal; the floor is
  a PR measurement, not a guess.
- **The sn-K grid is its own catalogue** through excgrid's `GridLevelSet` (per-element levels,
  Q-707 shell-wise pruning from excgrid 0.28.0, the level-aware derivative provider), measured in
  qcx and frozen by accuracy rows; the XC grid costs 7× the points for no gain.
- **Response:** every consumer, RPA included, uses `K̂ = ½[K_sn(P) + K_sn(Pᵀ)ᵀ]`; TDA is symmetric
  either way but one rule is kept. The ground state and the response must share the family and the
  grid level (`response.builder-family-mismatch`).
- **Gates:** rows 1.13 and 3.3 are amended; the scaling gate moves to C40–C160 (the slope at C40 is
  1.34 at `τ_F = 1e-6`, still falling); the overlap-fit negative control moves from water (where it
  passes) to the alkane ladder (22× over the bar).
- **Adoption measurement:** sn-K against LinK on C40–C160 def2-TZVP at matched error; about 2× at
  C80 or the fallback planner never selects sn-K. The published reference point is DiCenso et al.
  2026 (break-even against occ-RI-K at 50–100 atoms).
- **Refusals to register:** `integrals.snk-grid-too-coarse` (permanent),
  `integrals.snk-attenuated-kernel` (Phase 2, after item 1.11), `integrals.snk-grid-not-invariant`
  (Phase 2, lifted by S5), `driver.snk-frequencies` (Phase 2, until the FD-noise row),
  `response.builder-family-mismatch` (Phase 3), `integrals.snk-start-level` (later).
- **DAG:** the builder needs the grid; `integrals` links `qcx-grid` PRIVATE (a new, legal edge).
- **Peer need (confirmed by excgrid 2026-12-13):** `GridLevelSet` carries custom per-element levels
  with no API change (arbitrary radial counts against shipped Lebedev angular orders, per-atom
  assignments, `BuildRecord()` point counts); the level-aware derivative provider has accepted a
  custom level set since excgrid 0.18.0 (`kRefusedUndifferentiableGrid` for a levelled grid handed
  to a params-only provider), and pruning is a level-definition property with the provider
  extension at 0.27.0. Boundary: the provider is Lebedev-only, which sn-K's catalogue respects. The
  item's dependency is excgrid 0.28.0 only.


## 16. Q-710 amendment (Procrustics v1, answered 2026-12-13)

Answer archived at `.claude/lane-status/phase2-consults-2026-12-13/q710/` (answer, original zip,
extracted numpy model and its gate scripts, `q710-consumption.md`, hashed).

- **Owner decisions taken with the answer:** D1 = **no automatic L-BFGS switch in v1** (L-BFGS on
  request only; qcx decides later from measured costs); D2 = **four profiles** — `loose`,
  `default`, `tight` (the default), `verytight`, plus `custom`; qcx adds `verytight` to its input.
  The plan's "tight/normal/loose" was a typo; lane G's rows are amended.
- **TRIC is the default.** SPC/Fw clusters at `tight` converge in 34/128/149/121 steps for
  n = 2/6/10/20; redundant internals and Cartesian fail beyond the smallest; TRIC fires no
  back-transformation fallbacks. The rotation coordinate matches geomeTRIC 1.1.1 to 3.1e-16, its
  second derivative at 1.2e-10. Linear fragments use two axis coordinates; the 175° ± 1° rebuild
  rule is required and measured.
- **Four step-control changes** (each with a control that fails without it): the rejected point's
  gradient updates the Hessian; the ratio test is skipped below the energy-noise floor
  (1e-12·max(1,|E|)); the BFGS skip test is relative (sᵀy ≤ 1e-8‖s‖‖y‖); there is **no per-step
  frame re-alignment** (both re-alignments stall LJ13). The rigid-body projection becomes an
  `Invariance` option — internals are refused on non-invariant surfaces (Müller–Brown otherwise
  "converges" at step 1, 0.085–0.14 Bohr from the minima).
- **The B-vs-FD gate pins a 4-point Richardson stencil at h = 1e-3** (a plain 1e-6 difference of
  the rotation rows is 5.8–9.3e-9, roundoff-limited). **Lindh preconditioning loses on clusters**
  ((H₂O)₆ 2,716 steps against 329) — identity L-BFGS with Liu–Nocedal scaling ships, the
  preconditioner is opt-in.
- **Constraints and symmetry are in v1:** constrained delocalised coordinates (Baker 1996),
  distance/angle/dihedral/frozen atoms, Lagrange multipliers reported, named dependent/infeasible/
  degenerate reasons with the stall rule; symmetry as caller-supplied operations (closure and
  invariance checked, gradient and steps projected, no frame re-alignment) — benzene D6h held at
  1.8e-15.
- **Risks to close in qcx:** R1 the step-control rules against SCF noise (first test HF water and
  benzene at 1e-8/1e-10; fallback `SurfacePoint::energyUncertainty`); R2 TRIC cost on single
  covalent molecules (Baker-30, HF/STO-3G; > 1.2× redundant gradients would promote "redundant
  for one fragment"); R3 the linear-fragment rebuild; R4 six "equal" C–H targets typed in Å;
  R5 the dependency-free eigensolver on degenerate spectra (gate it first); R6 the Lindh row-3
  extrapolation (unverified).
- **qcx side (item 2.6):** the adapter builds the operations of the full point group from
  `SymmetryAnalysis::elements`, maps the reasons to `geomopt.*` (new `geomopt.constraints.*` and
  `geomopt.symmetry.inconsistent` registered when v1 lands), and passes the R2 gate
  (`opt_check` at `verytight`, 1e-4 Bohr, one SCF per step).
- **TS in v1 (owner ruling 2026-12-13):** the transition-state search already ships (procrustics
  v0.5.0), so v1 keeps it working **and promises it** — the Q-710 sketch's
  `kTransitionStateUnsupported` is not emitted, G6 moves into the v1 group, and the v1 ladder
  gains TS smoke gates (Müller–Brown, the quadratic saddle, one-imaginary-mode HCN↔HNC when qcx
  supplies the surface). qcx may plan on the library serving TS from item 2.6, though qcx's own
  TS item 2.9 keeps its gates.
- **Lane G:** G2 and G3 are re-specified by the answer's Q7 ladder (C/K/Y rows in G2, M/F/L rows
  in G3); the recorded limit is that Cartesian RFO from a unit start Hessian trust-collapses on
  the reduced-unit LJ clusters (~1e-4 Bohr), so the LJ rows use the oracle's exact Hessian.

## 17. Q-712 amendment (X8 interval enclosure, answered 2026-12-13)

Answer archived at `.claude/lane-status/phase2-consults-2026-12-13/q712/` (answer, original zip,
extracted model — `ivx.py`'s interval/Taylor types, `pbe.py`, the `cxc_*.py` variants, checks,
results and logs; `q712-consumption.md`; hashed).

- **The gate passes.** On water 6-31G PBE at the 18-bit radius (s₁ = 5.8e-5): C_xc = **0.141 Eh**
  against mu = 0.58 — a **4.1× margin**; the naive interval hull gives **164 Eh** (inflation 4.8e3,
  reproducing the prototype's ~5e3, and the negative control), and on the points carrying 84% of
  the bound the new bound is 3.2× the sampled truth. **The cause of the hull's failure is the form
  of the remainder, not the PBE expression:** a difference of derivatives over a box inflates by
  ~1/w; six variants were measured, none below 49 Eh.
- **The design:** the centred (Lagrange) Taylor form taken three orders past the quadratic,
  `R₃ = h₃(0)+h₄(0)+h₅(0)+h₆(τ)`: h₃–h₅ use point derivative tensors with exact monomial ranges,
  only h₆ an interval tensor over the box. N = 4 gives 3.07, N = 5 gives 0.517, **N = 6 gives
  0.141** (recorded default). The σ path is quadratic, so `f_σ·y` belongs in `h″(0)`; omitting it
  under-bounds (trap). B(s)/s² is monotone, so a bound at s_box covers every s ≤ s_box.
- **The build:** a new `TierInterval` generation pass emitting one **monomialised straight-line
  energy program per functional** templated over a number type, evaluated over `Taylor2<Interval,
  N>` (outward `nextafter`, no `fesetround`) once at the point and once over the box; the
  expanded derivative trees are **not** reused; the existing kernels, tiers and masks are
  unchanged (an additive MINOR API: `XcRemainderLowerBound{,Batch}`, `XcIntervalTierVersion`).
  Box composition uses f⁽ᵏ⁾ over the node's **range**, not its centre (checked against FD).
- **Direction ranges from the S-metric:** a = 2√2 s |ψ|², b = 4√2 s |ψ||∇ψ|_F with ψ = S^{-1/2}φ;
  the box ρ ∈ [max(ρ₀−a, floor), ρ₀+a], σ ∈ [max(g₀−b,0)², (g₀+b)²]; the raw-AO norm understated
  a by up to 4.7×. No zonotope now; raise N first if a row fails by < 2×.
- **Scope:** closed-shell PBE measured; LDA univariate passes; PBE-family passes; **B88 and
  PW91-exchange need the u = x² rewrite** (else σ = 0 boxes fall back); **P86/mPW91 are
  non-analytic in σ** and rely on the fallback; meta-GGA refused by name; composites apply the
  weight's sign to the interval before the lower end (negative weights trap). Open shell: the
  5-variable 252-coefficient form, designed, not measured.
- **Rows and acceptance:** G1–G7 plus the **validity row V1** (2000 random path samples per row:
  exact R₃ ≥ bound − 1e-12|f₀|; one failure is a bug). **V1 is written first**, then G1, G4 (the
  naive-hull negative control ≥ 50), G6. G1 measured C_xc ∈ [0.130, 0.153]; N = 4 must fail; N = 5
  documents why 6 is the default; G5 the alkane slope with every row ≤ mu/2; G6 the diffuse basis
  with the fallback share; G3 the 3.5× radius (not completed at delivery).
- **Owner decision L1 (taken):** the F1 LDA numbers move to the same centred method — **G7**
  re-runs the LDA rows and the reported LDA C_xc and B are replaced and recorded with the
  interval-tier version. Technical choices recorded: N = 6, design margin mu/2, the separate
  pass, RKS first with UKS in the same tier.
- **qcx side (item 2.3/F1):** `CertifyXcCurvature` at the end of the run with the fixed-point
  check (C_xc at s_box from s₁(0), recompute s₁, require s₁(C_xc) ≤ s_box — automatic by
  monotonicity), the record fields, the refusals (`XcCurvatureExceedsMu`,
  `XcIntervalTierRefusedMetaGga`, `XcIntervalBoxNonFinite`, `XcIntervalTierMissing`,
  `XcCurvatureRadiusNotMonotone`), and the symmetry caveat: the direction ranges use the **full**
  S⁻¹ (all irreps), never the totally symmetric block, even when summing unique points.
- **Open risks:** everything beyond closed-shell PBE unmeasured (open shell, B88 rewrite,
  P86/mPW91); the `Tiny` guard handling (**not measured** — use the centred route only at
  ρ_lo ≥ 1e-6, add the guard difference as an interval term, fallback below; G1 re-measured);
  diffuse bases (G6 most likely to fail); the 2.0e-4 radius row unfinished; the contraction pin on
  the interval translation units with a cross-compiler bit-identity test.

## 18. Q-713 amendment (excgrid pin migration, answered 2026-12-13)

Answer archived at `.claude/lane-status/phase2-consults-2026-12-13/q713/` (answer, original zip,
extracted bundle — the scratch port, the probe and its per-tag outputs, the 110-row D4 table, the
call-site inventory, the FD Hessian check, the qcx test logs at both pins; `q713-consumption.md`;
hashed). Base tree qcx `582f82f8` (= v0.20.0), submodule `47a744c1` (= v0.14.0); target v0.26.1
`7c749084`.

- **Owner decisions (taken 2026-12-13):** **D1 = B**, one pin PR straight to v0.26.1 carrying the
  code changes, the CMake seam and the D4 old/new tables; the release-by-release bisect in §2 of
  the answer stands in place of a staged path. **D2 = A**, Boys v5.4.0 in its own PR after the
  pin. **D3 = A**, the Z ≥ 47 grid refusal is a named row now
  (`grid.becke-partition.bragg-slater-radius`, kUnimplemented, Phase 3), radii widened later.
  The D4 re-baseline ships inside the pin PR: without it
  `D4CaffeineMatchesThePublishedReferenceRatio` fails, and a follow-up would mean weakening a gate
  in between, which CONTRIBUTING forbids.
- **Compile breaks (three):** `D3Preset` returns a `Result<D3ParameterSet>` variant since v0.21.0
  (six sites, plus `D3Parameters` is a deprecated alias); `excgrid::ErrorCode` gained three codes
  in v0.17.0 and qcx's exhaustive switch compiles silently into its "unrecognized code" tail
  (no lane warns); nothing else qcx calls changed signature.
- **Silent semantic moves:** the third-derivative seam answers for nine functionals since v0.15.0
  (contract 1.1), so the "every functional refuses" test becomes "only the tranche answers", pinned
  by name; since v0.17.0 a block grid over Z ≥ 47 is refused (v0.14.0 gave a silent 1.0 Å
  radius); the XC second tier moves at round-off (3,573 of 12,512 entries, max 1.44e-12 relative)
  although excgrid's record says no value moves.
- **What does not move (measured bit for bit):** every D3 energy, gradient and Hessian; every
  BlockGrid point, weight and owner; every grid-derivative block; every first-tier XC energy
  density and first derivative.
- **D4 re-baseline:** worst energy move 3.2% (CsF), caffeine 0.25%; charges ≤ 2.0e-3 e, gradients
  ≤ 6.1e-4 Eh/Bohr, Hessian entries ≤ 1.2e-3 Eh/Bohr². Almost all of it is v0.23.0; v0.26.0 adds
  ≤ 4.1e-8 relative. **Exactly one pinned qcx literal moves:** the caffeine ratio 0.996702 →
  0.999193 (two-body comment 0.997625 → 1.0000000); the rest are equality re-records. The move is
  toward dftd4 4.3.1 (oracle residual 3.0e-8 energy, 7.1e-11 gradient).
- **The defect finding that shapes the plan:** excgrid v0.23.0–v0.25.0 ships a D4 Hessian missing
  the three-body C6 CN-curvature term: **2.4e-5 Eh/Bohr² on caffeine at every step**, while water
  shows 5e-11. qcx's water-only Hessian test cannot see it. The pin PR adds
  `TheD4CaffeineHessianIsTheGradientsDerivative` (FD at h = 1e-4 and 5e-5, 1e-8 bar; v0.26.1
  passes at 3.4e-9 and ~9e-10). Any pin that stops in that window ships a wrong Hessian.
- **Scratch port:** commits 1–5 against `582f82f8`, 12 files, +224/−64; GCC 14 Release `ctest`
  **1,926/1,926 pass** (1,908 s; the `large` category is not registered in that configuration).
  Still to run on the PR: MSVC static and shared, Clang 21, the shared presets with
  `check_export_surface.py`, arm64, both ISA presets, Lmax 6, IO on, a vendor BLAS, `large`.
- **Traps:** T1 the silent `ErrorCode` switch (the new tests are the guard); T2 the heavy-atom
  refusal is a user-visible change (release note); T3 `BUILD_SHARED_LIBS` inside excgrid
  (force it OFF around `add_subdirectory` in every mode); T5 excgrid's install rules make
  `cmake --install` of qcx install only excgrid (recommend `EXCLUDE_FROM_ALL`); T9 submodule
  mechanics (fetch tags, check out v0.26.1, `git add external/excgrid`).
- **excgrid findings to carry (answer §10):** the 0.15.0 record's "no value moves" is wrong
  (measured above; the `tau_x` guard halves at three points); the 0.26.0 record's missing-term
  figure (benzene 2.6e-9) is four orders smaller than caffeine's 2.4e-5 — add an sp3-carbon
  molecule to the ladder; `D4CoversElement(86)` is true while `D4Evaluate` refuses Rn;
  `EXCGRID_FP_CONTRACT_STATE="off (...)"` is dropped by CMake (two author warnings); the
  Bragg-Slater table should go past Z 46.
- **Landing order (serialised):** Q-619 merges → the refusal migration (item 0.3) merges → the pin PR
  rebases onto both. The scratch port conflicts exactly where the migration now lives: it adds
  `grid/include/qcx/grid/refusals.def` (the migration now creates it with six rows; the pin adds
  `BraggSlaterRadiusMissing`) and edits `docs/refusals.md` (Q-619's tensorstore and the migration
  move the catalog; regenerate with `gen_refusals.py`). After the pin: Boys v5.4.0 (D2) and the
  two maintenance follow-ups (the Rn pre-check; `MolecularGrid`'s silent 1.0 Å default under D3,
  changing `BraggSlaterRadiusBohr` to an optional).
- **Amendment (2026-12-13, after the maintenance release):** excgrid **v0.26.2** is tagged
  (annotated object `312e94b1…`, peeled `1a93dd4a…`, tree identical to the reviewed head
  `3be2cd2`). The pin target is **v0.26.2**. The coverage predicate now answers 1..85, so qcx's
  Rn pre-check refuses correctly; its message ("the published parameterization ends at radon,
  Z = 86") must change to the transcribed-data limit (Z = 85). The rest of the Q-713 port is
  unchanged: the v0.26.2 changes are the predicate, the FP-state strings and the record
  corrections, with no numeric move.

## 19. Q-714 amendment (Boys pin v5.3.6 → v5.4.0, answered 2026-12-14)

Answer archived at `.claude/lane-status/phase2-consults-2026-12-13/q714/` (answer, original zip,
extracted bundle — the scratch port, the pin diff, the probe scripts, the measurements and the
entry digests; `q714-consumption.md`; hashed). Base qcx `582f82f8` (= v0.20.0), submodule
`external/boys` `634f6474` (= v5.3.6); target v5.4.0 `0524a66d`.

- **Owner decisions (taken 2026-12-14):** **P**, one PR v5.3.6 → v5.4.0 (no stop at v5.3.7,
  which changes nothing qcx reads); **F = A**, keep the default far arm (`kCorrectedSeed` named
  nowhere); **H = A**, the half-lane test reads the published base from the library (fp16 1e-7;
  bf16 1e-7 + 1e-7 = 2e-7) plus half a ULP.
- **A maintenance PR under the pin rule:** no default returned double value moves
  (`BoysSingle`, `BoysAllOrders`, `BoysFixedN`, `BoysAllN`, `BoysAllNAtOrders`, `BoysAllOrdersF32`
  and the four fp16/bf16 entries are bit-identical on 732,534 grid cells and 6.6 million random
  cells per entry; the entry digest is `19186abae85c238b` at both tags). `BoysSingleF32` (called
  only from benchmarks) moves 98 of 6.6 million cells, ≤1.8e-15. The default far arm is
  `kAsymptoticRecurrence` at both tags; the Q-713 note "a new default seed" was wrong.
- **What the changelog omits:** v5.4.0 rewrote the default-policy table (`host-2026-11-05` →
  `host-2026-12-06`); every double class qcx calls changed at least one cell though no returned
  bit moves; qcx's build record text changes (the far block and the rows). No compile break.
- **The port (five commits, 7 files, +235/−18, not compiled by the reviewer):** the submodule
  gitlink + the notices version; the CMake pin capture (`--absolute-git-dir`/HEAD added to
  `CMAKE_CONFIGURE_DEPENDS` — the measured trap: an incremental build after a submodule checkout
  keeps the old `QcxBoysPin`); the canary `boys_pin_canary_test.cpp` naming the v5.3.6 rows and
  asserting the unnamed calls return those bits; the half-lane helper (decision H); the build
  record's far block from `BoysFarRepresentations()`.
- **Verification still owed on our side:** the port is uncompiled; the canary must run in the
  avx2, baseline, dispatch and muladd-separate presets (the reviewer measured only GCC 14.2,
  AVX2+FMA, fused route, fp16 seam on); MSVC unmeasured; the build record old/new excerpt goes in
  the PR; the tier, shared-image and CUDA compile-only checks.
- **Landing order:** after the excgrid pin (Q-713 D2). The port is against `582f82f8` with the
  Q-713 excgrid port underneath and the two touch no common file; in the landed sequence it
  rebases after Q-619, the refusal migration (item 0.3) and the excgrid pin.

## 20. Q-715 amendment (F1 certified mixed-precision SCF, answered 2026-12-14)

Answer archived at `.claude/lane-status/phase2-consults-2026-12-13/q715/` (answer, zip, the four
prototype scripts `curv.py`, `symmetry_blocks.py`, `fixed_density.py`, `mixed_eval.py` and their
at `afb3566`.

- **Owner decisions (taken 2026-12-14):** **D1 = A**, certified to a ceiling — one Bunch–Kaufman
  LDLᵀ of `H − τI` at `τ = θ − ‖r‖ − m` (θ, r from the Davidson/Lanczos solve; m = 1e-6 max(1,|θ|))
  per irrep block up to n ≈ 2×10⁴ (above it "conditional on λ_min"; statuses certified,
  conditional, refused: negative-curvature / radius / certificate-unavailable); symmetry folds
  the off-block term by Weyl (up to 3.3e-4 Eh at P~; N2 6-31G 7.4e-9). **D2 = B**, reduced
  precision in the iterations only; the reported energy needs one fp64 integral-and-Fock pass at
  P~, with an optional mixed-evaluation mode (10–20 % of terms in fp64; refusal
  `scf.mixed-evaluation-budget`; at 10 % five of six cases are below the uncorrected error).
  **D4 = A**, the Krawczyk interval-arithmetic comparison
  on water 6-31G* is designed and not built. UKS stays outside F1's measured claims.
- **qcx item 2.3 carries:** the one-shot certificate and its statuses; `MixedEnergyEvaluation` /
  `EvaluateMixed`; the certificate's H must be fp64 (reduced precision may only produce θ).
- **Open:** adopt the three new prototype scripts and measurements as records before quoting
  them; D4's Krawczyk comparison; the 50-molecule gate set and the three broken controls (run the
  controls on the existing 24 runs first).

## 21. Q-716 amendment (qcx L1 LinK exchange, answered 2026-12-14)

Answer archived at `.claude/lane-status/phase2-consults-2026-12-13/q716/` (answer, original zip,
extracted bundle — `scripts/` `alkane_dump.py`, `prep_tables.py`, `link_count.cpp`,
`k_accuracy.py`, `k_accuracy_tight.py`; `measurements/`; `RESTART.md`; `q716-consumption.md`;
hashed). Base qcx v0.20.0 `582f82f8`; the reviewer ran a pyscf DF-RHF + C++ count model, not
qcx itself.

- **Decision D1 = A:** the slope gate (≤ 1.15) counts on the SCF **increment** density ΔD that
  `IncrementalFockBuilder` passes, not on the full density.
- **The finding that re-aims the item:** qcx's K-only gate (`QuartetDensityGate`,
  exchange-only) **already keeps exactly the LinK quartet set**; the evaluated quartets do not
  change. What is O(N²) is the candidate loop over the Schwarz neighbour list and its memory
  (C20 def2-SVP: 81 M entries, 650 MB; C30: 198 M, 1.6 GB). A fused J+K build gains nothing (J
  stays O(N²)), so LinK is exchange-only, paired with RI-J, QFMM or a separate direct J.
- **Design:** `ExchangeScreen{kQuartet,kLink,kNone}` + `FockBuildOptions::exchangeScreen` (not a
  new builder class); new `integrals/src/internal/link_walk.hpp`; lists `La[a]` (sorted by
  `Q_ab·Pmax_b`), `Sb[b]` (by `|P|_be·Qmax_e`), `Mc[e]` (by `Q_ec`, cached at Create); walk
  a→b→e→c stopping at τ/4; `FirstQualifyingBlock` dedupe (no hash); unchanged
  `QuartetDensityGate` K-form re-filter → same `MdQuartetTask` lists and batch pipeline
  (`ScreenAllLink` a sibling of `ScreenAll`; share `RouteKeptQuartet`). New `BuildJkMany` stats
  `partWalkVisits`, `partWalkEmitted`, `linkParts`; record fields `exchange_screen`,
  `link_threshold`, `link_walk_threshold`, `link_quartets`, `link_walk_visits`, `link_emitted`,
  `link_list_entries`, `link_density_kind`. Planner axis `exchangeScreen = quartet | link | none`;
  input key `[builder] exchange_screen = "link"`. Refusals: `integrals.link-coulomb-unserved`,
  `integrals.link-device-unserved`, `integrals.link-route-unserved`,
  `integrals.link-kernel-unserved`; D3 keeps LinK in-core. Fix the misleading "LinK" wording in
  `aux_basis.hpp` and `ri_engine.cpp` to "direct exchange" in the same PR.
- **Bound and thresholds:** per-quartet bound `n_b n_d Q_ab Q_cd |P|_bd`; set containment of
  the gate's set in the τ/4 walk is proved and brute-force checked on C10/C20 (0 missing); the
  a-posteriori element bound is 40× loose (record, do not gate). Per-quartet τ does **not** bound
  max|ΔK|: measured 2.48e-10 (D) / 5.45e-10 (T) at kNormal on propane, 4.15e-12 at kTight. So the
  **1e-10 K gate runs at kTight**, kNormal asserts ≤ 10τ, G1 set identity is the kNormal
  assertion; SCF 1e-9 at kNormal stands. Asymmetric: screen on `max(|P|,|Pᵀ|)`; the symmetric-only
  screen fails the one-sided control (0 quads kept, error 0.59). `link_threshold =
  DensityThreshold(accuracy)`; no new knob.
- **Measured slopes (def2-SVP, C10–C30, τ=1e-10):** kept ΔD 1.19 fit / 1.13 local; visits ΔD
  1.14 / 1.13; full D kept 2.02 / 1.82; full-D visits 1.99 / 1.79; Schwarz-only control 2.26 /
  2.16; current candidate loop 2.31 / 2.19. C40–C160 unmeasured; the ΔD gate should pin the
  iteration by a machine-independent rule (e.g. first ‖ΔD‖_max < 1e-4).
- **Gradient and response:** v1 LinK changes nothing in the gradient (the gradient has its own
  screen); G-grad: 5-point FD of LinK SCF energies at kNormal, step ≥ 1e-3 bohr (τ/h ≈ 1e-7); a
  LinK derivative walk is a follow-up. Response: one walk per K part on `max(|P|,|Pᵀ|)` inside the
  single union pass; transition densities are delocalised so the gain is on Davidson increments;
  the 1e-12 asymmetric gate is the screen-off path against the dense kernel plus LinK at kTight
  ≤ 1e-10.
- **Gates:** G1 set identity (water/propane/C10, D/ΔD/T/one-sided/antisymmetric, all presets);
  G2 K accuracy (kTight ≤ 1e-10; kNormal ≤ 10τ); G3 asymmetric; G4 symmetric-only negative
  control; G5 ten-molecule SCF energy ≤ 1e-9; G6 ΔD slope ≤ 1.15 on C10–C80 (STO-3G CI-lite,
  def2-SVP large); G7 control slope ≥ 1.8; G8 one-pass counters with k = 1..6; G-grad.
- **sn-K crossover (1.13):** matched max|K − K_exact| ≈ 1e-6 on the converged density (LinK τ and
  sn-K grid tuned), SCF energy errors per atom within 2×; compare wall time on a quiet machine
  and counted work. Prediction (unmeasured): sn-K beats LinK ≈2× at C80 def2-TZVP on the full
  density; LinK stays for increments, response and small/compact systems.
- **Item 1.6 row amended:** exchange-only (fused J+K refused by name); the slope gates count on
  ΔD; the 1e-10 K gate runs at kTight. Builders session takes it on resume; 1.6 stays after
  1.4/1.8/1.7 and before 1.13 *(deferred behind the F1 chain by §22)*.

## 22. Owner priority amendment (F1 brought forward, 2026-12-20)

The owner directed that F1 be brought forward. This supersedes the block order and the Lane X
order for the items named; the item definitions and gates are unchanged (including Q-712's G7
re-run and the two-stage GGA admission).

- **Lane X (excgrid):** X8 is the first item after v0.28.2 (the svwn third-tier fix). X5's
  current single-job regeneration may finish, but no new X5 work starts before X8; X2, X6, R-C
  and X7 wait behind X8. X8's acceptance is unchanged: rows G1–G7, the validity row V1 and the
  tightness gate `C_xc < μ`; G7 moves F1's LDA rows to the centred enclosure.
- **qcx:** after the work already in flight (1.4 MPI, the refusal migration 0.3, the Q-713
  excgrid pin and the paired response work #34), the queue takes the F1 chain in this order:
  **2.1 → 2.2 → 2.3 → 2.3a → 2.3b**. The closed-shell R-B bound (2.3a) uses the stability
  construction born with 2.3; 2.3b provides the CPU fp32 lanes for F1's speed case.
- **Frozen until the F1 chain lands:** the prepared PR A planner branch (1.8) and the device
  C2b/C2c branches (4.2); C2c stops at its current head. The remainder of Block 1 (1.5–1.7,
  1.9, 1.11–1.14), the remainder of Block 2 (2.4 onwards), Block 3 and Block 4 resume after
  2.3b. Items 0.5 and 0.6 stay queued after the chain unless a pin is needed sooner.
- **X8 pin:** when excgrid tags the X8 release, qcx moves the pin to it as its own maintenance
  PR immediately, so 2.3a's DFT half consumes the released tier without waiting behind the chain.

# Appendix A — Detailed designs (adopted from the Q-705 answer §3–§5)

The code below is a design sketch, not compiled. Names such as `linalg::Tensor` (a vector) and
`storage::TensorStoreHandle` (the Q-619 handle) are placeholders until those items land. Every
signature that touches the Q-618 refusal API (`qcx::Refuse`, `Error::id`) is checked against the
`myamlak/qcx-q618` branch at the item's first PR.

## A.1 S4 — the paired response operator (born in B2a, general from day one)

The single most important design: every later consumer applies one of four matrices to a batch of
trial vectors — `(A+B)` (CPHF for Hessians, polarizability, RPA), `(A−B)` (RPA, stability, magnetic
response), `A` (CIS/TDA), and their spin-coupled variants (singlet, triplet, unrestricted,
spin-flip). If B2a builds a closed-shell `(A+B)`-only single-vector operator, every later item
rewrites it.

```cpp
// response/include/qcx/response/paired_response.hpp
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "qcx/core/result.hpp"
#include "qcx/linalg/tensor.hpp"

namespace qcx::response {

/// Which combination of the orbital-rotation blocks is applied.
enum class ResponseSymmetry {
  kPlus,   ///< (A + B): real (time-even) perturbations.
  kMinus,  ///< (A - B): imaginary (time-odd) perturbations.
  kTamm,   ///< A alone: Tamm-Dancoff excitations.
};

/// How the alpha and beta rotations are coupled.
enum class SpinCoupling {
  kSinglet,       ///< Closed-shell reference, singlet-adapted rotations.
  kTriplet,       ///< Closed-shell reference, triplet-adapted rotations.
  kUnrestricted,  ///< Separate alpha and beta rotations.
  kSpinFlip,      ///< Alpha-to-beta rotations on a high-spin reference.
};

/// The space of orbital rotations a vector lives in.
struct RotationSpace {
  std::size_t occupiedAlpha = 0;
  std::size_t virtualAlpha = 0;
  std::size_t occupiedBeta = 0;
  std::size_t virtualBeta = 0;
  SpinCoupling coupling = SpinCoupling::kSinglet;
  std::size_t frozenCore = 0;
  [[nodiscard]] std::size_t Dimension() const noexcept;
};

/// Counted work of one batched application.
struct PairedApplyStats {
  std::size_t builderCalls = 0;   ///< One is the target.
  std::size_t densities = 0;
  std::size_t quartetPasses = 0;
  std::size_t kernelCalls = 0;
};

class PairedResponseOperator {
 public:
  virtual ~PairedResponseOperator() = default;
  [[nodiscard]] virtual const RotationSpace& Space() const noexcept = 0;
  [[nodiscard]] virtual Result<PairedApplyStats> ApplyMany(
      ResponseSymmetry symmetry, std::span<const linalg::Tensor> trial,
      std::vector<linalg::Tensor>& sigma) const = 0;
  [[nodiscard]] virtual Result<linalg::Tensor> Diagonal(
      ResponseSymmetry symmetry) const = 0;
};

}  // namespace qcx::response
```

RPA needs `(A+B)` and `(A−B)` on different vectors in one iteration; the internal
`ApplyPairMany(plusTrial, minusTrial, plusSigma, minusSigma)` makes **one** `BuildJkMany` call with
2k densities: k symmetric (J and K) for the plus side, k antisymmetric (K only; J of an
antisymmetric density vanishes) for the minus side. The public `ApplyMany` is the single-symmetry
case of the same code. The batching row in every gate is `builderCalls == 1` per iteration.

Consumer map: RHF/RKS Hessian/IR/polarizability `(kPlus, kSinglet)` at 2.2; UHF/UKS Hessian and
stability `(kPlus/kMinus, kUnrestricted/kTriplet)` at 2.3; CIS/TDA `(kTamm)` at 3.1; RPA `(kPlus +
kMinus)` at 3.2; excited gradients `(kPlus)` at 3.4–3.5; SF-TDA `(kTamm, kSpinFlip)` at 3.8. Every
unserved combination is a named refusal at the call, never a missing overload.

**Kernel side.** `grid/xc_kernel_action.hpp` is closed-shell singlet only. S4 needs
`ApplyXcKernelMany(space, densities)`: singlet `f_αα + f_αβ` on the total transition density;
triplet `f_αα − f_αβ`; unrestricted the 2×2 spin block; spin-flip zero in the collinear formalism
(so pure functionals are refused for SF until a non-collinear kernel is served). The triplet and
unrestricted kernels need the spin-resolved second-derivative tier, which excgrid already exposes
for all 33 functionals.

**Gate rows owned by S4:** dense oracle 1e-10 for every served `(symmetry, coupling)` on H2O/STO-3G
and CH2 triplet; batch equals single calls at 1e-12; `builderCalls == 1` and `quartetPasses == 1`
for every batch size; a transposed-antisymmetric-density control fails by >1e-3; every unserved
combination returns its named id.

## A.2 Hessians and the block CPHF solver

```cpp
// response/include/qcx/response/block_solver.hpp
namespace qcx::response {

struct BlockSolveOptions {
  double residualTolerance = 1e-8;
  std::size_t maxIterations = 64;
  std::size_t batchSize = 16;      ///< One builder call per iteration serves the batch.
  bool reuseSubspace = true;
};

struct BlockSolveResult {
  std::vector<linalg::Tensor> solutions;
  std::vector<std::size_t> iterations;
  PairedApplyStats work;
};

[[nodiscard]] Result<BlockSolveResult> SolveBlock(
    const PairedResponseOperator& op, ResponseSymmetry symmetry,
    std::span<const linalg::Tensor> rhs, const BlockSolveOptions& options,
    storage::TensorStoreHandle scratch);

}  // namespace qcx::response
```

The closed-shell Hessian is the standard sum: explicit second-derivative integrals (one-electron,
two-electron through the G4a walks, XC through the grid second-derivative walk with weight
derivatives); the response term `−Σ U^x·(A+B)U^y` as the contraction of the CPHF solutions with
their right-hand sides; and the `S^x` terms with the energy-weighted density. 3N perturbations are
solved in batches; for N = 100 atoms, o = 200, v = 800, 3N solutions of length o·v are about
384 MB, which is why `tensorstore` exists. The planner sizes the batch and the store mode from the
budget and records both.

**RI-J Hessian (2.4).** `E_J = ½ dᵀ(P|Q)d` with `d = (P|Q)⁻¹(P|μν)D_μν`; its second derivative
brings `(μν|P)^xy`, `(P|Q)^xy`, products of first derivatives and the response of `D`. The response
part reuses S4 with an RI-J builder underneath. The rule "differentiate the approximation evaluated"
means an RI-J ground state gets an RI-J CPHF. Gate: FD of the RI-J gradient 1e-6; exact-fit limit
equals the exact Hessian 1e-9; dropping the metric's second derivative fails by >1e-4.

## A.3 Excited states (CIS, TDA, RPA, properties, gradients, spin-flip)

Equations: CIS/TDA `A X = ω X`; RPA `[[A,B],[B,A]]` with metric `diag(1,−1)`, equivalent for
positive-definite `(A−B)` to `(A−B)^{1/2}(A+B)(A−B)^{1/2}T = ω²T` (Stratmann–Scuseria–Frisch 1998),
solved without forming the square root by a paired Davidson on `(A+B)` and `(A−B)` in one subspace.
Hybrid TDA costs the same paired pass as RPA because its exchange needs the unsymmetrised
transition density; pure-functional `(A−B)` is diagonal.

```cpp
// response/include/qcx/response/excitation_solver.hpp
namespace qcx::response {

enum class ExcitationMethod { kTda, kRpa };

struct ExcitationOptions {
  std::size_t roots = 5;
  std::size_t guardRoots = 3;
  double residualTolerance = 1e-6;
  double energyTolerance = 1e-8;
  std::size_t maxIterations = 100;
  std::size_t maxSubspace = 120;
  std::optional<symmetry::IrrepIndex> irrep;
};

struct ExcitedState {
  double energy = 0.0;   ///< Hartree.
  linalg::Tensor x;      ///< TDA: the whole eigenvector.
  linalg::Tensor y;      ///< Empty for TDA.
  double residual = 0.0;
};

struct ExcitationResult {
  std::vector<ExcitedState> states;
  std::size_t iterations = 0;
  PairedApplyStats work;
};

[[nodiscard]] Result<ExcitationResult> SolveExcitations(
    const PairedResponseOperator& op, ExcitationMethod method,
    const ExcitationOptions& options, storage::TensorStoreHandle scratch);

}  // namespace qcx::response
```

Correctness details that decide the item:

- **Guesses:** `max(2n, n+8)` unit vectors on the lowest diagonal entries, symmetry-adapted when an
  irrep is set, completed over every degenerate diagonal shell; dynamic diagonal unit expansions
  continue past the initial guess when the lookahead set needs more vectors. A plain `n`-vector
  unit guess silently skipped the 7.87 eV triplet pair of benzene/6-31G*. No blind global
  probes: `RotationSpace::blockLabels` names symmetry blocks, the solver seeds deterministic
  directions in every declared block not fully covered by the diagonal units (all uncovered
  coordinate units for small blocks, otherwise one dense probe), tracks each declared block's
  lowest Ritz root in the convergence/correction set, and without declared blocks seeds the full
  unguessed complement when it is no larger than the diagonal guess set. `FillBlockLabels`
  requires axis-aligned operations when an XC grid is present (the Lebedev-grid invariance
  condition), mirrors alpha labels for beta on closed-shell references, and surfaces label-table
  errors. The lookahead converges `max(1, guardRoots)` roots above the boundary shell.
- **Preconditioner:** `(D − ω)⁻¹` with a floor of 1e-4 on `|D − ω|`.
- **Orthogonalisation:** two passes of modified Gram–Schmidt against the current basis and the
  pending batch; a vector is rejected when its post-projection norm is ≤1e-12 or ≤1e-10 times its
  pre-projection norm. When the preconditioned correction is rejected, the raw residual direction
  is tried (TDA and the paired RPA plus/minus sides together); a dropped pair is counted.
- **Restart:** keep `roots + guardRoots` Ritz vectors at `maxSubspace`; RPA P/M bases always have
  equal size and restart together.
- **Instability:** benzene/6-31G* RHF has a triplet instability (lowest `(A+B)` eigenvalue −0.0298).
  If `(A−B)` or `(A+B)` has a negative eigenvalue in the subspace, stop with
  `response.reference-unstable` and point at the stability analysis; never report imaginary
  excitation energies as real.
- **Properties:** oscillator strength length form `f = ⅔ ω |⟨0|μ|n⟩|²`, `⟨0|μ|n⟩ = √2 Σ μ_ia
  (X+Y)_ia` for singlets; velocity form from `(X−Y)` as a recorded diagnostic; `⟨S²⟩` for U
  references; NTOs from the SVD of `X(+Y)`, with cube files on request; labels from dominant pairs
  with weight ≥ 0.1 plus the irrep (state the Abelian subgroup used).
- **Triplets/unrestricted:** singlets `kSinglet`, triplets `kTriplet`; one `kUnrestricted` solve
  gives all spin states mixed, and the record states `⟨S²⟩`.
- **Spin-flip TDA (3.8):** high-spin reference, rotations α-occupied → β-virtual, no Coulomb term,
  collinear XC kernel zero, so only exact exchange couples the states; pure functionals refused
  (`response.spin-flip-noncollinear`); ROHF preferred, UHF accepted; every state's `⟨S²⟩` recorded;
  SF gradients/optimisation out (`properties.spin-flip-gradient`, phase 4).
- **Excited gradients (3.4–3.5):** Lagrangian/Z-vector route — unrelaxed difference density,
  `(X+Y)`/`(X−Y)` transition densities, the Z-vector RHS (including the XC third-derivative term
  for DFT), one `(A+B)Z = −R` solve through S4, then contraction with derivative integrals. The
  exchange-type terms contract `(X+Y)⊗(X+Y)` and `(X−Y)⊗(X−Y)` asymmetrically, which is why G4a
  must accept asymmetric pairs. Five-point FD with fixed-root overlap tracking; 1e-7 Eh/bohr (HF),
  1e-6 (DFT); missing tier 3 refuses before the SCF.

**Acceptance ladder:** E0 dense oracle 1e-10; E1 pyscf TDA/TDHF/TDDFT 1e-7 (HF) / 1e-6 (DFT); E2
oscillator strengths 1e-6; E3 TRK 1e-8 in the dense space; E4 length = velocity 1e-8; E5 U vs R
union 1e-10; E6 disk subspace = in-core 1e-12; E7 B-drop control fails >1e-3; E8 singlet kernel in a
triplet run fails E1; E9 one builder call per Davidson iteration, any root count.

**Response builder families (3.3):** RI-J for the Coulomb part with exact/LinK exchange; RI-K applied
to the full transition density (the occupied-index trick does not apply to an o×v rectangle); QFMM
on a transition density has no monopole (zero trace), a measured claim, not an assumption. Every
(builder, response) pair is served with a gate row or refused by name; the planner reads the served
table.

## A.4 The planner (P1 and P2)

```cpp
// driver/include/qcx/driver/algorithm_plan.hpp
namespace qcx::driver {

enum class PlanSource { kUser, kPreset, kModel, kFallback };

template <typename T>
struct PlanAxis {
  T value{};
  PlanSource source = PlanSource::kFallback;
  std::optional<double> predictedSeconds;
};

struct AlgorithmPlan {
  PlanAxis<integrals::CoulombBuilder> coulomb;
  PlanAxis<integrals::ExchangeBuilder> exchange;
  PlanAxis<integrals::ExchangeScreen> exchangeScreen;
  PlanAxis<storage::StoreMode> integralStore;
  PlanAxis<storage::StoreMode> responseStore;
  PlanAxis<backend::DeviceKind> device;
  PlanAxis<std::size_t> responseBatch;
  std::optional<std::string> calibration;
};

struct PlanRequest { /* atoms, basis, aux, method, requested properties,
                        explicit choices, memory budget, disk budget, device */ };

[[nodiscard]] Result<AlgorithmPlan> ResolvePlan(
    const PlanRequest& request, const CalibrationRecord* calibration);

}  // namespace qcx::driver
```

Rules: deterministic (no run-time timing, no randomness, fixed tie-break); an explicit choice is
never demoted — if it cannot serve the request, refuse by name before the SCF and name the
alternative; only admissible plans are costed (one that serves every requested property — this is
what keeps RI-K out of a frequency run); the cost model is counted work × calibrated per-unit rate
from G1's record and nothing else; the record carries every axis, its source, the predicted cost,
and one human log line. Without an installed calibration the fallback ladder is used and
`plan.source = "fallback"` says so. Planner v2 (3.3) adds response-aware costing (Davidson
iterations × builder cost), the disk-vs-recompute subspace choice and the device axis; v2 records
keep saying v2.

## A.5 GPU (D4 scope)

The T1000: fp64 ≈ 0.08–0.1 TFLOPS (1/32 of fp32), 4 GB, 160 GB/s; a 6–12-core AVX2 CPU is ≈0.4–0.8
TFLOPS fp64 (inferred, not measured). So fp64 device integrals and XC cannot be faster than the CPU
on this card; the path must still be complete and portable to a full-fp64 card, and no speed claim
is made on the T1000 for fp64. Certified fp32 lanes can pay on the grid part and carry a per-run
bound: the energy error is bounded by `Σ_points w_i |ε_i|`, known after the run, stored with the
energy, and the gate checks the fp64 − fp32 difference inside it.

Scope: device XC (excgrid `xc-device`, energy/potential/kernel action, fp64 and certified fp32);
device AO evaluation on the grid (absent today — C3 must build it); device J/K through the existing
`gpu_fock_build` path, returning a device tensor and with a `BuildJkMany` device overload;
everything else stays on the host; no device Hessian integrals. The transfer bar is ≤4 KB per SCF
iteration in steady state, counted in the one function that copies; a planted host round trip of
the density raises the count and fails. Gates: device fp64 = host to 1e-8 (energies) / 1e-7
(gradients); fp32 inside the certified bound; transfer ≤4 KB; a machine without a device picks the
host and records why; performance rows are measured and reported, never pass/fail bars.

## A.6 LinK (L1)

For each bra shell pair `(μλ)` and a density-weighted bound, walk only the ket pairs `(νσ)` whose
`Q_μν Q_λσ |P_νσ|` can exceed the threshold; sort each shell's significant partners by `Q` so the
walk stops at the first below-threshold pair. Asymmetric densities need separate row and column
bounds (the larger is used); a symmetric-only screen loses terms silently on transition densities.
LinK on a difference density is where the gain is largest; `link_quartets` is recorded per iteration
so the claim can be shown. Gate rows: K(LinK) vs K(no screen) 1e-10 symmetric and asymmetric; counted
slope ≤1.15 on C10–C80; Schwarz-only control slope ≥1.8; SCF energy equals the unscreened energy to
1e-9 on the ten-molecule set; asymmetric path equals the dense general kernel 1e-12; record
`exchange_screen = "link"`, `link_quartets`, `link_threshold`.

## A.7 Geometry integration (lane G ↔ qcx)

The library's public surface, written so qcx adapts it with one thin class:

```cpp
// In the new library (namespace placeholder `vg`; the name is the owner's).
namespace vg {

enum class Status : std::uint8_t {
  kOk = 0, kInvalidArgument, kNotConverged, kSurfaceFailed, kUnsupported,
};

enum class Request : std::uint8_t { kEnergy = 1, kGradient = 2, kHessian = 4 };

struct SurfacePoint {
  double energy = 0.0;
  std::vector<double> gradient;   ///< 3N, empty unless requested.
  std::vector<double> hessian;    ///< 3N x 3N row-major, empty unless requested.
  std::uint64_t fingerprint = 0;
  std::uint8_t hessianSource = 0; ///< 0 analytic, 1 FD of gradients, 2 model/updated.
};

class Surface {
 public:
  virtual ~Surface() = default;
  virtual Status Evaluate(std::span<const double> coordinates, Request request,
                          SurfacePoint& point, std::string& message) = 0;
};

struct OptimizationProfile { double maxForce, rmsForce, maxStep, rmsStep, energyChange; };
OptimizationProfile TightProfile() noexcept;

struct OptimizerOptions {
  enum class Coordinates : std::uint8_t { kCartesian, kRedundantInternal, kTric } coordinates =
      Coordinates::kTric;
  enum class Target : std::uint8_t { kMinimum, kTransitionState } target = Target::kMinimum;
  OptimizationProfile profile = TightProfile();
  std::size_t maxIterations = 200;
  double trustRadius = 0.3;
  std::vector<Constraint> constraints;
};

struct OptimizationStep { /* energy, gradient norms, step norms, trust radius, coordinates */ };
struct OptimizationResult {
  Status status;
  std::vector<double> coordinates;
  std::vector<OptimizationStep> trajectory;
  std::size_t surfaceCalls = 0;
};

OptimizationResult Optimize(Surface& surface, std::span<const double> start,
                            std::span<const int> atomicNumbers,
                            const OptimizerOptions& options);
} // namespace vg
```

qcx's side is one adapter, `driver/src/calculation_surface.cpp` (S13), implementing `vg::Surface`
over `Calculation`; the SCF warm start (`GuessPolicy::kProjectPrevious`) is applied inside the
adapter, so the library never knows what a density is. Input block:

```
[optimization]
target = minimum          # minimum | transition_state
coordinates = tric        # cartesian | redundant | tric
profile = tight           # loose | default | tight
max_steps = 200
initial_hessian = model   # model | analytic | read
constraints = "distance 1 2 1.10; dihedral 1 2 3 4 180"
excited_root = 0          # 0 = ground state
```

`[frequencies] run = true` after a converged optimisation reuses the final SCF and the plan; thermo
runs on the frequencies; an imaginary mode at a supposed minimum is reported prominently.

Gate (O1): converged geometries equal the independent `opt_check` optimiser at 1e-4 Bohr at the
verytight profile (the force bar is tied to λ_min; water dimer λ_min = 6.5e-4 Eh/bohr²); the surface
calls `Gradient()` once per step (one SCF, not two); the geometry is symmetrised before symmetry
detection (unsymmetrised benzene drifts and loses σ = 12); the tight profile is the default; warm
starts are counted lower than cold; a sign-flipped adapter fails as `geometry.not-converged`.

## A.8 VPT2/GVPT2 and thermochemistry

Semi-numerical VPT2: cubic and semi-diagonal quartic constants from central differences of analytic
Hessians along normal modes (2n+1 Hessians), reusing `ComputeHarmonicData`'s FD machinery. DVPT2
with Martin's resonance test is the default; GVPT2 (D5) removes Fermi type 1 and 2 resonances from
the perturbative sum and couples the resonant states (plus Darling–Dennison 1-1 and 2-2) in a small
variational matrix. Gates: Morse exactness (fundamental = ω_e − 2ω_e x_e to 1e-8 relative from the
analytic potential); independent numpy VPT2 1e-6 cm⁻¹; independent numpy GVPT2 1e-6 cm⁻¹ on H2CO
(Fermi) and H2O (1-1); no-resonance limit equals plain VPT2 exactly; step convergence 0.5 cm⁻¹;
Coriolis-drop control moves the H2O bend by >1 cm⁻¹; a forced resonance left in the perturbative
sum diverges (>100 cm⁻¹ on the model). Anharmonic IR intensities stay out (phase 7). The record
stores the resonance thresholds; the docs warn that changing them can move bands by several cm⁻¹.

Thermochemistry: RRHO at 1 bar, symmetry number from `symmetry`, optional quasi-RRHO with its
cut-off recorded; anharmonic ZPE replaces the harmonic one in the enthalpy when VPT2 is on. Gate:
an independent numpy RRHO on identical frequencies, masses, symmetry number and constants at 1e-10
relative; a JANAF Ar row reported; linear-molecule and imaginary-mode refusals.

## A.9 Disk

One rule: every out-of-core path for response and properties goes through `tensorstore` (0.4),
because `storage` is right of `response` in the DAG. The existing `storage/` stores keep serving the
SCF where they already do.

| What | In core | Disk | Chosen by |
| --- | --- | --- | --- |
| ERI cache (SCF) | `eri_cache_store = memory` | `= disk` (exists) | planner |
| RI 3-index | memory | `ri_tensor_mode = "disk"` (exists) | planner |
| Davidson subspace | tensorstore memory | tensorstore disk | planner, budget |
| CPHF blocks (Hessian) | tensorstore memory | tensorstore disk | planner, budget |
| FD Hessian points (H4, VPT2) | — | checkpoint per point, restartable | always |

Gate for every row: disk = memory 1e-12 with a forced small budget, and a counted I/O row (bytes
read/written recorded); a store that drops one block fails the equality. The 0.4 landing includes
one test that a `response`-module target links `qcx-tensorstore` and the DAG check passes.

## A.10 Traps and risks (the load-bearing list)

1. **DAG:** response/Hessian cannot reach `storage/`; `tensorstore` is the only legal path. The 0.4
   landing proves the link direction.
2. **RO non-stationarity under a U parametrisation:** U-type response on an RO reference gives wrong
   Hessians and excitations silently. RO gets spin-flip TDA only; RO frequencies come from FD of
   analytic gradients; Roothaan orbital energies are parameter choices (0.069 Eh spread), never a
   response diagonal.
3. **Non-canonical orbitals:** after ROHF/localisation/frozen orbitals, `F_ij`/`F_ab` are not
   diagonal; build A from the full Fock blocks and add a rotated-orbital dense-oracle row.
4. **RPA instabilities:** stop by name (`response.reference-unstable`) and point at stability.
5. **Grid weight derivatives:** without them Hessians and excited gradients miss the rotational sum
   rule by ~1e-5; weight derivatives are on by default and the sum rule is a measured grid bound.
6. **Tier-3 coverage:** a functional without the XC third derivative must be refused by name, never
   run with the term zeroed.
7. **tpss_c noise:** host libm noise moves `vsigma` by O(1) in ill-conditioned regions; TPSS-family
   Hessians and excited gradients are refused until excgrid fixes the conditioning, and the sweep
   carries a measured noise bar.
8. **Device FMA:** device and host differ by more than 1 ulp; the device bar is 1e-8 or the certified
   bound, never bitwise equality.
9. **T1000 fp64:** no fp64 speed claims on this card; performance rows are measured and reported.
10. **Hessian memory:** 3N CPHF solutions do not fit for large molecules; block batches through
    `tensorstore`; the planner sizes them and the record carries peak resident bytes.
11. **LinK with asymmetric densities:** separate row/column bounds; a pinned asymmetric row.
12. **Builder consistency:** response must use the same approximation as the ground state; the
    driver's `total_gradient` ignoring `fock_builder` is already a defect (Q-620) and must be fixed
    before the RI-J Hessian.
13. **Phase renumbering** would invalidate every refusal id's owning phase; D1 keeps the numbers.
14. **Schema ownership:** only qcx bumps the schema, once per feature PR.
15. **Root flipping:** overlap tracking; losing the root is `geometry.root-lost`, never a silent
    switch.
16. **Abelian symmetry only:** E/T irreps split; label in the subgroup used and say which.
17. **VPT2 resonances and FD noise:** deperturbed default, step-convergence row, tight SCF at every
    displaced point.
18. **No internal references in code:** grep for `Q-[0-9]`, stage names and lane paths before every
    PR; the commit hook and self-review back it.
19. **ECP placement:** Phase 3 tail (D11); any "fully capable" claim says "H–Kr for def2 bases".
20. **excgrid pin churn:** three pins in the phase; each lists every moved number; no feature PR
    shares a pin bump.
21. **Gate ladder:** `tools/check_gate_tolerances.py` refuses SCF gates at or below 1e-10; the 1e-12
    bars here are for deterministic linear algebra (batch = single, disk = memory), not SCF-limited
    quantities.
22. **Exact zero modes:** the OH ²Π ROHF orbital Hessian has an exact zero mode; solve per irrep when
    symmetry is on and project known zero modes out.
23. **tensorstore budget leak:** `WorkspaceBudget::Release` never returns capacity; use the Q-619
    pool that reserves once, and add a row that peak resident bytes stay flat across batches.
24. **Aux basis labels:** `integrals/aux_basis.hpp` calls the cc-*-rifit sets "J-only" but they are
    MP2 fits; fix the labels and add a planner row that the RI-J aux set is a JK/J fit.
25. **Spin-flip needs exact exchange:** a pure functional gives uncoupled orbital-energy differences
    that look plausible; refuse it by name and keep a hybrid dense-oracle row.
26. **GVPT2 thresholds:** recorded inputs; the docs warn the bands move with them; the no-resonance
    limit is exact.

