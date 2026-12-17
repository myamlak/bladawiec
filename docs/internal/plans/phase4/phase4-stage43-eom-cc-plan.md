# Stage 3 Plan (Phase 4): EOM-CC (EE) Foundation

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Parent Document:** `docs/phase4/phase4-master-plan.md`
**Duration Estimate:** 5–7 working days (most complex stage of Phase 4)
**Source:** DeepSeek planning conversation, 2026-08-29 (the pasted conversation head,
transformed into repo form).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers are claimed at kickoff. Sequencing note: this stage consumes
CCSD amplitudes (T1/T2, H̄) — either from Phase 3's Stage 3.6 or a minimal in-stage CCSD.

**Goal:** Implement equation-of-motion coupled-cluster (EOM-CC) for excitation energies
starting from the CCSD ground state. This delivers correlated excited states with balanced
treatment of dynamic and static correlation.

**Entry Criteria:**
- Stages 1–2 complete: Davidson solver working, response infrastructure established.
- correlation module has a CCSD implementation (T1/T2 amplitudes, H̄ construction) — or a
  minimal CCSD is added here.
- integrals module provides AO→MO integral transforms (from Stage 1.3).
- linalg module has the working ComputeLowestEigenpairs (Spectra) seam.

**Exit Criteria:**
- EOM-EE-CCSD excitation energies for H2, H2O (STO-3G) match pyscf eom_ccsd to < 1e-5 Eh.
- EOM transition dipoles computed and validated.
- EOM-IP and EOM-EA working for small molecules (stretch goal).
- response module extended with the EOM-CC path alongside TDA/TDDFT.
- Input schema supports method = "eom-ee".

---

## Stage 3 Detailed Plan

### 3.1 CCSD Ground State Verification

**Objective:** Ensure CCSD amplitudes (T1, T2) are available and correct for EOM-CC
construction.

**Tasks:**
- **CCSD Status Check:** if the correlation module already has CCSD, verify T1/T2
  amplitudes match pyscf for H2, H2O (STO-3G); otherwise implement minimal closed-shell CCSD
  (standard iterative T1/T2 equations, DIIS acceleration) and validate against pyscf.
- **CCSD Amplitude Equations:** T1: ⟨Φ_ia|H̄|Φ_0⟩ = 0; T2: ⟨Φ_ij^ab|H̄|Φ_0⟩ = 0; H̄ =
  e^{−T} H e^{T}; standard spin-adapted closed-shell equations.
- **Integral Requirements:** antisymmetrized MO integrals ⟨ij||ab⟩, ⟨ia||jb⟩, ⟨ab||cd⟩,
  ⟨ij||kl⟩ and Fock elements f_ia, f_ab, f_ij — built from MoTwoElectronIntegrals
  (Stage 1.3) with antisymmetrization.
- **Validation Strategy:** H2 (STO-3G) CCSD energy vs pyscf to 1e-10; H2O (STO-3G) to 1e-8;
  T1/T2 norms match; CCSD total = MP2 + higher-order corrections (sanity check).

**Unit Tests (if CCSD added):** 3–5 tests in correlation/tests/ccsd_test.cpp against pyscf
  reference values.

**Outcome:** CCSD amplitudes available for EOM-CC; validated against pyscf.
**Validation:** CCSD energies for H2, H2O match pyscf.

### 3.2 H̄ Matrix-Vector Products (EE)

**Objective:** Implement the similarity-transformed Hamiltonian H̄ acting on excitation
vectors.

**Tasks:**
- **EOM-EE Vector Structure:** singles r_ia (n_occ × n_vir) + doubles r_ij^ab
  (n_occ² × n_vir²).
- **H̄ Blocks:** H̄SS (f_ab δ_ij − f_ij δ_ab + ⟨aj||ib⟩), H̄SD, H̄DS, H̄DD (all
  contractions); implement matrix-vector products σ_ia and σ_ij^ab with efficient tensor
  contractions — never an explicit H̄ matrix.
- **Optimization Strategies (corrected 2026-08-30, scaling-audit fixes P-H, D103 — A811
  §(a) finding 3):** pre-computed intermediate tensors only where they fit the
  WorkspaceBudget — the V⁴-class W_ia,kl^cd is ~300 TB at N=350 and is
  **on-the-fly-only at scale**; W_ia,jb is (OV)² = 0.281·N⁴ B (crossing the 16 GiB cap
  at N ≈ 500) and is (i,j)-blocked or streamed per the phase-3 master §5.1 routing;
  permutational symmetry of r_ij^ab; BLAS batching via the D38 seam; Tensor sparsity
  policies for memory.
- **Validation (Small Cases):** H2 (STO-3G) — build the tiny explicit H̄ matrix and compare
  matrix-vector products; H2O (STO-3G) — explicit H̄ (~50×50) comparison; verify H̄ is
  non-Hermitian (EOM-CC is not variational) but has real eigenvalues.

**Unit Tests:** H2 and H2O explicit-vs-contracted H̄ matrix-vector products; non-Hermitian
  structure verified.

**Outcome:** Efficient H̄ matrix-vector products for EOM-EE; validated against explicit
construction for small systems.
**Validation:** 3–4 unit tests in tests/eom_ee_hbar_test.cpp.

### 3.3 EOM-EE Solver

**Objective:** Solve the EOM-EE eigenvalue problem with the Davidson solver.

**Tasks:**
- **Non-Hermitian Davidson Solver:** EOM-CC's H̄ ≠ H̄† — real arithmetic with left/right
  eigenvector pairs (standard for EOM-CC); extend the DavidsonEngine from Stage 1.2 to
  handle non-Hermitian matrices (right and left subspaces, projected non-Hermitian
  eigenproblem, left eigenvectors for transition properties).
- **EomEeSolver Class:** takes CCSD amplitudes, MO integrals, ResponseOptions; returns
  excitation energies, right/left eigenvectors, oscillator strengths.
- **Ground State Verification:** EOM-EE eigenvalues must include the CCSD ground state
  (ω = 0) — the lowest eigenvalue ≈ 0 validates the H̄ construction.
- **Convergence Criteria:** residual norm ‖H̄ r − ω r‖ < 1e-7 (tight); subspace dimension
  typically 20–50; max 100 iterations (< 20 expected for small systems).

**Unit Tests:** H2 and H2O (STO-3G) EOM-EE vs pyscf eom_ccsd; ground state eigenvalue = 0;
  singlet/triplet patterns.

**Outcome:** EOM-EE solver producing excitation energies for small molecules.
**Validation:** 4–6 unit tests in tests/eom_ee_test.cpp.

### 3.4 EOM Transition Properties

**Objective:** Compute transition dipoles and oscillator strengths for EOM-EE states.

**Tasks:**
- **Left Eigenvectors:** ⟨L_n|H̄ = ω_n ⟨L_n|; biorthonormalize ⟨L_m|R_n⟩ = δ_mn.
- **Transition Dipole Formula:** μ_n = ⟨L_n|μ̄|R_0⟩ + ⟨L_0|μ̄|R_n⟩ with the
  similarity-transformed dipole μ̄ = e^{−T} μ e^{T} (only single and double commutators
  survive for the dipole); MO-basis dipole integrals from the properties module.
- **Oscillator Strength:** f_n = (2/3) ω_n |μ_n|² (singlet); spin adaptation factor √2 for
  closed-shell.

**Unit Tests:** H2 (STO-3G) oscillator strength vs pyscf eom_ccsd; H2O (STO-3G) transition
  dipoles vs pyscf; sum rule Σ_n f_n ≈ N_electrons.

**Outcome:** EOM-EE transition properties validated.
**Validation:** 2–3 unit tests in tests/eom_transition_test.cpp.

### 3.5 EOM-IP and EOM-EA (Stretch Goal)

**Objective:** Implement EOM-IP (ionization potentials) and EOM-EA (electron affinities)
for correlated ionized/attached states.

**Tasks:**
- **EOM-IP Vector Structure:** 1h space r_i + 2h1p space r_ij^a (n_occ + n_occ² × n_vir).
- **EOM-EA Vector Structure:** 1p space r_a + 1h2p space r_i^ab (n_vir + n_occ × n_vir²).
- **H̄ Blocks for IP/EA:** different block structure than EE; reuse contraction kernels
  where possible; solve with the non-Hermitian Davidson solver (typically easier than EE —
  smaller spaces).
- **Validation:** H2O (STO-3G) EOM-IP vs pyscf eom_ip_ccsd; EOM-EA vs pyscf eom_ea_ccsd;
  qualitative comparison with experimental ionization potentials.

**Unit Tests (if implemented):** 2–4 tests in tests/eom_ip_ea_test.cpp.

**Outcome:** EOM-IP and EOM-EA working for small molecules (if time permits).
**Validation:** Match pyscf to < 1e-4 Eh.

### 3.6 Input/Output Integration

**Objective:** Add EOM-CC to the input/output schema.

**Tasks:**
- **TOML Input Schema:** `[response]` method = "eom-ee"/"eom-ip"/"eom-ea";
  `[response.eom]` ccsd_conv, max_ccsd_iter.
- **JSON Result Block:** method, ccsd_ground_energy, excitation_energies,
  oscillator_strengths.
- **Driver Flow:** `qcx run input.toml` with method = "eom-ee": SCF → CCSD (T1, T2) →
  EOM-EE → JSON.

**Validation Tests:** parse test; driver test (H2O EOM-EE from qcx run → JSON contains
  correct energies).

**Outcome:** EOM-CC accessible from the input file.
**Validation:** 2–3 driver tests.

### 3.7 Performance & Memory Optimization

**Objective:** Ensure EOM-CC runs efficiently for target molecules.

**Tasks:**
- **Tensor Contraction Optimization:** linalg batched GEMM (D38) for H̄ contractions;
  pre-computed intermediates; on-the-fly contraction (no explicit 4-index arrays).
- **Memory Management (restated 2026-08-30, scaling-audit fixes P-H, D103 — A811 §(a)
  finding 3):** H̄DD is the largest block (n_occ² × n_vir² doubles) — one dense R2 vector
  is (OV)² = 0.281·N⁴ B, 115 GB at N=800. The "100–200 basis within 4 GB RAM" target
  fails at its own upper bound: at N=200 one vector is ~450 MB and a 8–12-vector ×
  left+right Davidson is ~7–11 GB. Honest envelope: dense in-memory EOM-EE is N ≲
  250–350 (per-root (OV)² crossing N ≈ 267 at 12 vectors × L/R); beyond it the (OV)²
  stream/block path of the phase-3 master §5.1. Every run is admitted through the
  WorkspaceBudget pre-flight (D86/C3-res), never assumed to fit.
- **Parallelization:** OpenMP for contraction loops; Backend<CudaTag> deferred to Stage 6.
- **Benchmarks:** H2O (cc-pVDZ) EOM-EE < 1 second; benzene (cc-pVDZ) EOM-EE < 1 minute.

**Outcome:** Acceptable performance for small-to-medium molecules.
**Validation:** Benchmarks recorded; no memory issues.

### 3.8 Integration & Regression Testing

**Objective:** Ensure Stage 3 additions don't break existing functionality.

**Tasks:**
- **Cross-Module Consistency:** CCSD (correlation) unaffected by EOM-CC; the shared
  Davidson solver still works for TDA/TDDFT; the properties module functions after EOM-CC.
- **Regression Pins:** H2O (STO-3G, RHF/CCSD) EOM-EE first excitation; H2 (STO-3G) EOM-EE
  ground state = 0 (exact); H2O (STO-3G) EOM-EE oscillator strength — pinned against pyscf.
- **All Tests Green:** MSVC Debug/Release, ASan, WSL gcc/clang; no regressions.

**Outcome:** Stage 3 fully integrated.
**Validation:** Full ctest suite passes.

### 3.9 Documentation & D-Record

**Objective:** Update architecture and decisions.

**Tasks:**
- **Architecture Update:** §5.6 "EOM-CC (EE) implemented; validated against pyscf"; §14
  with EOM-CC module status; H̄ contraction strategies documented.
- **D-Records:** non-Hermitian Davidson vs alternative solvers; EOM-IP/EA implementation
  status (if deferred); deviations from standard EOM-CC equations.
- **Doxygen:** document EomEeSolver, the H̄ matrix-vector product code, transition
  properties.

**Outcome:** Documentation current.
**Validation:** docs CI passes.

---

## Stage 3 Exit Criteria Checklist

- [ ] CCSD amplitudes validated against pyscf (if implemented).
- [ ] H̄ matrix-vector products correct for small systems (3+ tests).
- [ ] EOM-EE solver produces excitation energies matching pyscf (4+ tests).
- [ ] Transition dipoles and oscillator strengths validated (2+ tests).
- [ ] EOM-IP/EOM-EA implemented (stretch) or documented as deferred.
- [ ] Input/Output schema extended for EOM-CC.
- [ ] Full test suite green; no regressions.
- [ ] Architecture and decisions updated.

**Stage 3 Deliverable:** EOM-EE-CCSD solver for correlated excited states, validated
against pyscf, integrated with `qcx run`.

**Next Step:** Stage 4 — Excited-State Gradients.
