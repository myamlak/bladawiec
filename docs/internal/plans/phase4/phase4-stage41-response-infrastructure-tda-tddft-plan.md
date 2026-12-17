# Stage 1 Plan (Phase 4): Response Infrastructure & TDA/TDDFT Core

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Parent Document:** `docs/phase4/phase4-master-plan.md`
**Duration Estimate:** 3–5 working days (given the existing infrastructure and team velocity
from Phases 1–3)
**Source:** DeepSeek planning conversation, 2026-08-29 (the pasted conversation head,
transformed into repo form).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers are claimed at kickoff.

**Goal:** Build the fundamental response-theory infrastructure: the response module
skeleton, the Davidson eigensolver wrapper, and working TDA/TDDFT for RHF references.

**Entry Criteria:**
- scf module provides converged RHF/RKS ground states (density, MO coefficients, orbital
  energies).
- integrals module exposes AO and MO integral transforms (via the existing 4-index
  transformation or RI/DF).
- linalg module has the working Spectra DavidsonSymEigsSolver seam (D29).
- io/driver schema extensible for the `[response]` input block.

**Exit Criteria:**
- TDA/TDDFT excitation energies for H2, H2O, HF, N2, CO (STO-3G/cc-pVDZ) pinned against
  pyscf to < 1e-5 Eh.
- Oscillator strengths from transition dipoles match pyscf to < 1e-4 (dimensionless).
- response module compiles, links, passes all tests on MSVC Debug/Release, ASan, WSL
  gcc/clang.
- Module DAG updated in check_dag.py with response in the correct position.

---

## Stage 1 Detailed Plan

### 1.1 Module Skeleton & Build Integration

**Objective:** Create the response/ directory with correct CMake wiring and DAG position.

**Tasks:**
- **Directory Structure:** response/ with include/qcx/response/, src/, tests/; CMakeLists.txt
  for the libqcx-response target; headers response_types.hpp, davidson_engine.hpp, tda.hpp,
  tddft.hpp; sources davidson_engine.cpp, tda.cpp, tddft.cpp.
- **CMake Integration:** add_subdirectory(response) in the top-level CMakeLists.txt; link
  qcx-core, qcx-backend, qcx-memory, qcx-linalg, qcx-molecule, qcx-basisset, qcx-integrals,
  qcx-scf; add libqcx-response to the check_dag.py ORDER in the correct position
  (`... → scf → response → ...`).
- **DAG Verification:** `python tools/check_dag.py` passes; response does not depend on io,
  driver, properties, or storage (those are downstream).
- **Namespace & Types:** namespace qcx::response; core types ExcitationEnergy,
  TransitionDipole, OscillatorStrength, ResponseState, ResponseResult; a ResponseOptions
  struct (n_states, method tda/tddft, target_symmetry optional, convergence_threshold,
  max_iterations).

**Outcome:** libqcx-response builds as an empty shell with types; DAG valid; tests compile
and link.
**Validation:** `ctest -R response` passes (a smoke test at this point).

### 1.2 Davidson Eigensolver Engine

**Objective:** Implement a matrix-free Davidson solver wrapper that accepts arbitrary
matrix-vector product functions.

**Tasks:**
- **DavidsonEngine Class:** template over the matrix-vector product (shape sketch —
  `operator()(const Eigen::VectorXd&) -> Eigen::VectorXd`); constructor takes the
  matrix-vector product, n_states, max_subspace_dimension (default 100); Solve() returns
  the lowest n_states eigenpairs.
- **Implementation Details:** subspace construction via modified Gram-Schmidt; projected
  Hamiltonian H_proj = V^T A V diagonalized with Eigen::SelfAdjointEigenSolver (subspace
  dimension typically 20–100); residual r_i = A v_i − λ_i v_i with ‖r_i‖ < threshold;
  optional diagonal preconditioner (D − λ_i)^{-1} where D is the diagonal of A (orbital
  energy differences for TDA); restart when the subspace exceeds max_subspace_dimension;
  root-homing or block Davidson to prevent convergence to the same state.
- **Spectra Integration (Alternative/Validation):** wrap Spectra's DavidsonSymEigsSolver as
  a backend option; compare with the hand-rolled Davidson for small cases — both agree to
  1e-8.
- **Error Handling:** kConvergenceFailure if not converged within max_iterations;
  kInvalidArgument if n_states < 1 or max_subspace_dimension < n_states.

**Unit Tests:** known diagonal matrix (H2 orbital energies) → exact eigenvalues; random
symmetric dense matrix vs Eigen full diagonalization; near-degenerate convergence behavior;
restart logic with a small max_subspace_dimension.

**Outcome:** DavidsonEngine template class with unit tests passing on all CI lanes.
**Validation:** 5+ unit tests in tests/davidson_engine_test.cpp.

### 1.3 Integral Transform Infrastructure

**Objective:** Provide the MO-basis two-electron integrals (ia|jb), (ij|ab) needed for the
TDA/TDDFT matrices.

**Tasks:**
- **AO→MO Transformation:** Option A (explicit 4-index transform, O(N⁵), small molecules
  only) as validation; Option B (RI/DF — BuildRiTensor (D41) → MO transform → assemble
  (ia|jb) = Σ_P (ia|P)(jb|P), O(N⁴)) as primary. **Decision:** Option B primary, Option A
  validation for small cases.
- **Integral Classes:** MoTwoElectronIntegrals (holds (ia|jb) and (ij|ab) tensors or lazy
  evaluators); RiThreeCenterMoIntegrals (holds (ia|P) and (ij|P) for RI assembly);
  constructor takes ScfResult and the integral engine.
- **Symmetry Exploitation:** initially skip symmetry — validate correctness first, then add
  SymmetryPolicy as an optimization.

**Unit Tests:** (ia|jb) from explicit 4-index vs RI/DF for H2 (STO-3G) agrees to 1e-8;
  (ij|ab) antisymmetry (ij|ab) = −(ij|ba); count and index-range checks.

**Outcome:** MoTwoElectronIntegrals class with RI/DF assembly; tested for small molecules.
**Validation:** 3–5 unit tests in tests/mo_integral_transform_test.cpp.

### 1.4 TDA Implementation (RHF)

**Objective:** Implement the Tamm-Dancoff approximation for closed-shell RHF references.

**Tasks:**
- **TDA Matrix Definition:** singlet A_ia,jb = δ_ij δ_ab (ε_a − ε_i) + 2(ia|jb) − (ij|ab);
  triplet A_ia,jb = δ_ij δ_ab (ε_a − ε_i) − (ij|ab); indices i,j occupied, a,b virtual.
- **Matrix-Vector Product (crucial for matrix-free):** diagonal part element-wise (O(N²));
  Coulomb term Σ_jb (ia|jb) X_jb via RI as two matrix multiplications (O(N⁴)); exchange
  term Σ_jb (ij|ab) X_jb via RI as two matrix multiplications (O(N⁴)); Backend<CpuTag>
  initially, Backend<CudaTag> later (Stage 6).
- **TdaSolver Class:** takes MoTwoElectronIntegrals, ScfResult, ResponseOptions; constructs
  the DavidsonEngine with the TDA matrix-vector product; returns ResponseResult with
  excitation energies and eigenvectors (transition amplitudes X_ia).
- **Dense Validation (Small Systems):** for H2, H2O (STO-3G, < 20 basis functions) build the
  full TDA matrix explicitly, diagonalize with Eigen::SelfAdjointEigenSolver, compare with
  Davidson — must match to 1e-8.

**Unit Tests:** H2 (STO-3G) 1×1 trivial check; H2O (STO-3G) vs explicit diagonalization; HF
  (STO-3G) vs pyscf reference values; singlet/triplet splitting matches expectation
  (singlet higher due to +2(ia|jb)).

**Outcome:** Working TDA solver for RHF; excitation energies pinned against pyscf.
**Validation:** 4–6 unit tests in tests/tda_test.cpp.

### 1.5 TDDFT Implementation (RKS)

**Objective:** Extend TDA to full TDDFT with the B matrix (Casida equation).

**Tasks:**
- **Casida Equation:** full TDDFT via (A − B)(A + B) |X+Y⟩ = ω² |X+Y⟩ (or the
  non-Hermitian form); singlet A and B matrices with the c_x exact-exchange fraction
  (1 for pure DFT, 0.2 for B3LYP) and the XC kernel second derivative f_xc.
- **XC Kernel Integration (Libxc):** f_xc = δ²E_xc/δρ² for LDA, GGA, hybrids; grid-based
  integration f_xc_ia,jb = Σ_grid w_g φ_i φ_a f_xc φ_j φ_b reusing the grid module (D62:
  Lebedev/radial grids, AO evaluator).
- **Matrix-Vector Product with B:** full TDDFT requires A·X + B·Y and B·X + A·Y — two
  separate contractions reusing the TDA kernels; alternatively the transformed Hermitian
  form (A−B)^{1/2}(A+B)(A−B)^{1/2} Z = ω² Z.
- **Tamm-Dancoff Approximation Toggle:** method = "tda" solves A·X = ω·X (Stage 1.4);
  method = "tddft" solves the full Casida; default to TDA for stability, full TDDFT where B
  matters.

**Unit Tests:** H2 (STO-3G) TDDFT vs TDA differ slightly (small B effect); H2O
  (PBE/STO-3G) vs pyscf TDDFT; the B=0 limit reproduces Stage 1.4 results.

**Outcome:** Working TDDFT solver for RKS; validated against pyscf for LDA/PBE.
**Validation:** 3–5 unit tests in tests/tddft_test.cpp.

### 1.6 Transition Dipole Moments & Oscillator Strengths

**Objective:** Compute transition dipoles from excited-state eigenvectors.

**Tasks:**
- **Transition Dipole Formula:** μ_n = √2 Σ_ia X_ia ⟨φ_i|r|φ_a⟩ (singlet, length gauge);
  MO-basis dipole integrals from the AO basis using the properties module's dipole
  infrastructure.
- **Oscillator Strength:** f_n = (2/3) ω_n |μ_n|² (singlet); f_n = 0 for triplets
  (spin-forbidden in the non-relativistic limit).
- **Integration with the properties module:** use the existing DipoleIntegrals (or compute
  from AO integrals); TransitionDipole type in response_types.hpp.
- **Result Block:** ResponseResult contains excitation_energies, oscillator_strengths,
  transition_dipoles, eigenvectors (optional, for debugging).

**Unit Tests:** H2 (STO-3G) oscillator strength matches pyscf; the Thomas-Reiche-Kuhn sum
  rule Σ_n f_n = N_electrons approximately for a small basis.

**Outcome:** Transition dipoles and oscillator strengths computed and validated.
**Validation:** 2–3 unit tests in tests/transition_properties_test.cpp.

### 1.7 Input/Output Schema Extension

**Objective:** Add the `[response]` block to the TOML input schema and the JSON result block.

**Tasks:**
- **TOML Input Schema (io module):** `[response]` with method ("tda"/"tddft"), n_states,
  target_symmetry (optional, e.g. "A1", "B2"), convergence, max_iterations; extend RunInput
  with ResponseOptions; validate the method string.
- **JSON Result Block:** `"response": { method, n_states, excitation_energies,
  oscillator_strengths, transition_dipoles }`; extend the driver's FillResponse
  (analogous to FillProperties from D52).
- **Driver Integration:** `qcx run input.toml` with a `[response]` block triggers the
  response calculation after SCF convergence; exit codes stay 0/1/2.

**Validation Tests:** parse test (TOML → RunInput options); driver test (H2 response run →
  JSON contains excitation energies).

**Outcome:** End-to-end response calculation from input file to JSON output.
**Validation:** 3–4 driver tests in tests/driver_test.cpp (or a separate
  driver_response_test.cpp).

### 1.8 Integration & Regression Testing

**Objective:** Ensure the new module doesn't break existing functionality; add regression
pins.

**Tasks:**
- **Cross-Module Consistency:** SCF energy unchanged after response calculations (response
  must not modify the ground state); properties module still works when response runs
  first.
- **Regression Pins:** H2O (STO-3G, RHF/TDA) first excitation energy; H2O (STO-3G,
  PBE/TDDFT) first excitation energy; H2 (STO-3G, RHF/TDA) oscillator strength — pinned
  against pyscf values.
- **Cross-Backend Consistency (CPU only for now):** MKL vs OpenBLAS vs Eigen-only TDA
  energies agree to 1e-10.
- **Performance Smoke Test:** benzene (cc-pVDZ, ~100 basis functions), 5 states in
  < 10 seconds (CPU).

**Outcome:** All existing + new tests green on MSVC Debug/Release, ASan, WSL gcc/clang.
**Validation:** Full ctest suite passes; no regressions.

### 1.9 Documentation & D-Record

**Objective:** Update architecture and decisions.

**Tasks:**
- **Architecture Update:** mark the response module as real in architecture.md §3; §5.5
  updated ("TDA/TDDFT implemented, validated against pyscf"); §14 (Current State) with
  response module details.
- **D-Record:** deviations (e.g., RI/DF chosen over explicit 4-index for (ia|jb) assembly);
  the Davidson solver implementation choice (hand-rolled vs Spectra); performance
  observations.
- **Doxygen:** document all public headers — davidson_engine.hpp, tda.hpp, tddft.hpp.

**Outcome:** Documentation current; decisions recorded.
**Validation:** docs CI job passes.

---

## Stage 1 Exit Criteria Checklist

- [ ] libqcx-response builds and links on all platforms.
- [ ] check_dag.py passes with response in the correct position.
- [ ] Davidson solver passes unit tests (5+).
- [ ] MO integral transform (RI/DF) passes unit tests (3+).
- [ ] TDA solver matches pyscf for H2, H2O, HF (4+ tests).
- [ ] TDDFT solver matches pyscf for LDA/PBE (3+ tests).
- [ ] Transition dipoles and oscillator strengths validated (2+ tests).
- [ ] `[response]` input block parsed; JSON output generated.
- [ ] Full test suite green (no regressions).
- [ ] Architecture and decisions updated.

**Stage 1 Deliverable:** A working TDA/TDDFT excited-state calculator for RHF/RKS
references, validated against pyscf, accessible via the `qcx run` input file.

**Next Step:** Stage 2 — CPHF/CPKS & Response Properties.
