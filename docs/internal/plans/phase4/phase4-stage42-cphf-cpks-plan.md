# Stage 2 Plan (Phase 4): CPHF/CPKS & Response Properties

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Parent Document:** `docs/phase4/phase4-master-plan.md`
**Duration Estimate:** 3–4 working days
**Source:** DeepSeek planning conversation, 2026-08-29 (the pasted conversation head,
transformed into repo form).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers are claimed at kickoff.

**RE-HOMED / CONSUMER (2026-09-17, owner-ruled).** The **coupled-perturbed solver core** this
stage presents as its own is now **Phase 2 Stage 18** (CPHF/CPKS orbital response), with the
nuclear-displacement perturbation it rides on in **Phase 2 Stage 16** and the XC kernel term in
**Phase 2 Stage 17**. An external architecture review found the same machinery planned in three
phases with no owner between them; the owner ruled the *infrastructure* into Phase 2 as stages
(see `docs/phase2/phase2-master-plan.md`'s added-stages block). **This file's text is retained,
not deleted** — the record that it was planned here survives.

| Section below | Status | Owner now |
|---|---|---|
| §2.1 "CPHF Infrastructure & Linear System Assembly" — the `(A + B) X = V` system, the band strategy, the `CphfSolver` class, the diagonal preconditioner | **RE-HOMED** | Phase 2 **Stage 18** |
| §2.3 "CPKS Extension for DFT" — the XC kernel contribution | **consumer** | kernel tier: Phase 2 **Stage 17**; CPKS form: **Stage 18** |
| §2.2 static polarizability, §2.4 dynamic polarizability, §2.5 `ResponseState`, §2.6 input/output, §2.7 integration, §2.8 docs | **stay here** | this stage |

**Why this stage could not have carried the solver alone — two of its own lines say so:**
§2.1 routes the nuclear-displacement perturbation off with "requires integral derivatives —
**Stage 4**", and the phase master's "Deferred beyond Phase 4" lists "Analytic 2e integral
derivatives … prioritized for Phase 5 or later". The stage needed machinery it had deferred
past itself; that is the inversion the re-home fixes.

**Consumers of Phase 2 Stage 18 in this phase:** Stage **4.1** (the TDA/TDDFT core rides the
same A/B operator — §2.1's and §"Cross-Module Consistency"'s own statement, "CPHF and
TDA/TDDFT share the A/B matrices — TDA is the eigenvalue problem on A while CPHF solves the
(A+B) linear system"), Stage **4.2** (this file, the direct overlap) and Stage **4.4**
(excited-state gradients, which need the Z-vector solve).

**Owed, not taken here (naming a collision rather than creating one):** the phase-level
`Consumes:` line in `docs/phase4/phase4-master-plan.md` §Dependencies is the natural home for
the "Stages 4.1/4.2/4.4 consume Phase 2 Stage 18" statement. That file is **live with the
symmetry-staging lane** (Stage 8's own additions, staged the same day), so this lane did not
edit it; the line is owed by whoever lands after that lane.

**Goal:** Implement coupled-perturbed HF/KS equations for static and dynamic response
properties (polarizabilities, nuclear derivatives). This establishes the infrastructure
needed for excited-state gradients (Stage 4) and property response.

**Entry Criteria:**
- Stage 1 complete: response module exists, Davidson solver validated, TDA/TDDFT working.
- scf module provides converged RHF/RKS wavefunctions including MO coefficients and orbital
  energies.
- integrals module exposes AO/MO integral transforms.
- linalg module has working SolveSparseSystem (amgcl) and dense solver seams.

**Exit Criteria:**
- Static polarizabilities for H2, H2O, N2 at HF and DFT levels match pyscf to < 1e-4 a.u.
- Dynamic polarizability α(ω) at imaginary frequencies matches analytical results.
- CPHF solutions validated against finite-field SCF calculations.
- ResponseState interface ready for Stage 4 (excited-state gradients).

---

## Stage 2 Detailed Plan

### 2.1 CPHF Infrastructure & Linear System Assembly

**Objective:** Build the coupled-perturbed Hartree-Fock linear system and solve it for
arbitrary perturbations.

**Tasks:**
- **CPHF Equation Definition:** (A + B) X = V with the singlet A and B matrices from
  Stage 1; perturbation vector V depends on the perturbation (electric field, nuclear
  displacement, ...); unknown X is the perturbed MO coefficients (or perturbed density).
- **Perturbation Types:** electric field (E): V_ia = −⟨φ_i|μ|φ_a⟩ (dipole integrals);
  nuclear displacement (R): requires integral derivatives — Stage 4; magnetic field (B):
  requires GIAO — deferred. Initial implementation: electric field only.
- **Matrix-Free Solver Strategy:** small systems (n_occ × n_vir < 500) — build the full
  (A+B) matrix explicitly, solve with Eigen::PartialPivLU or LDLT; medium (500–5000) —
  iterative solver (CG or GMRES) via SolveSparseSystem (amgcl); large (> 5000) —
  matrix-free with a diagonal or ILU preconditioner.
- **CphfSolver Class:** SolveStatic(V) and SolveDynamic(V, omega); ResponseState carries the
  perturbed density matrix, perturbed MO coefficients, relaxation energy.
- **Diagonal Preconditioner:** D_ia,ia = (ε_a − ε_i); for DFT, add the diagonal XC kernel
  contribution.

**Unit Tests:** H2 (STO-3G) CPHF with dipole perturbation vs finite-field SCF (numerical
  dipole derivative); H2O (STO-3G) same + linearity (response proportional to field
  strength); iterative solver converges to the direct result within 1e-8.

**Outcome:** Working CPHF solver for electric field perturbations at RHF level.
**Validation:** 4–5 unit tests in tests/cphf_test.cpp.

### 2.2 Static Polarizability Implementation

**Objective:** Compute the static polarizability tensor from CPHF solutions.

**Tasks:**
- **Polarizability Formula:** α_xy = −2 Σ_ia X_ia^x ⟨φ_i|μ_y|φ_a⟩ for x, y, z perturbations
  → the full 3×3 tensor.
- **Isotropic Polarizability:** α_iso = (α_xx + α_yy + α_zz) / 3; report tensor and
  isotropic value.
- **Anisotropy:** Δα = sqrt[(α_xx − α_yy)² + (α_yy − α_zz)² + (α_zz − α_xx)² +
  6(α_xy² + α_yz² + α_zx²)] / sqrt(2); report for completeness.
- **Validation Against Finite-Field:** SCF with small finite electric fields
  (±0.001 a.u.) per direction; numerical dipole derivative vs analytical CPHF — agreement
  < 1e-4 for small fields.

**Unit Tests:** H2 (STO-3G) α_zz (bond axis) vs pyscf; H2O (STO-3G) α_xx/α_yy/α_zz vs
  pyscf; N2 (STO-3G) α_iso vs pyscf; H2O finite-field vs analytical within tolerance.

**Outcome:** Static polarizability tensor at RHF level; validated against pyscf and
finite-field.
**Validation:** 4–6 unit tests in tests/polarizability_test.cpp.

### 2.3 CPKS Extension for DFT

**Objective:** Generalize CPHF to CPKS by including XC kernel contributions.

**Tasks:**
- **XC Kernel Integration (from Stage 1.5):** reuse the f_xc evaluation (grid-based
  δ²E_xc/δρ²); add f_xc_ia,jb to both A and B matrices.
- **ALDA:** LDA functionals — local scalar f_xc(r); GGA functionals — gradient terms
  (more complex). Initial implementation: LDA and PBE (GGA) only; hybrids (B3LYP, PBE0)
  later.
- **Fraction of Exact Exchange:** c_x from the functional definition (0 pure, 0.2 B3LYP,
  0.25 PBE0); adds −c_x (ij|ab) to A and B.
- **Grid Efficiency:** cache φ_i(r_g) φ_a(r_g) products on grid points; contract with
  f_xc(r_g) φ_j(r_g) φ_b(r_g) for matrix-vector products; batched operations via Backend
  dispatch.

**Unit Tests:** H2O (LDA/STO-3G) and H2O (PBE/STO-3G) CPKS polarizability vs pyscf;
  CPKS vs CPHF difference reflects the (usually small) XC kernel effect.

**Outcome:** CPKS polarizabilities for pure and hybrid DFT functionals.
**Validation:** 3–4 unit tests in tests/cpks_test.cpp.

### 2.4 Dynamic Polarizability (Frequency-Dependent)

**Objective:** Implement frequency-dependent CPHF/CPKS for dynamic polarizability.

**Tasks:**
- **Dynamic CPHF Equation:** the frequency-dependent form (A + B − ω²(A − B)^{-1}) X(ω) =
  V; imaginary frequencies ω = iω′ give the Hermitian (A + B + ω′²(A − B)^{-1}) X = V —
  easier to solve. **Initial implementation:** imaginary frequencies (needed for
  dispersion coefficients via Casimir-Polder integration); real frequencies later (UV-Vis
  spectra simulation).
- **Dynamic Polarizability at Imaginary Frequencies:** α(iω′) = −2 Σ_ia X_ia(iω′)
  ⟨φ_i|μ|φ_a⟩ on a grid of ω′ (e.g., 0, 0.1, 0.5, 1.0, 2.0 a.u.).
- **C6 Dispersion Coefficients (Bonus):** C6_AB = (3/π) ∫ α_A(iω) α_B(iω) dω; numerical
  integration; compare with known values (H2–H2, H2O–H2O).

**Unit Tests:** H2 (STO-3G) α(iω) at ω=0 matches static; α(iω) → 0 at large ω (correct
  asymptotics); compare with pyscf dynamic polarizability if available.

**Outcome:** Dynamic polarizability at imaginary frequencies; C6 coefficients validated.
**Validation:** 3–4 unit tests in tests/dynamic_polarizability_test.cpp.

### 2.5 ResponseState Interface & Nuclear Gradient Preparation

**Objective:** Design a clean ResponseState interface that carries perturbed densities for
future gradient use.

**Tasks:**
- **ResponseState Type:** perturbed density matrix (AO basis); perturbed MO coefficients;
  perturbation type (ElectricField / NuclearDisplacement); frequency (0 for static);
  relaxed density contributions (shape sketch).
- **Perturbation Vector Abstraction:** ElectricField(direction) and
  NuclearDisplacement(atom, coordinate) factory methods; ToMoBasis(scf).
- **Interface for Stage 4:** ResponseState must carry the relaxed one-particle density
  matrix, the energy-weighted density matrix, and Z-vector solutions for excited states.
- **Nuclear Displacement Preparation (Stretch):** requires ∂S/∂R and ∂F/∂R (the gradients
  module — not yet implemented). **Decision:** defer nuclear displacements to Stage 4;
  focus on the electric field for Stage 2.

**Unit Tests:** ResponseState correctly carries the perturbed density; relaxation
  contributions computed correctly.

**Outcome:** Clean ResponseState interface ready for gradient use in Stage 4.
**Validation:** 2–3 unit tests in tests/response_state_test.cpp.

### 2.6 Input/Output Extension for Response Properties

**Objective:** Add polarizability to the input/output schema.

**Tasks:**
- **TOML Input Schema Extension:** `[response]` method = "tda"/"tddft"/"cphf"/"cpks";
  `[response.polarizability]` compute + frequencies (imaginary frequencies, a.u.).
- **JSON Result Block Extension:** static_polarizability (tensor, isotropic, anisotropy)
  and dynamic_polarizability (frequencies, isotropic_values).
- **Driver Integration:** `[response.polarizability]` triggers the polarizability
  calculation after the ground state; can run standalone or combined with TDA/TDDFT.

**Validation Tests:** parse test; driver test (H2O polarizability from qcx run → JSON
  contains correct values).

**Outcome:** Polarizability calculation accessible from the input file.
**Validation:** 2–3 driver tests.

### 2.7 Integration & Regression Testing

**Objective:** Ensure Stage 2 additions don't break existing functionality.

**Tasks:**
- **Cross-Module Consistency:** SCF unchanged after CPHF; CPHF and TDA/TDDFT share the
  A/B matrices — TDA is the eigenvalue problem on A while CPHF solves the (A+B) linear
  system; verify consistency.
- **Regression Pins:** H2O (STO-3G, RHF) α_xx/α_yy/α_zz and H2O (STO-3G, PBE) α_iso pinned
  against pyscf values.
- **Performance Check:** H2O (cc-pVDZ, ~30 basis functions) CPHF < 1 second; benzene
  (cc-pVDZ, ~100 basis functions) CPHF < 10 seconds.
- **All tests green:** MSVC Debug/Release, ASan, WSL gcc/clang; no regressions.

**Outcome:** Stage 2 fully integrated and validated.
**Validation:** Full ctest suite passes.

### 2.8 Documentation & D-Record

**Objective:** Update architecture and decisions.

**Tasks:**
- **Architecture Update:** §5.5 "CPHF/CPKS implemented; polarizabilities validated"; §14
  with CPHF/CPKS module status.
- **D-Records:** iterative vs direct solver choice for CPHF; imaginary-frequency-first
  decision for dynamic polarizability; XC kernel implementation notes.
- **Doxygen:** document CphfSolver, PerturbationVector, ResponseState.

**Outcome:** Documentation current.
**Validation:** docs CI passes.

---

## Stage 2 Exit Criteria Checklist

- [ ] CPHF solver working for electric field perturbations (4+ tests).
- [ ] Static polarizability tensor matches pyscf for H2, H2O, N2 (4+ tests).
- [ ] CPKS with LDA/PBE matches pyscf (3+ tests).
- [ ] Dynamic polarizability at imaginary frequencies validated (3+ tests).
- [ ] ResponseState interface ready for Stage 4.
- [ ] Input/Output schema extended for polarizability.
- [ ] Full test suite green; no regressions.
- [ ] Architecture and decisions updated.

**Stage 2 Deliverable:** CPHF/CPKS solver for static and dynamic polarizabilities at
RHF/RKS level, validated against pyscf and finite-field calculations.

**Next Step:** Stage 3 — EOM-CC (EE) Foundation.
