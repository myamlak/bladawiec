# Stage 4 Plan (Phase 4): Excited-State Gradients

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Parent Document:** `docs/phase4/phase4-master-plan.md`
**Duration Estimate:** 4–6 working days
**Source:** DeepSeek planning conversation, 2026-08-29 (the pasted conversation head,
transformed into repo form).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers are claimed at kickoff. Overlap note: the Phase 3 plan's
Stage 3.5 (analytic gradients HF/DFT/MP2) and this stage share the CPHF solver and the
integral-derivative infrastructure — coordinate the D-slot allocation between the phases
at kickoff.

**Goal:** Implement analytic gradients for TDA/TDDFT excited states, enabling geometry
optimization and nonadiabatic dynamics of excited states. This requires the Z-vector method
and integral derivatives.

**Entry Criteria:**
- Stage 1 complete: TDA/TDDFT excited states available with eigenvectors.
- Stage 2 complete: CPHF/CPKS infrastructure working, ResponseState interface defined.
- integrals module provides AO integrals; integral derivatives need to be added (a
  gradients module may be created, or integrals extended).

**Exit Criteria:**
- Analytic TDA/TDDFT gradients for H2O, CH2O match numerical gradients to < 5e-4 Eh/a0.
- Z-vector method validated against finite-field response.
- Relaxed one-particle density matrix computed correctly.
- Gradient available from `qcx run` via the `[response.gradient]` block.
- Foundation laid for future ground-state gradients (Phase 6).

---

## Stage 4 Detailed Plan

### 4.1 Integral Derivatives Infrastructure

**Objective:** Implement nuclear derivative integrals (overlap, kinetic, nuclear
attraction, electron repulsion) needed for gradients.

**Tasks:**
- **Derivative Integral Types:** overlap ∂S_μν/∂R_A; kinetic ∂T_μν/∂R_A; nuclear
  attraction ∂V_μν/∂R_A; two-electron ∂(μν|λσ)/∂R_A (most expensive); RI derivatives
  ∂(μν|P)/∂R_A (for RI-based methods).
- **Implementation Strategy:** Option A (analytic) via Gaussian recurrence relations —
  required for production, significant effort for two-electron derivatives; Option B
  (semi-numerical) finite-difference of integrals — simple, limited accuracy, good for
  initial validation. **Decision:** Option A (analytic) for 1e integrals (simpler);
  Option B (semi-numerical) for 2e integrals initially, upgraded to analytic later.
- **Integral Derivative Classes:** an IntegralDerivatives class exposing overlap/kinetic/
  nuclear derivatives per (atom, coord) and RI derivatives (shape sketch).
- **Analytic 1e Derivatives:** via modified McMurchie-Davidson recurrence relations
  (derivatives of the Gaussian recurrences); validated against finite-difference.
- **Semi-numerical 2e Derivatives (Initial):** central difference with h = 0.001 a0,
  6·N_atoms integral evaluations per gradient; acceptable for small molecules; replaced by
  analytic later.

**Unit Tests:** H2 (STO-3G) overlap derivative vs finite-difference; H2O (STO-3G) kinetic
  and nuclear derivatives vs finite-difference; RI derivative vs finite-difference.

**Outcome:** Integral derivative infrastructure working for 1e analytically, 2e
semi-numerically.
**Validation:** 4–5 unit tests in tests/integral_derivatives_test.cpp.

### 4.2 Z-Vector Method for Excited States

**Objective:** Solve the Z-vector equation to obtain the relaxed one-particle density
matrix for excited states.

**Tasks:**
- **Z-Vector Equation:** for a TDA excited state with eigenvector X_ia: (A + B) Z = R,
  where R contains the derivative of the excitation energy with respect to MO rotations
  (built from X, the MO integrals, and the XC kernel).
- **R Vector Construction:** for TDA (RHF): R_ia = 2 Σ_jb X_jb [2(ia|jb) − c_x (ij|ab)] +
  f_xc contributions; for TDDFT: includes B matrix contributions.
- **Z-Vector Solver:** reuse CphfSolver from Stage 2.1 (same (A+B) structure); iterative
  or direct solve; typically converges in few iterations.
- **Relaxed Density Matrix:** unrelaxed part P_unrelaxed = X X†; relaxed part from the
  Z-vector; total relaxed density P_total = P_ground + P_unrelaxed + P_relaxed; stored in
  ResponseState (Stage 2.5) for gradient assembly.
- **Lagrangian Formulation (Alternative):** excited-state Lagrangian L = ω + Σ Z_ia
  (A+B)_ia,jb X_jb − ...; derivatives give the gradient directly; use if time permits.

**Unit Tests:** H2 (STO-3G) Z-vector solves; relaxed density symmetric and traceless;
  H2O (STO-3G) relaxed density gives the correct excited-state dipole moment; relaxed vs
  unrelaxed density difference reflects orbital relaxation.

**Outcome:** Z-vector solver producing the relaxed excited-state density.
**Validation:** 3–4 unit tests in tests/zvector_test.cpp.

### 4.3 Excited-State Gradient Assembly

**Objective:** Combine integral derivatives and the relaxed density to compute the
excitation energy gradient.

**Tasks:**
- **Gradient Formula:** ∂ω/∂R = Σ_μν P_relaxed ∂h_μν/∂R + Σ_μνλσ Γ_relaxed
  ∂(μν|λσ)/∂R + ∂V_nn/∂R (RI form: contract Γ_relaxed with ∂(μν|P)/∂R).
- **Relaxed Two-Particle Density Matrix:** from the excited-state eigenvector and the
  Z-vector: Γ_relaxed = X X† + Z X† + X Z† + ...; built in the AO basis from MO quantities.
- **Nuclear-Nuclear Repulsion Derivative:** analytic formula ∂V_nn/∂R_A = Z_A Σ_B Z_B
  (R_A − R_B)/|R_A − R_B|³.
- **Gradient Assembly:** an ExcitedStateGradient class returning the 3×N_atoms gradient
  matrix.
- **Numerical Gradient Comparison:** central-difference TDA at displaced geometries;
  analytic vs numerical agreement < 5e-4 Eh/a0.

**Unit Tests:** H2O (STO-3G, TDA) and CH2O (STO-3G, TDA) analytic vs numerical
  (h = 0.001); translational invariance Σ_A ∂ω/∂R_A = 0; rotational invariance
  Σ_A R_A × ∂ω/∂R_A = 0.

**Outcome:** Analytic TDA gradient matching numerical results.
**Validation:** 3–5 unit tests in tests/excited_state_gradient_test.cpp.

### 4.4 TDDFT Gradient Extension

**Objective:** Extend the gradient implementation from TDA to full TDDFT.

**Tasks:**
- **TDDFT Relaxed Density:** full TDDFT requires both X and Y vectors (Casida equation);
  P_relaxed = (X+Y)(X+Y)† + (X−Y)(X−Y)† + Z contributions — more complex than TDA,
  includes B matrix contributions.
- **XC Kernel Derivative Contributions:** the gradient includes ∂f_xc/∂R terms (nuclear
  derivative of the Becke weights). **Initial implementation:** ignore XC kernel
  derivatives (approximate); validate against numerical. **Refinement:** add them if
  errors exceed 1e-3 Eh/a0.
- **Hybrid Functional Gradients:** exact exchange derivative contributions scaled by c_x.

**Unit Tests:** H2O (PBE/STO-3G, TDDFT) analytic vs numerical gradient; TDA vs TDDFT
  gradients similar for well-separated states.

**Outcome:** TDDFT gradients working for pure and hybrid functionals.
**Validation:** 2–3 unit tests in tests/tddft_gradient_test.cpp.

### 4.5 Geometry Optimization Integration (Basic)

**Objective:** Enable basic geometry optimization of excited states using the computed
gradients.

**Tasks:**
- **Gradient Output:** gradient added to the JSON result block; human-readable printout.
- **Steepest Descent (Simple):** R_new = R_old − α · gradient with a line search or fixed
  step — not for production, just to demonstrate gradient usability.
- **Interface for Phase 6:** a GradientResult type the Phase 6 optimizer will consume;
  gradient calculation independent of the optimization algorithm.
- **Validation:** 1–2 steepest descent steps reduce the gradient norm; energy decreases
  along the gradient direction.

**Unit Tests:** 1–2 tests verifying the gradient direction reduces the energy.

**Outcome:** Basic geometry optimization capability for excited states.
**Validation:** Gradient descent reduces the energy for test cases.

### 4.6 Input/Output Integration

**Objective:** Add gradient calculation to the input/output schema.

**Tasks:**
- **TOML Input Schema:** `[response]` method + n_states; `[response.gradient]` compute +
  state (which excited state, 1 = first excited).
- **JSON Result Block:** excitation_energies + `"gradient": { state, gradient per atom }`.
- **Driver Flow:** `qcx run input.toml` with `[response.gradient]`: SCF → TDA/TDDFT →
  Z-vector → gradient → JSON.

**Validation Tests:** parse test; driver test (H2O TDA gradient from qcx run).

**Outcome:** Gradients accessible from the input file.
**Validation:** 2–3 driver tests.

### 4.7 Performance Optimization

**Objective:** Ensure gradient calculations are reasonably efficient.

**Tasks:**
- **Integral Derivative Efficiency:** semi-numerical 2e derivatives are expensive
  (6·N_atoms evaluations) — cache AO integrals at the reference geometry, reuse where
  possible, parallelize over atoms/coordinates (independent displacements).
- **Z-Vector Efficiency:** reuses CPHF infrastructure; typically converges in < 10
  iterations.
- **Gradient Assembly:** contract the relaxed density with derivative integrals via
  batched GEMM.
- **Benchmarks:** H2O (cc-pVDZ, TDA) gradient < 30 seconds; CH2O (cc-pVDZ, TDA) gradient
  < 2 minutes.

**Outcome:** Acceptable gradient performance.
**Validation:** Benchmarks recorded.

### 4.8 Integration & Regression Testing

**Objective:** Ensure Stage 4 additions don't break existing functionality.

**Tasks:**
- **Cross-Module Consistency:** gradients use SCF, integrals, response — verify all still
  work; excitation energies unchanged after gradient calculation.
- **Regression Pins:** H2O (STO-3G, TDA) first excited state gradient norm; CH2O
  (STO-3G, TDA) gradient matches numerical within tolerance.
- **All Tests Green:** MSVC Debug/Release, ASan, WSL gcc/clang; no regressions.

**Outcome:** Stage 4 fully integrated.
**Validation:** Full ctest suite passes.

### 4.9 Documentation & D-Record

**Objective:** Update architecture and decisions.

**Tasks:**
- **Architecture Update:** §5.7 "Excited-state gradients (TDA/TDDFT) implemented"; §14
  with the gradient module status; the Z-vector method and the integral derivative
  approach documented.
- **D-Records:** semi-numerical 2e derivatives initially (upgrade to analytic later);
  Z-vector solver reuse of CPHF infrastructure; XC kernel derivative approximation (if
  used).
- **Doxygen:** document ExcitedStateGradient, ZVectorSolver, IntegralDerivatives.

**Outcome:** Documentation current.
**Validation:** docs CI passes.

---

## Stage 4 Exit Criteria Checklist

- [ ] Integral derivatives working (1e analytic, 2e semi-numerical).
- [ ] Z-vector solver produces the relaxed density (3+ tests).
- [ ] TDA gradient matches numerical (3+ tests).
- [ ] TDDFT gradient matches numerical (2+ tests).
- [ ] Gradient available from `qcx run`.
- [ ] Translational and rotational invariance verified.
- [ ] Full test suite green; no regressions.
- [ ] Architecture and decisions updated.

**Stage 4 Deliverable:** Analytic TDA/TDDFT excited-state gradients validated against
numerical differentiation, accessible from the input file.

**Next Step:** Stage 5 — Dressed TDDFT & Advanced Response.
