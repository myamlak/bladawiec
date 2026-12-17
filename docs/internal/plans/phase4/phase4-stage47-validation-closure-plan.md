# Stage 7 Plan: Validation, Documentation & Phase Closure

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Parent Document:** `docs/phase4/phase4-master-plan.md`
**Duration Estimate:** 3–4 working days
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/Phase 4 Optimization Plan -
DeepSeek.html`, transformed via `tools/extract_deepseek_chat.py`).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers are claimed at kickoff.

Goal: Comprehensive validation against references, complete documentation, and formal
Phase 4 closure. This stage ensures the response module is scientifically reliable and ready
for production use.

**Entry Criteria:**
- Stages 1–6 complete: all response methods working, optimized, and hardened.
- Reference implementations available (pyscf, ORCA if accessible).
- Existing test infrastructure (GoogleTest, CI matrix).
- Documentation framework (Doxygen, architecture.md).

**Exit Criteria:**
- Comprehensive validation suite passing against pyscf/ORCA references.
- Accuracy statistics documented (MAE, max error) for each method.
- Complete documentation (theory manual sections, Doxygen, architecture updates).
- Formal Phase 4 closure report.
- Phase 5 (multireference + F12) kickoff ready.

---

## Stage 7 Detailed Plan

### 7.1 Comprehensive Reference Validation Suite

**Objective:** Build and execute a comprehensive validation suite comparing qcx response
methods against established references.

**Tasks:**
- **Validation Test Set Creation:** molecules — H2, H2O, HF, N2, CO, CH2O, CH4, NH3, C2H4,
  C2H2 (10 molecules); basis sets — STO-3G, cc-pVDZ, cc-pVTZ (where feasible); methods — TDA,
  TDDFT (LDA, PBE, B3LYP), EOM-EE-CCSD; properties — excitation energies, oscillator
  strengths, transition dipoles.
- **Reference Data Generation:** pyscf runs for all test cases; ORCA (if available) for
  independent spot-checks; references stored as JSON/HDF5 in tests/reference_data/ with clear
  provenance (the committed-reference + `QCX_REFERENCE_REGENERATION_CHECK` pattern, D53).
- **Automated Comparison Script:** Python comparison of qcx output vs references; MAE, max
  error, RMS error; report to docs/phase4_validation_report.md.
- **Accuracy Targets:** TDA/TDDFT energies < 1e-5 Eh (tight, STO-3G) and < 1e-4 Eh (cc-pVTZ);
  EOM-EE energies < 1e-5 Eh (STO-3G) and < 1e-4 Eh (cc-pVDZ); oscillator strengths < 1e-3
  (dimensionless); transition dipoles < 1e-4 a.u.
- **Failure Analysis:** identify systematic deviations; document known limitations (e.g., GGA
  kernel approximations); add regression tests for any bugs found.

**Outcome:** Comprehensive validation report with accuracy statistics.
**Validation:** All accuracy targets met or documented exceptions.

### 7.2 Cross-Backend Consistency Validation

**Objective:** Verify CPU and GPU implementations agree within tolerances across all methods.

**Tasks:**
- **Consistency Test Matrix:** backends — MKL, OpenBLAS, Eigen (CPU), CUDA (GPU); methods —
  TDA, TDDFT, CPHF, EOM-EE; molecules — H2O (cc-pVDZ), benzene (cc-pVDZ).
- **Consistency Criteria:** CPU-vs-CPU (different BLAS) < 1e-10 Eh; CPU-vs-GPU (fp64)
  < 1e-6 Eh; CPU-vs-GPU (fp32 certified) < 1e-4 Eh; gradients at the same tolerances.
- **GPU Test Suite (Local):** run GPU tests on the Quadro (consistent with D20/D32); document
  GPU results in the validation report.
- **Automated Checking:** CPU consistency checked in CI; GPU consistency checked locally
  before releases.

**Outcome:** Cross-backend consistency verified and documented.
**Validation:** Consistency report in docs/phase4_backend_consistency.md.

### 7.3 Scientific Validation (Physical Sanity Checks)

**Objective:** Validate that response methods produce physically meaningful results.

**Tasks:**
- **Symmetry Preservation:** excited states of symmetric molecules (H2O, NH3, benzene) carry
  correct symmetry labels; degenerate states (e.g., E states in C3v) are exactly degenerate;
  no symmetry breaking in excited states.
- **Sum Rules:** Thomas-Reiche-Kuhn (TRK) sum rule (Σ_n f_n = N_electrons); C6 dispersion
  coefficients vs literature; static polarizability limit α(ω→0) matches static CPHF.
- **Physical Trends:** excitation energies decrease with basis-set size; excitation energies
  increase with exact-exchange fraction (CT states); oscillator strengths sum approximately
  correctly.
- **Comparison with Experimental Data:** a small curated set of experimental vertical
  excitation energies; qualitative comparison; documented expected errors (TDDFT typically
  0.2–0.5 eV; EOM-CCSD typically 0.1–0.3 eV).
- **Unit Tests:** symmetry preservation for H2O (C2v), NH3 (C3v); TRK sum rule approximately
  satisfied; degenerate states correctly identified.

**Outcome:** Physical sanity checks passed.
**Validation:** 3–5 unit tests in tests/physical_sanity_test.cpp.

### 7.4 Documentation Completion

**Objective:** Complete all documentation for Phase 4.

**Tasks:**
- **Theory Manual Sections:** docs/theory/response_tddft.md (TDA/TDDFT Casida formalism,
  matrix-free Davidson solver, validation methodology); docs/theory/response_cphf.md
  (CPHF/CPKS equations, polarizability theory, Z-vector method); docs/theory/response_eom_cc.md
  (EOM-CC theory — H̄ construction, EE/IP/EA variants, transition properties);
  docs/theory/response_gradients.md (excited-state gradient theory, integral derivatives,
  relaxed density matrices).
- **Doxygen API Documentation:** complete public header documentation; usage examples in
  comments; all classes/functions documented.
- **User Guide Updates:** response examples in docs/user_guide.md — example inputs for TDA,
  TDDFT, EOM-EE; output JSON explanation; troubleshooting guide (convergence issues, memory).
- **Architecture Document Update:** mark the response module complete (remove "future work"
  status); §5.5 updated with final implementation details; §14 (Current State) updated with
  Phase 4 completion; Phase 4 added to the §9 roadmap status.

**Outcome:** Complete documentation set.
**Validation:** docs CI passes; Doxygen builds without warnings.

### 7.5 Benchmark Suite Finalization

**Objective:** Finalize and document benchmarks for Phase 4.

**Tasks:**
- **Benchmark Suite:** benchmarks/response_tda_benchmark.cpp, response_tddft_benchmark.cpp,
  response_eom_ee_benchmark.cpp, response_gradient_benchmark.cpp, response_cphf_benchmark.cpp.
- **Benchmark Documentation:** docs/phase4_benchmarks.md — hardware specifications, scaling
  plots (system size, state count), CPU-vs-GPU comparison, memory usage statistics.
- **CI Integration:** CPU benchmarks in CI (limited iterations, short runs); GPU benchmarks
  local-only (consistent with D20); results archived for regression detection.
- **Performance Baselines:** baseline timings recorded; performance regression thresholds set.

**Outcome:** Complete benchmark suite with documentation.
**Validation:** Benchmarks run successfully; results recorded.

### 7.6 Phase 4 Closure Report

**Objective:** Create the formal closure report for Phase 4.

**Tasks:**
- **Closure Report Content:** achievements (all methods implemented and validated);
  deviations from the original plan; benchmark summary; validation statistics; known
  limitations; lessons learned.
- **D-Records in decisions.md:** all Phase 4 decisions recorded; architectural changes
  documented; technical debt noted.
- **Architecture Document Final Update:** Phase 4 marked closed in the §9 roadmap; module
  statuses updated; Phase 4 metrics recorded.
- **Phase 5 Kickoff Preparation:** Phase 5 dependencies identified; Phase 5 plan outline
  drafted (multireference + F12); clean handoff.

**Outcome:** Phase 4 formally closed; Phase 5 ready to begin.
**Validation:** Closure report reviewed and approved.

### 7.7 Final Integration & Release Preparation

**Objective:** Ensure the codebase is in a clean, releasable state.

**Tasks:**
- **Code Cleanup:** remove debug code and commented-out sections; clang-format consistent;
  clang-tidy clean (warnings-as-errors).
- **Test Suite Final Run:** full ctest on all platforms; ASan clean; test counts documented.
- **Version Tagging:** git tag for Phase 4 completion; version numbers updated if applicable.
- **Release Notes:** Phase 4 feature summary; new capabilities; breaking changes documented.
- **CI Verification:** all CI jobs green; Windows weekly Release job passes; documentation job
  passes.

**Outcome:** Clean, releasable codebase.
**Validation:** All CI jobs green.

### 7.8 Phase 4 Retrospective

**Objective:** Conduct a retrospective to improve future phases.

**Tasks:**
- **Retrospective Document:** what went well; pain points; actionable improvements for
  Phase 5.
- **Process Improvements:** update CLAUDE.md if the workflow changed; update architecture.md
  if design decisions evolved; document effective patterns for reuse.
- **Technical Debt Inventory:** list deferred items (e.g., analytic 2e derivatives, solvent
  effects); prioritize for Phase 5 or later; add to docs/technical_debt.md.

**Outcome:** Retrospective complete; improvements identified.
**Validation:** Retrospective document in docs/phase4_retrospective.md.

---

## Stage 7 Exit Criteria Checklist

- [ ] Comprehensive validation suite passing (10 molecules × 3 basis × 3 methods).
- [ ] Accuracy statistics documented (MAE < 1e-5 Eh for energies).
- [ ] Cross-backend consistency verified and documented.
- [ ] Physical sanity checks passed (symmetry, sum rules).
- [ ] Theory manual sections complete (4 documents).
- [ ] Doxygen API documentation complete.
- [ ] User guide updated with examples.
- [ ] Benchmark suite finalized and documented.
- [ ] Phase 4 closure report created.
- [ ] Architecture document updated.
- [ ] All D-records in decisions.md.
- [ ] Codebase clean; all CI green.
- [ ] Phase 4 retrospective complete.

---

## Phase 4 Final Deliverable Summary

**Phase 4 Completion:** The response module (libqcx-response) is production-ready with
TDA/TDDFT, CPHF/CPKS, EOM-CC, excited-state gradients, and advanced methods — all validated
against established references and optimized for performance.

**Next Phase:** Phase 5 — Multireference + F12 (CASSCF, CASPT2/NEVPT2, R12/F12 methods).
