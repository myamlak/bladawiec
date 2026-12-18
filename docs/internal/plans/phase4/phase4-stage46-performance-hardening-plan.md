# Stage 6 Plan: Performance, Parallelization & Hardening

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Parent Document:** `docs/phase4/phase4-master-plan.md`
**Duration Estimate:** 4–5 working days
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/Phase 4 Optimization Plan -
DeepSeek.html`, transformed via `tools/extract_deepseek_chat.py`).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers are claimed at kickoff.

Goal: Optimize response calculations for production use, implement GPU acceleration, ensure
cross-backend consistency, and harden against edge cases. This stage transforms Phase 4 from
functional to production-ready.

**Entry Criteria:**
- Stages 1–5 complete: TDA/TDDFT, CPHF/CPKS, EOM-CC, gradients, advanced methods all working.
- backend module has CUDA support (D57 from Phase 1).
- linalg module has batched GEMM seam (D38).
- Existing benchmarks from Phase 1 (md-eri, md-fock, ri-j).

**Exit Criteria:**
- Response calculations scale to 100+ states for medium molecules.
- GPU acceleration implemented for dominant contractions.
- CPU/CUDA consistency verified at 1e-6 for TDA/TDDFT energies.
- Restart/checkpoint capability working.
- Clear error messages and diagnostics for convergence issues.
- Performance benchmarks recorded.

---

## Stage 6 Detailed Plan

### 6.1 Profiling & Bottleneck Identification

**Objective:** Identify performance bottlenecks in response calculations to guide optimization.

**Tasks:**
- **Profiling Setup:** use the existing benchmark infrastructure (Google Benchmark); profile
  with Intel VTune (if available) or simple timing instrumentation; identify hot spots in
  TDA/TDDFT, CPHF, EOM-CC matrix-vector products.
- **Benchmark Test Cases:** small — H2O (cc-pVDZ, 24 basis functions, baseline); medium —
  benzene (cc-pVDZ, ~100 basis functions, target); large — porphyrin (cc-pVDZ, ~300 basis
  functions, stress test).
- **Expected Bottlenecks:** MO integral transformation (AO→MO transform is O(N⁵));
  matrix-vector products (O(N⁴) contractions in Davidson iterations); XC kernel evaluation
  (grid-based integration O(N_grid × N_basis²)); memory bandwidth (large intermediate
  tensors).
- **Profiling Results:** document time spent in each component; identify which contractions
  dominate; determine memory usage patterns.

**Outcome:** Profiling data identifying optimization priorities.
**Validation:** Profiling report in docs/phase4_performance.md.

### 6.2 Matrix-Free Optimization

**Objective:** Optimize matrix-vector products and contractions for response calculations.

**Tasks:**
- **Integral Caching Strategy:** cache the RI-transformed integrals (ia|P) and (ij|P); the
  cache fits in memory for ≤ 300 basis functions. Decision: cache if n_basis < 500; recompute
  on-the-fly for larger.
- **Batched Tensor Contractions:** use `linalg::MultiplyBatchedEngineShapes` (from D38) for
  contractions; optimize batch sizes for BLAS efficiency; avoid explicit 4-index arrays — use
  on-the-fly contraction with batching.
- **Davidson Solver Optimization:** incremental orthogonalization (only orthonormalize new
  vectors against the existing subspace); restart strategy with an optimal restart dimension
  (typically 2× n_states); improved diagonal preconditioner (include dominant off-diagonal
  terms).
- **Memory Reduction:** avoid storing full eigenvectors (only converged vectors for transition
  properties); streaming contractions in chunks; allocate scratch space once and reuse across
  iterations.
- **Benchmark Improvements:** benzene (cc-pVDZ, 10 states) 2–5× faster than the Stage 1
  baseline; porphyrin (cc-pVDZ, 5 states) runs within memory limits.

**Outcome:** Optimized matrix-vector products and solver.
**Validation:** Benchmarks show 2–5× speedup for medium molecules.

### 6.3 GPU Acceleration (CUDA)

**Objective:** Move dominant response contractions to GPU via `Backend<CudaTag>` dispatch.

**Tasks:**
- **GPU Kernel Identification:** most beneficial — RI-based contractions
  (ia|P) Σ_jb (jb|P) X_jb; also beneficial — exchange contractions (ij|P) Σ_ab (ab|P) X_jb;
  less beneficial — small matrix operations (diagonal preconditioner, subspace
  diagonalization).
- **CUDA Kernel Implementation:** an RI contraction kernel (shape sketch: V_iaP, X_jb,
  sigma_ia over n_occ/n_vir/n_aux — real code follows D5 naming); cuBLAS for batched GEMM
  where applicable; shared memory for caching integral blocks; fp32 and fp64 variants
  (reuse the D44 certified mixed-precision infrastructure).
- **Backend Dispatch:** ResponseSolver templated on Backend; CPU = OpenMP loops, CUDA =
  kernels + cuBLAS; runtime dispatch via std::variant/std::visit (the D37 pattern).
- **Memory Management:** transfer MO integrals to GPU once (or in chunks); keep the Davidson
  subspace on CPU (small) and transfer vectors as needed; pinned memory for efficient
  transfer.
- **CPU/CUDA Consistency:** TDA energies agree to 1e-6 (fp64) or 1e-4 (fp32 certified);
  verified on H2O and benzene (cc-pVDZ).
- **Benchmarks:** benzene (cc-pVDZ, 10 states) GPU speedup 3–10× vs CPU; recorded on the
  Quadro.

**Outcome:** GPU-accelerated response calculations with verified consistency.
**Validation:** 2–3 GPU tests (local machine, Quadro).

### 6.4 Restart & Checkpointing

**Objective:** Extend the storage module for response state persistence.

**Tasks:**
- **Response Checkpoint Design:** save Davidson subspace vectors (restart), converged
  eigenvectors (transition properties), excitation energies (quick retrieval), and response
  options (validation); HDF5 via the existing infrastructure (D53).
- **SaveResponseCheckpoint / LoadResponseCheckpoint:** a ResponseCheckpoint class with
  `Result<void> Save(...)` / `Result<ResponseState> Load(...)` (shape sketch).
- **Integration with the storage module:** response datasets; reuse the D53 fingerprint
  mechanism to validate consistency. DAG: scf → response → storage (response before storage
  in the DAG — the actual position is claimed via tools/check_dag.py when the module lands).
- **Restart Flow:** `qcx run input.toml --restart response.h5`; load the subspace and continue
  Davidson iterations; if already converged, load results directly.
- **Unit Tests:** save/load round-trip bit-identical; restart from partial convergence
  continues correctly; corrupt checkpoint returns kIOError (never silent).

**Outcome:** Response checkpoint/restart working.
**Validation:** 3–4 unit tests in tests/response_checkpoint_test.cpp.

### 6.5 Error Handling & Diagnostics

**Objective:** Add robust error handling and convergence diagnostics.

**Tasks:**
- **Convergence Diagnostics:** per-state residual norms during Davidson iterations; subspace
  size warnings; near-degeneracy warnings; stagnation detection.
- **Error Codes:** kResponseConvergenceFailure, kResponseInvalidState, kResponseMemoryError
  added to the ErrorCode enum (the actual names follow D5 at implementation).
- **Warning System:** spdlog warnings via qcx/logging.hpp; warnings included in the JSON
  result block (`"warnings": [...]`).
- **Edge Case Handling:** degenerate states reorthogonalized with correct degeneracy;
  negative excitation energies flagged as instability; oscillator-strength sum-rule sanity
  checks; non-converged SCF returns an error before any response calculation.

**Outcome:** Robust error handling and diagnostics.
**Validation:** 4–5 unit tests in tests/response_error_handling_test.cpp.

### 6.6 Input/Output Schema Refinement

**Objective:** Refine the input/output schema for production use.

**Tasks:**
- **TOML Input Schema Additions:** `[response]` (method, n_states), `[response.solver]`
  (max_iterations, convergence, max_subspace, restart), `[response.backend]`
  (device = auto/cpu/cuda, precision = fp64/fp32-certified), `[response.checkpoint]`
  (save, file).
- **JSON Result Block Additions:** excitation_energies, oscillator_strengths, convergence
  (iterations, residual_norms, converged), timings (davidson, integral_transform, xc_kernel),
  warnings.
- **Validation Tests:** parse test (new options parsed correctly); driver test (convergence
  info in output).

**Outcome:** Production-ready input/output schema.
**Validation:** 2–3 driver tests.

### 6.7 Performance Regression Suite

**Objective:** Create performance regression tests to prevent future slowdowns.

**Tasks:**
- **Benchmark Suite:** benchmarks/response_tda_benchmark.cpp, response_tddft_benchmark.cpp,
  response_eom_ee_benchmark.cpp, response_gradient_benchmark.cpp.
- **Benchmark Cases:** fixed size — H2O (cc-pVDZ), 5 states (quick); scaling — benzene,
  naphthalene, anthracene (cc-pVDZ); state count — 1, 5, 10, 20, 50 states.
- **Performance Thresholds:** define acceptable targets (e.g., benzene 10 states < 30 s);
  recorded in CI (if GPU available) or local benchmarks.
- **CI Integration:** CPU benchmarks in CI (limited iterations); GPU benchmarks local-only
  (consistent with D9/D20).

**Outcome:** Performance regression suite established.
**Validation:** Benchmarks run successfully; results recorded.

### 6.8 Integration & Regression Testing

**Objective:** Ensure Stage 6 optimizations don't break correctness.

**Tasks:**
- **Cross-Backend Consistency:** CPU (MKL, OpenBLAS, Eigen) results identical to 1e-10;
  GPU (CUDA) matches CPU to 1e-6 (fp64); all existing tests still pass.
- **Full Test Suite:** all Stage 1–5 tests pass (no regression from optimization); ASan clean;
  thread safety verified (OpenMP + CUDA).
- **Stress Tests:** large molecule (porphyrin, cc-pVDZ) runs to completion; many states (50+)
  without instability; restart from an interrupted calculation works correctly.

**Outcome:** Optimized code passes all correctness tests.
**Validation:** Full ctest suite green.

### 6.9 Documentation & D-Record

**Objective:** Update architecture and decisions.

**Tasks:**
- **Architecture Update:** architecture.md §6 (Parallelization) — "Response methods
  GPU-accelerated"; §14 updated with performance characteristics; checkpoint/restart
  documented.
- **D-Records:** GPU acceleration decisions (which kernels, fp32 vs fp64); performance
  optimization strategies; remaining bottlenecks noted for future work.
- **Performance Report:** docs/phase4_performance.md with benchmarks, scaling behavior, and
  Phase 7 optimization opportunities.

**Outcome:** Documentation current; performance documented.
**Validation:** docs CI passes.

---

## Stage 6 Exit Criteria Checklist

- [ ] Profiling complete; bottlenecks identified.
- [ ] Matrix-vector products optimized (2–5× speedup).
- [ ] GPU acceleration working for dominant contractions.
- [ ] CPU/CUDA consistency verified (1e-6).
- [ ] Checkpoint/restart working (3+ tests).
- [ ] Error handling and diagnostics robust (4+ tests).
- [ ] Input/Output schema refined for production.
- [ ] Performance regression suite established.
- [ ] Full test suite green; no regressions.
- [ ] Architecture and decisions updated.

**Stage 6 Deliverable:** Production-ready response calculations with GPU acceleration,
checkpoint/restart, robust error handling, and documented performance.

**Next Step:** Stage 7 — Validation, Documentation & Phase Closure.
