# Stage 3.1 Plan: Correlation Infrastructure & Accuracy Framework

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Parent Document:** `docs/phase3/phase3-master-plan.md`
**Milestone:** M3.1 — Correlation module skeleton with accuracy mapping, RI tensor plumbing,
and validation harness
**Duration:** 2–3 weeks
**Decisions Expected:** D-number series claimed at kickoff (source labels were placeholders)
**Source:** DeepSeek planning conversation, 2026-08-29 (agent-drafted Phase 3 plans; the
pasted Stage 3.1 text, transformed into repo form).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers in the source were placeholders; the executing lane claims
the next free D-slot at kickoff.

---

## 1. Stage Objective

Establish the `correlation/` module as a real library in the qcx DAG with all foundational
infrastructure needed by subsequent Phase 3 stages. This stage delivers no physics — it
delivers the substrate upon which RI-MP2, Laplace-MP2, CCSD, and gradients are built.

**Exit Criteria:** A developer can write `#include <qcx/correlation/ri_integral_provider.hpp>`,
obtain MO-transformed RI integrals through the provider seam, validate them against reference
data, and know that the accuracy preset they selected controls every threshold downstream.

---

## 2. Scope

### 2.1 In Scope
- `correlation/` module creation with correct DAG positioning
- `CorrelationAccuracy` struct and preset mapping
- `RiIntegralProvider` API design and CPU implementation
- Rank-4 `Tensor` validation with `SymmetryPolicy × SparsityPolicy`
- `CorrelationValidationHarness` for reference checking
- Test infrastructure for correlation methods
- CUDA backend stub for RI integral provider (compile-only, no kernels yet)

### 2.2 Out of Scope
- Any actual MP2/CC energy code
- Laplace quadrature implementation (Stage 3.3)
- Localization algorithms (Stage 3.3)
- Gradient machinery (Stage 3.5)
- Storage caching optimization (Stage 3.4 hardens this)

---

## 3. Dependencies

### 3.1 Upstream (must be complete)
- `integrals` module: `BuildRiTensor`, `BuildAuxMetric` (D41)
- `linalg` module: `DenseMultiply`, Cholesky decomposition (D29)
- `symmetry` module: `SymmetryPolicy` types (D26/D27)
- `memory` module: `Tensor` with `SparsityPolicy` slot (D22), `SparsityPattern` (D31)
- `scf` module: `RhfResult`/`UhfResult` with densities/coefficients (D36, D52)
- `io` module: accuracy preset parsing (D51)
- `storage` module: HDF5 I/O for tensors (D53)

### 3.2 Downstream (consumes this stage)
- Stage 3.2: RI-MP2 energy — uses `RiIntegralProvider`, `CorrelationAccuracy`
- Stage 3.3: Laplace-MP2 — uses rank-4 `Tensor` with sparsity
- Stage 3.4: SOS-MP2 — uses validation harness
- Stage 3.5: Gradients — uses CPHF solver foundations
- Stage 3.6: CCSD — uses all infrastructure

---

## 4. Work Breakdown

### 4.1 Task 3.1.1: Module Skeleton and DAG Integration

**Owner:** Core developer
**Estimated time:** 1 day
**Priority:** Blocking

**Steps:**

1. Create directory structure:

```
correlation/
├── CMakeLists.txt
├── include/qcx/correlation/
│   ├── ri_integral_provider.hpp
│   ├── correlation_accuracy.hpp
│   ├── validation/
│   │   └── reference_harness.hpp
│   ├── local/
│   │   ├── localization.hpp (stub)
│   │   ├── domain_builder.hpp (stub)
│   │   └── pair_list.hpp (stub)
│   ├── mp2/
│   │   ├── ri_mp2.hpp (stub)
│   │   ├── laplace_mp2.hpp (stub)
│   │   └── sos_mp2.hpp (stub)
│   └── cc/
│       ├── ccsd.hpp (stub)
│       └── ccsd_t.hpp (stub)
├── src/
│   ├── ri_integral_provider.cpp
│   ├── correlation_accuracy.cpp
│   └── validation/
│       └── reference_harness.cpp
└── tests/
    ├── CMakeLists.txt
    ├── test_ri_integral_provider.cpp
    ├── test_correlation_accuracy.cpp
    ├── test_rank4_tensor.cpp
    └── test_validation_harness.cpp
```

2. CMakeLists.txt (shape sketch — PCH and naming per CLAUDE.md/D25):

```cmake
add_library(qcx-corr STATIC
    src/ri_integral_provider.cpp
    src/correlation_accuracy.cpp
    src/validation/reference_harness.cpp
)

target_link_libraries(qcx-corr
    PUBLIC qcx-integrals
    PUBLIC qcx-scf
    PUBLIC qcx-linalg
    PUBLIC qcx-symmetry
    PUBLIC qcx-storage
)
```

3. Update `tools/check_dag.py`: add correlation to the module list; define edges
   integrals → correlation, scf → correlation, linalg → correlation, symmetry → correlation,
   storage → correlation. The module sits after `scf` (the DAG order is
   `core → backend → memory → linalg → molecule → symmetry → basisset → grid → integrals →
   scf → correlation → ...` — claim the exact position per the enforced ORDER list).

4. Update root CMakeLists.txt: `add_subdirectory(correlation)`.

**Validation:**
- `cmake --build build` succeeds
- `tools/check_dag.py` passes
- All stub headers compile (create a test that includes each)

### 4.2 Task 3.1.2: CorrelationAccuracy Struct and Preset Mapping

**Owner:** Core developer + architecture reviewer
**Estimated time:** 2 days
**Priority:** Blocking
**Decision:** recorded at kickoff

**Design:**

```cpp
// include/qcx/correlation/correlation_accuracy.hpp

#pragma once

#include <qcx/io/accuracy_preset.hpp>  // existing kLoose/kNormal/kTight

namespace qcx::correlation {

enum class AuxBasisFamily {
    Auto,           // matched-family auto-selection (D61)
    Def2,           // def2/J, def2/JK
    Cc,             // cc-pVXZ-RIFIT
    Explicit        // user-specified in input
};

struct CorrelationAccuracy {
    // RI auxiliary quality
    AuxBasisFamily riFamily;

    // Laplace quadrature
    int laplacePoints;
    double laplaceErrorTolerance;

    // Local correlation
    double domainIvoThreshold;
    double pairListCutoff;
    double pairEnergyThreshold;

    // MP2 convergence
    double mp2EnergyTolerance;
    double mp2DensityTolerance;

    // CCSD convergence
    double ccEnergyTolerance;
    double ccAmplitudeTolerance;
    int ccMaxIterations;

    // Factory method
    static CorrelationAccuracy FromPreset(AccuracyPreset preset);

    // Serialization (for io module)
    static Result<CorrelationAccuracy> FromToml(const toml::table& table);
    toml::table ToToml() const;
};

} // namespace qcx::correlation
```

Preset values:

| Parameter | kLoose | kNormal | kTight |
|---|---|---|---|
| riFamily | Auto | Auto | Auto |
| laplacePoints | 5 | 7 | 10 |
| laplaceErrorTolerance | 1e-4 | 1e-6 | 1e-8 |
| domainIvoThreshold | 1e-3 | 1e-4 | 1e-5 |
| pairListCutoff | 1e-4 | 1e-5 | 1e-6 |
| pairEnergyThreshold | 1e-6 | 1e-7 | 1e-8 |
| mp2EnergyTolerance | 1e-6 | 1e-7 | 1e-8 |
| mp2DensityTolerance | 1e-5 | 1e-6 | 1e-7 |
| ccEnergyTolerance | 1e-6 | 1e-7 | 1e-8 |
| ccAmplitudeTolerance | 1e-5 | 1e-6 | 1e-7 |
| ccMaxIterations | 50 | 100 | 200 |

Justification (record as the kickoff decision):
- Laplace points: 5/7/10 is standard in literature (Almlöf-Häser minimax tables); 5 points
  gives ~1e-4 accuracy in 1/Δ reconstruction, 7 points ~1e-6, 10 points ~1e-8.
- Domain thresholds: 1e-3 PAO threshold captures ~99% correlation; 1e-5 captures ~99.9%.
- Pair cutoffs: 1e-5 is standard for MP2 local correlation.
- CC tolerances: 1e-7 energy / 1e-6 amplitudes is standard for CCSD convergence.

Implementation notes:
- `FromPreset` is a pure function (no I/O, no allocation beyond the struct).
- `FromToml` validates all values; negative thresholds are kInvalidArgument.
- `ToToml` produces the exact same table structure as `FromToml` expects (round-trip).

**Tests:**
- FromPreset(kLoose) produces exactly the values in the table above
- FromPreset(kNormal) produces exactly the values in the table above
- FromPreset(kTight) produces exactly the values in the table above
- ToToml → FromToml round-trip preserves all fields
- FromToml rejects negative thresholds with kInvalidArgument
- FromToml rejects unknown riFamily strings

### 4.3 Task 3.1.3: RiIntegralProvider API Design and CPU Implementation

**Owner:** Core developer
**Estimated time:** 4–5 days
**Priority:** Blocking
**Decision:** recorded at kickoff

Interface (include/qcx/correlation/ri_integral_provider.hpp):

```cpp
#pragma once

#include <qcx/error.hpp>
#include <qcx/memory/tensor.hpp>
#include <qcx/molecule/molecule.hpp>
#include <qcx/basisset/basis_set.hpp>
#include <qcx/integrals/ri_tensor.hpp>
#include <qcx/scf/scf_result.hpp>

namespace qcx::correlation {

template <typename Backend>
class RiIntegralProvider {
public:
    struct Config {
        CorrelationAccuracy accuracy;
        bool useDiskCache = false;
        std::string cachePath;  // required if useDiskCache
    };

    // Construction
    static Result<RiIntegralProvider> Create(
        const Molecule& molecule,
        const BasisSet& orbitalBasis,
        const Config& config,
        ExecutionContext& ctx
    );

    // 3-center AO integrals (mu nu | P)
    Result<Tensor<double, 3, Backend, NoSymmetry, Dense>>
    GetThreeCenterIntegrals() const;

    // 2-center metric (P|Q) — returns Cholesky factor L where (P|Q)^{-1} = L^{-T} L^{-1}
    Result<Tensor<double, 2, Backend, NoSymmetry, Dense>>
    GetMetricCholesky() const;

    // Orthonormalized 3-center: B_{mu,nu}^P = (mu nu | Q) L^{-1}_{QP}
    Result<Tensor<double, 3, Backend, NoSymmetry, Dense>>
    GetOrthonormalThreeCenter() const;

    // MO-transformed: B_{ia}^P = C_{mu,i} C_{nu,a} B_{mu,nu}^P
    Result<Tensor<double, 3, Backend, NoSymmetry, Dense>>
    GetMoTransformedIntegrals(
        const Tensor<double, 2, Backend>& cOcc,
        const Tensor<double, 2, Backend>& cVirt
    ) const;

    // Convenience: directly from SCF result
    Result<Tensor<double, 3, Backend, NoSymmetry, Dense>>
    GetMoTransformedIntegrals(const scf::RhfResult& scfResult) const;

    // Metadata
    const BasisSet& GetAuxBasis() const;
    int GetNumAuxFunctions() const;
    CorrelationAccuracy GetAccuracy() const;

private:
    // ... cached tensors
    mutable std::optional<Tensor<double, 3, Backend, NoSymmetry, Dense>> cachedThreeCenter_;
    mutable std::optional<Tensor<double, 2, Backend, NoSymmetry, Dense>> cachedMetric_;
};
```

Implementation notes (CPU specialization):
- **Auxiliary basis selection — in Create:** if `config_.accuracy.riFamily ==
  AuxBasisFamily::Auto`, call the D61 family matching (`SelectAuxBasis(orbitalBasis, "RIFIT")`);
  if no match, try "JKFIT" with a logged warning; if still no match, return kInvalidArgument.
- **Three-center integral computation:** call `integrals::BuildRiTensor(...)` (D41); cache in
  `cachedThreeCenter_`.
- **Metric Cholesky:** call `integrals::BuildAuxMetric(...)` (D41); compute
  `L = Cholesky(M)` via the linalg Cholesky; return L (caller applies L^{-1} as needed).
- **Orthonormal three-center:** `B_{mu,nu}^P = B_{mu,nu}^Q L^{-1}_{QP}` — a batched
  triangular solve (add a `linalg` triangular-solve primitive if absent).
- **MO transformation:** two-step BLAS-3 contraction (first over μ, then over ν) via
  `linalg::DenseMultiply`; never materialize the full 4-index tensor.
- **Error handling:** all methods return `Result<T>`; no exceptions. `Create` validates finite
  coordinates and basis/molecule compatibility. Cholesky failure (non-positive-definite
  metric) returns kInvalidArgument with a diagnostic (the D47 floored metric is the guard).
- **CUDA specialization:** dispatch through the Backend tag; CPU implementation used for now.

**Tests:**
- Create provider for H2O/cc-pVDZ, verify aux basis family is cc-pVDZ-RIFIT
- GetThreeCenterIntegrals matches direct BuildRiTensor output (1e-12)
- GetMetricCholesky reconstructs (P|Q) via L·L^T (1e-12)
- GetOrthonormalThreeCenter satisfies Σ_P B_{μν}^P B_{λσ}^P ≈ (μν|λσ) (RI error documented)
- GetMoTransformedIntegrals matches direct AO→MO transformation (1e-10)
- Create with incompatible basis returns kInvalidArgument
- Create with no matching aux basis returns kInvalidArgument
- Cholesky of near-singular metric returns error (not crash)

### 4.4 Task 3.1.4: Rank-4 Tensor Validation with Symmetry/Sparsity

**Owner:** Memory module developer + correlation developer
**Estimated time:** 3–4 days (see the kickoff note below — the gate's scope grew; size
beyond this estimate)
**Priority:** Blocking (gate for Stage 3.3)
**Decision:** recorded at kickoff

**Kickoff note (added 2026-08-30, scaling-audit fixes P-H, D103 — A811 §(e)1, finding 9):**
the gate as written ("contraction ... without materializing redundant blocks") cannot
pass on the landed Tensor — `tensor.hpp:44-60` allocates dense always, and
`SparsityPatternBacked` is a mask, not storage. The gate therefore includes an
**additive block-backed storage variant** (a block list of dense sub-tensors that the
contraction iterates, never a dense allocation) as a required deliverable, not a test
only; the `SymmetryPolicy × SparsityPolicy` policy tags survive unchanged. The estimate
above predates this scope (block-backed storage + the D2h-blocked contraction +
pair-sparse storage + HDF5 round-trip) — the executing lane sizes it at kickoff; the
block-backed variant is also the Stage 3.4 blocking and the (ia|jb)/(OV)² streaming
home (A811 §(a) findings 1, A811 §(e)1).

**Objective:** Prove that `Tensor<double, 4, Backend, SymmetryPolicy, SparsityPolicy>`
correctly handles symmetry-unique block storage and sparsity patterns for MP2-shaped data.

**Test design:**
- Create a synthetic MP2 test case: H2O in D2h symmetry (C2v is the actual symmetry, but D2h
  is the Abelian supergroup for classification); generate random (ia|jb) amplitudes with
  correct 8-fold permutational symmetry (real orbitals, closed-shell):
  `t_ij^ab = t_ji^ba = t_ij^ba = t_ji^ab`.
- Store as rank-4 Tensor with SymmetryPolicy = D2hSubgroup.

**Verify:**
- Symmetry-unique block count matches group-theoretic prediction (D2h: 8 irreducible
  representations; block (Γ_i, Γ_j, Γ_a, Γ_b) non-zero only if Γ_i ⊗ Γ_j ⊗ Γ_a ⊗ Γ_b ⊃ A_g).
- Sparsity pattern correctly masks zero blocks.
- Contraction with a rank-2 tensor produces the correct result without materializing
  redundant blocks.
- Serialization through HDF5 preserves sparsity structure.
- Cross-backend (CPU vs CUDA) produces identical results.

**Implementation steps:** test helpers `GenerateSyntheticAmplitudes` (symmetric) and
`GenerateDenseAmplitudes` (full reference); then:
- Test 1: symmetry-unique block count matches prediction
- Test 2: symmetry-blocked contraction matches dense contraction
- Test 3: SparsityPolicy = PairListSparse with a synthetic pair list matches dense with
  masked pairs
- Test 4: HDF5 round-trip preserves block structure and values
- Test 5: CUDA (if available) produces identical results

**Deliverable:** `tests/test_rank4_tensor.cpp` with 7+ passing tests; any Tensor bugs found
are fixed in the memory module (with their own regression tests).

### 4.5 Task 3.1.5: CorrelationValidationHarness

**Owner:** Validation developer
**Estimated time:** 2 days
**Priority:** Important (not blocking)
**Decision:** recorded at kickoff

Interface (`include/qcx/correlation/validation/reference_harness.hpp`):

```cpp
#pragma once

#include <qcx/error.hpp>
#include <qcx/memory/tensor.hpp>

namespace qcx::correlation::validation {

struct CorrelationReference {
    std::string methodName;
    std::string basisName;
    std::string geometryName;
    double energyReference;
    double energyTolerance;
    std::string referenceSource;   // "pyscf", "niedoida", "manual"
    std::string referenceVersion;  // e.g., "2.14.0"
    std::string commitHash;        // git hash of reference generation
    std::string notes;             // optional
};

class CorrelationValidationHarness {
public:
    // Validate a single energy against reference
    static Result<void> ValidateEnergy(
        const CorrelationReference& ref,
        double computedEnergy
    );

    // Validate gradient (element-wise)
    static Result<void> ValidateGradient(
        const CorrelationReference& ref,
        const Tensor<double, 2, CpuTag, NoSymmetry, Dense>& computedGradient
    );

    // Load references from a TOML file
    static Result<std::vector<CorrelationReference>> LoadReferences(
        const std::string& tomlPath
    );

    // Generate reference TOML from a directory of pyscf/niedoida outputs
    static Result<void> GenerateReferenceToml(
        const std::string& referenceOutputDir,
        const std::string& outputTomlPath
    );
};

} // namespace qcx::correlation::validation
```

Implementation notes:
- `ValidateEnergy`: absolute error ≤ tolerance → success; ≤ 10× tolerance → logged warning +
  success; > 10× tolerance → kConvergenceFailure with a detailed message.
- `ValidateGradient`: max absolute error and RMS error, both within tolerance.
- `LoadReferences`: toml++ parsing, all fields validated.
- Reference TOML files stored in `correlation/tests/references/`, generated by
  `tools/gen_correlation_references.py` (wraps pyscf); regeneration controlled by
  `QCX_REFERENCE_REGENERATION_CHECK` (the D53 pattern).

**Tests:**
- ValidateEnergy passes when error = 0.1 × tolerance
- ValidateEnergy warns when error = 5 × tolerance
- ValidateEnergy fails when error = 20 × tolerance
- ValidateGradient passes for matching gradients
- ValidateGradient fails for wrong gradients
- LoadReferences round-trips through TOML
- GenerateReferenceToml works on a sample pyscf output

### 4.6 Task 3.1.6: CUDA Backend Stub

**Owner:** GPU developer
**Estimated time:** 1 day
**Priority:** Nice-to-have (must compile, no kernels needed)

**Objective:** Ensure the `RiIntegralProvider` template instantiates for `Backend<CudaTag>`
and compiles (CPU fallback internally for now): extern template declarations in the header,
explicit instantiation in a .cu file gated by `#ifdef QCX_ENABLE_CUDA`.

**Test:** compile with QCX_ENABLE_CUDA=ON; provider works for H2O/cc-pVDZ (using CPU path
internally).

---

## 5. Test Summary

| Test File | Test Count | Coverage |
|---|---|---|
| test_correlation_accuracy.cpp | 6 | Preset mapping, serialization |
| test_ri_integral_provider.cpp | 8 | RI integral retrieval, MO transformation |
| test_rank4_tensor.cpp | 7 | Symmetry/sparsity tensor validation |
| test_validation_harness.cpp | 7 | Reference validation |
| test_module_stubs.cpp | 5 | All stub headers compile |
| **Total** | **33** | |

CI requirements:
- All tests green on: MSVC Debug+Release, wsl-gcc, wsl-clang, ASan
- tools/check_dag.py passes
- clang-tidy clean (warnings-as-errors), clang-format clean

## 6. Performance Benchmarks

| Benchmark | Target |
|---|---|
| RI 3-center build (H2O/cc-pVDZ) | < 1 s |
| Metric Cholesky (H2O/cc-pVDZ) | < 10 ms |
| MO transformation (H2O/cc-pVDZ) | < 100 ms |
| Total provider setup | < 2 s |

Benchmark file: benchmarks/correlation_infrastructure_benchmark.cpp

## 7. Gate Review Checklist

- [ ] All 33 tests pass on all CI platforms
- [ ] tools/check_dag.py validates module dependencies
- [ ] Kickoff decision recorded: accuracy preset values and justification
- [ ] Kickoff decision recorded: RiIntegralProvider API design decisions
- [ ] Kickoff decision recorded: rank-4 Tensor validation results
- [ ] Kickoff decision recorded: validation harness design
- [ ] Performance benchmarks meet targets
- [ ] Architecture doc §14 updated with Stage 3.1 progress
- [ ] docs/steps_summary.md updated with actual vs estimated timeline
- [ ] All new code has unit tests (coverage > 90% for new files)
- [ ] No warnings from clang-tidy or clang-format
- [ ] ASan clean

## 8. Risks and Mitigations

| Risk | Impact | Probability | Mitigation |
|---|---|---|---|
| Rank-4 Tensor has bugs with symmetry/sparsity | Blocks Stage 3.3 | Medium | Early validation in this stage; memory module owner involved |
| RI auxiliary basis matching fails for some basis sets | Blocks RI-MP2 for those sets | Low (D61 already validated) | Fallback: explicit aux basis in input; document limitation |
| Cholesky of metric is ill-conditioned | RI-MP2 inaccurate | Low (flooring from D47) | Use floored metric; document condition number |
| RiIntegralProvider API insufficient for CC methods | Redesign in Stage 3.6 | Medium | Include CC developer in API review; design for extensibility |
| Performance of MO transformation is poor | Blocks large-system MP2 | Low (BLAS-3 is fast) | Optimize in Stage 3.4 with batching |

## 9. Open Questions for Gate Review

- Should RiIntegralProvider cache tensors automatically, or is caching opt-in?
  (Proposal: opt-in via Config::useDiskCache.)
- Is AuxBasisFamily::Explicit needed at this stage, or defer to Stage 3.4?
- Should the validation harness support per-method tolerances, or is a single tolerance
  sufficient? (Proposal: per-reference tolerance in the TOML.)
- Should the CUDA stub dispatch to CPU kernels or just compile?
  (Proposal: compile-only for now; real CUDA kernels in Stage 3.6.)

## 10. Deliverables Summary

- correlation/ module with correct DAG positioning
- CorrelationAccuracy struct with preset mapping (kickoff decision)
- RiIntegralProvider API and CPU implementation (kickoff decision)
- Rank-4 Tensor validation test suite (kickoff decision)
- CorrelationValidationHarness (kickoff decision)
- CUDA backend stub (compile-only)
- 33+ passing tests
- 3+ performance benchmarks
- Updated architecture doc §14
- Updated docs/steps_summary.md

**Stage 3.1 Completion:** When all gate review checklist items are checked and the milestone
M3.1 is declared met by the architecture reviewer.

**Next Stage:** Stage 3.2 (RI-MP2 Energy) can begin immediately after M3.1. Stage 3.3
(Laplace-MP2) can begin in parallel once the rank-4 Tensor validation (Task 3.1.4) is complete.
