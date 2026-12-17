# Stage 3.4 Plan: SOS-MP2 Variants + Validation Suite

**Document Version:** 1.0  
**Date:** 2026-08-29  
**Status:** Planning  
**Parent Document:** `docs/phase3/phase3-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (agent-drafted Phase 3
plans; transformed via `tools/transform_phase3_plans.py` from the saved chat HTML).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers in the source were placeholders; the executing lane claims
the next free D-slot at kickoff.  
**Milestone:** M3.4 — SOS-MP2 and SCS-MP2 validated; correlation validation suite complete  
**Duration:** 2 weeks  
**Decisions Expected:** D-number series claimed at kickoff (source labels were placeholders)
**Depends On:** Stage 3.3 (all deliverables)

---

## 1. Stage Objective

Deliver the scaled-opposite-spin (SOS) and spin-component-scaled (SCS) MP2 variants as cheap correlated methods. Build the comprehensive validation suite for all Phase 3 correlation methods. Production-harden the storage caching for RI tensors.

**Exit Criteria:** `qcx run --method sos-mp2` produces energies matching pyscf to 1e-7; `qcx run --method scs-mp2` matches to 1e-7; validation suite covers all methods delivered so far.

---

## 2. Scope

### 2.1 In Scope
- SOS-MP2 energy (canonical and Laplace-transformed)
- SCS-MP2 (spin-component scaled)
- SCS-MI-MP2 (for future use)
- Correlation validation suite (comprehensive)
- Storage caching hardening for RI tensors
- Performance optimization of Laplace-MP2 (based on Stage 3.3 benchmarks)

**Kickoff note (added 2026-08-30, scaling-audit fixes P-H, D103 — A811 §(b) finding 2):**
canonical RI-MP2 **blocking** enters this stage's scope — Stage 3.2's "batched
out-of-core in Stage 3.4" points here, and this stage owns the handoff target: the
(OV)²-class tensors (one = 0.281·N⁴ B; 583 GB at 1200 basis) beyond the 16 GiB cap are
processed in canonical (i,j)-block batches on the additive block-backed Tensor variant
(Stage 3.1 Task 3.1.4, D103), never dense. Storage hardening claims the D53 derived
`/derived/mo_integrals/kpqrs` writer (the RI MO-transformed 3c-block store) with the
fingerprint/checksum contract; `iajb` → Stage 3.7, `abcd` → Stage 3.6 (master §5.1,
D103). Disk stays LAST on the user's ladder — the writers exist for the recompute/stream
options, not as the default.

### 2.2 Out of Scope
- SOS-CCSD (Phase 5)
- MP2 gradients (Stage 3.5)
- Higher-order spin-component variants

---

## 3. Dependencies

### 3.1 Upstream
- Stage 3.2: canonical RI-MP2 (for comparison)
- Stage 3.3: Laplace quadrature, local domains
- Stage 3.1: validation harness

### 3.2 Downstream
- Stage 3.5: MP2 gradients (uses amplitudes from all MP2 variants)
- Stage 3.6: CCSD (uses same RI infrastructure)

---

## 4. Work Breakdown

### 4.1 Task 3.4.1: SOS-MP2 Energy (Canonical)

**Owner:** Core developer  
**Estimated time:** 2 days  
**Priority:** Blocking  
**Decision:** recorded at kickoff

**Theory:**

SOS-MP2 discards the same-spin (exchange) term:
```

E_SOS = c_OS · Σ_iajb (ia|jb)² / (ε_i + ε_j - ε_a - ε_b)

```
where c_OS is a scaling factor (default 1.3).

**Implementation:**

```cpp
template <typename Backend>
class SosMp2Energy {
public:
    struct Input {
        const scf::RhfResult& scf_result;
        const RiIntegralProvider<Backend>& provider;
        CorrelationAccuracy accuracy;
        double scaling_factor = 1.3;   // 1.0 = pure SOS, 1.3 = standard
    };
    
    struct Output {
        double correlation_energy;
        double total_energy;
        // ... same structure as RiMp2Energy::Output
    };
    
    static Result<Output> Compute(const Input& input, ExecutionContext& ctx);
};
```

Algorithm:

Build B_ia^P (same as RI-MP2)

Form G = B · B^T (Coulomb-like term only)

E = scaling_factor · Σ_ia,jb G²/Δ

No exchange term — single GEMM, half the cost of RI-MP2

Decision (at kickoff): The scaling_factor is stored in the input but has a default of 1.3. It is not tied to the accuracy preset (it's a method parameter, not an accuracy parameter).

### 4.2 Task 3.4.2: SCS-MP2

**Owner:** Core developer
**Estimated time:** 1 day
**Priority:** Blocking
**Decision:** recorded at kickoff

Theory:

Spin-component scaling separates opposite-spin and same-spin contributions:

```
E_corr = c_OS · E_OS + c_SS · E_SS
```

where:

SCS-MP2: c_OS = 1.2, c_SS = 0.33

SCS-MI-MP2: c_OS = 0.17, c_SS = 1.19

Implementation:

```
template <typename Backend>
class ScsMp2Energy {
public:
    struct Input {
        const scf::RhfResult& scf_result;
        const RiIntegralProvider<Backend>& provider;
        CorrelationAccuracy accuracy;
        double c_os = 1.2;    // SCS-MP2 default
        double c_ss = 0.33;
    };
    
    struct Output {
        double correlation_energy;
        double total_energy;
        double e_os;    // opposite-spin contribution
        double e_ss;    // same-spin contribution
    };
    
    static Result<Output> Compute(const Input& input, ExecutionContext& ctx);
};
```

Algorithm:

Build G = B · B^T (opposite-spin contribution)

Build K = B' · B'^T (same-spin contribution, with index permutation)

E_OS = Σ G²/Δ

E_SS = Σ (G·K - K²)/Δ (exchange combination)

E_corr = c_OS · E_OS + c_SS · E_SS

Decision (at kickoff): SCS-MP2 is implemented as a separate class from RI-MP2 to keep the canonical RI-MP2 code path clean. They share the same infrastructure but have different energy expressions.

### 4.3 Task 3.4.3: Laplace-Transformed SOS-MP2

**Owner:** Core developer
**Estimated time:** 3 days
**Priority:** Important
**Decision:** recorded at kickoff

Theory:

The SOS-MP2 energy can also be Laplace-transformed (no exchange term, so no localization needed):

```
E_SOS = c_OS · Σ_α w_α Σ_P [Σ_ia B_ia^P e^{-(ε_i - ε_a)t_α/2}]²
```

This is the fastest possible MP2 method: O(N^3) per Laplace point, no localization, no pair lists.

Implementation:

```
template <typename Backend>
class LaplaceSosMp2Energy {
public:
    // Same input as SosMp2Energy, but uses Laplace quadrature
    static Result<Output> Compute(const Input& input, ExecutionContext& ctx);
};
```

Decision (at kickoff): Laplace-SOS-MP2 with 5 quadrature points is the default fast path for large systems. It achieves O(N^3) scaling without localization overhead.

### 4.4 Task 3.4.4: Correlation Validation Suite

**Owner:** Validation developer
**Estimated time:** 3–4 days
**Priority:** Blocking
**Decision:** recorded at kickoff

Design:

A comprehensive test suite comparing all correlation methods against references:

```
// correlation/tests/validation/correlation_validation_suite.cpp

class CorrelationValidationSuite : public ::testing::Test {
protected:
    void SetUp() override {
        // Load all references from TOML files
        refs_ = CorrelationValidationHarness::LoadReferences(
            "correlation/tests/references/mp2_references.toml"
        );
    }
    
    std::vector<CorrelationReference> refs_;
};

TEST_F(CorrelationValidationSuite, RiMp2Canonical) {
    for (const auto& ref : refs_) {
        if (ref.method_name != "ri-mp2") continue;
        // Run calculation, validate energy
    }
}

TEST_F(CorrelationValidationSuite, LaplaceMp2Tight) {
    // Same for Laplace-MP2 at tight preset
}

TEST_F(CorrelationValidationSuite, SosMp2) {
    // Same for SOS-MP2
}
```

Reference data (from pyscf):

(Tolerances: 1e-7 for all; RI-MP2 at 1e-8)

Decision (at kickoff): All correlation references are stored in a single TOML file per method family. The validation suite is a separate test target (qcx_corr_validation_tests) that runs in CI.

### 4.5 Task 3.4.5: Storage Caching Hardening

**Owner:** Storage module developer
**Estimated time:** 2–3 days
**Priority:** Important
**Decision:** recorded at kickoff

Objective: Production-harden the RI tensor storage caching introduced in Stage 8 (D53) for correlation use.

Implementation:

Extend EriStore to support RI-3c tensors:

New dataset: /ri/three_center/{basis_name}/{aux_name}

Fingerprint includes aux basis name

Chunk checksums for validation

Add RiTensorCache:

```
class RiTensorCache {
public:
    static Result<RiTensorCache> Create(const std::string& cache_path);
    
    Result<bool> HasThreeCenter(const BasisSet& orbital, const BasisSet& aux);
    Result<void> SaveThreeCenter(const Tensor<double, 3>& integrals, ...);
    Result<Tensor<double, 3>> LoadThreeCenter(const BasisSet& orbital, const BasisSet& aux);
    
    // Similar for MO-transformed integrals
};
```

Integrate with RiIntegralProvider:

Config::use_disk_cache = true enables caching

Config::cache_path specifies location

Cache hits skip recomputation (checksum verified)

Decision (at kickoff): The RI tensor cache is opt-in via RiIntegralProvider::Config. It is not enabled by default (to avoid unexpected disk usage). Cache corruption returns kIOError (never silent recompute).

## 5. Test Summary

## 6. Gate Review Checklist

All 25 tests pass on all CI platforms
- [ ]
Kickoff decision recorded: SOS-MP2 scaling factor default
- [ ]
Kickoff decision recorded: SCS-MP2 implementation approach
- [ ]
Kickoff decision recorded: Laplace-SOS-MP2 as fast path
- [ ]
Kickoff decision recorded: validation suite design
- [ ]
Kickoff decision recorded: RI tensor cache design
- [ ]
All correlation methods validated against pyscf
- [ ]
Architecture doc §14 updated
- [ ]
## 7. Risks and Mitigations

## 8. Deliverables Summary

SosMp2Energy class

ScsMp2Energy class

LaplaceSosMp2Energy class

Correlation validation suite

RiTensorCache with HDF5 backing

25+ passing tests

Updated architecture doc §14

Stage 3.4 Completion: When all MP2 variants are validated and the storage cache is production-ready.

Next Stage: Stage 3.5 (Analytic Gradients) can begin in parallel with Stage 3.4.
