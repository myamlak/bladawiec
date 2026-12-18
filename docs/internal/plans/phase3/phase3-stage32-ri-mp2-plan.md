# Stage 3.2 Plan: RI-MP2 Energy (Canonical)

**Document Version:** 1.0  
**Date:** 2026-08-29  
**Status:** Planning  
**Parent Document:** `docs/phase3/phase3-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (agent-drafted Phase 3
plans; transformed via `tools/transform_phase3_plans.py` from the saved chat HTML).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers in the source were placeholders; the executing lane claims
the next free D-slot at kickoff.  
**Milestone:** M3.2 — RI-MP2 energy matches reference to 1e-8 for canonical test set  
**Duration:** 2 weeks  
**Decisions Expected:** D-number series claimed at kickoff (source labels were placeholders)
**Depends On:** Stage 3.1 (all deliverables)

---

## 1. Stage Objective

Deliver the canonical RI-MP2 correlation energy as the first working correlated method in `libqcx-corr`. This stage proves the RI infrastructure works end-to-end for a real method, establishes the pattern for all future correlation methods, and provides the reference energies that Stages 3.3 and 3.4 validate against.

**Exit Criteria:** `qcx run input.toml --method ri-mp2` produces an MP2 correlation energy matching pyscf to 1e-8 for the canonical test set (H2, HF, H2O, NH3, CH4 with cc-pVDZ).

---

## 2. Scope

### 2.1 In Scope
- `RiMp2Energy` class with closed-shell (RHF reference) implementation
- Open-shell (UHF reference) RI-MP2 — spin-orbital formulation
- MP2 amplitude storage (dense rank-2 representation)
- Integration with `io`/`driver` — `[method.mp2]` input block
- Validation against pyscf/niedoida references
- CPU implementation; CUDA dispatch through `Backend` seam

### 2.2 Out of Scope
- Laplace-MP2 (Stage 3.3)
- SOS-MP2 variants (Stage 3.4)
- MP2 gradients (Stage 3.5)
- Local correlation (Stage 3.3)
- Spin-adapted open-shell (spin-orbital only this stage)

---

## 3. Dependencies

### 3.1 Upstream (from Stage 3.1)
- `RiIntegralProvider` — provides MO-transformed RI integrals
- `CorrelationAccuracy` — controls integral quality thresholds
- `CorrelationValidationHarness` — reference checking
- Rank-4 `Tensor` validation (for amplitude storage design)

### 3.2 Downstream
- Stage 3.3: Laplace-MP2 validates against canonical RI-MP2
- Stage 3.4: SOS-MP2 compares to RI-MP2 for scaling factors
- Stage 3.5: MP2 gradients use RI-MP2 amplitudes
- Stage 3.6: CCSD uses same RI integral infrastructure

---

## 4. Work Breakdown

### 4.1 Task 3.2.1: RI-MP2 Energy Algorithm Implementation (Closed-Shell)

**Owner:** Core developer  
**Estimated time:** 3–4 days  
**Priority:** Blocking  
**Decision:** recorded at kickoff

**Theory (spin-adapted closed-shell):**
```

E_corr = 2 Σ_iajb (ia|jb)[2(ia|jb) - (ib|ja)] / (ε_i + ε_j - ε_a - ε_b)

```
With orthonormal RI:
```

(ia|jb) = Σ_P B_ia^P B_jb^P

```
Spin-free amplitudes:
```

t_ij^ab = [2(ia|jb) - (ib|ja)] / (ε_i + ε_j - ε_a - ε_b)E_corr = Σ_iajb (ia|jb) t_ij^ab

```
**Implementation (CPU, dense):**

```cpp
// include/qcx/correlation/mp2/ri_mp2.hpp

#pragma once

#include <qcx/correlation/ri_integral_provider.hpp>
#include <qcx/correlation/correlation_accuracy.hpp>
#include <qcx/scf/scf_result.hpp>

namespace qcx::correlation {

template <typename Backend>
class RiMp2Energy {
public:
    struct Input {
        const scf::RhfResult& scf_result;      // converged SCF: C, ε, density
        const RiIntegralProvider<Backend>& provider;
        CorrelationAccuracy accuracy;
    };
    
    struct Output {
        double correlation_energy;              // E_MP2 - E_HF
        double total_energy;                    // E_HF + E_corr
        Tensor<double, 2, Backend> amplitudes;  // t as (ia, jb) compound index
        double amplitude_max;                   // max |t_ij^ab|
        double denominator_min;                 // min Δ_ij^ab (gap diagnostic)
        int num_occ;
        int num_virt;
        int num_aux;
    };
    
    static Result<Output> Compute(const Input& input, ExecutionContext& ctx);
};

} // namespace qcx::correlation
```

Algorithm steps:

Get MO-transformed RI integrals B_ia^P (n_occ × n_virt × n_aux):

```
B = provider.GetMoTransformedIntegrals(scf_result)
```

Reshape to matrix B_ia,P (compound index ia, aux index P)

Compute denominators Δ_ij^ab:

```
Δ_ia,jb = ε_i + ε_j - ε_a - ε_b    (broadcast from orbital energies)
```

Store as matrix Δ of shape (n_occ × n_virt, n_occ × n_virt)

Form B·B^T (Coulomb-like term):

```
G_ia,jb = Σ_P B_ia,P B_jb,P
```

This is a single GEMM: G = B · B^T via linalg::DenseMultiply

Form exchange term K_ia,jb = B_ib,P B_ja,P:

Requires index permutation: (ia) → (ib)

Implementation: create permuted B' where B'_ib,P = B_ia,P (swap a and i indices)

Then K = B' · B'^T

Combine:

```
t_ia,jb = (2·G_ia,jb - K_ia,jb) / Δ_ia,jb
```

Energy:

```
E_corr = Σ_ia,jb G_ia,jb · t_ia,jb    (or equivalently, tr(G·t^T))
```

Memory considerations (corrected 2026-08-30, scaling-audit fixes P-H, D103 — A811 §(a)
finding 1): the H2O numbers are sanity floors, not the design point. One (OV)² tensor is
0.281·N⁴ bytes (O = N/4): the dense amplitude tensor alone is 583 GB at 1200 basis and
1.42 TB at 1500 — far beyond the 16 GiB cap (D50 amendment; `tools/bench/memory_gate.py`)
— and the direct-GEMM working set (G, K, t) is ~3×(OV)², crossing 16 GiB at N ≈ 380.

B: n_occ × n_virt × n_aux (e.g., H2O/cc-pVTZ: 5 × 40 × 200 = 40,000 doubles = 320 KB)

G: (n_occ × n_virt)² (e.g., 200 × 200 = 40,000 doubles = 320 KB)

t: same as G

Total: well under 1 MB for small systems; for larger systems, the canonical RI-MP2
blocking in Stage 3.4 (its In-Scope list carries it, D103) plus the D53-derived
`/derived/mo_integrals/iajb`/`kpqrs` writers are the memory path — every run's
admission goes through the WorkspaceBudget pre-flight (D86/C3-res), never assuming a
tensor fits.

Complexity:

Step 1: O(N^4) (AO→MO transformation, BLAS-3 optimized)

Step 2: O(N^4) element-wise (cheap)

Step 3: O(N^5) (GEMM of size N² × N_aux × N²)

Step 4: O(N^5)

Step 5-6: O(N^4)

Decision (at kickoff, re-stated 2026-08-30, scaling-audit fixes P-H, D103 — A811 §(a)
finding 1): Use the direct GEMM approach (materialize G and K) for canonical RI-MP2. The
alternative "integral-direct" approach (contract B with B in auxiliary space first) is
more memory-efficient but less BLAS-friendly. **The "< 500 basis functions, direct GEMM
is optimal" claim does NOT survive the 16 GiB cap: the G/K/t working set is ~3×(OV)² and
crosses 16 GiB at N ≈ 380 — inside the plan's own <500 window.** The honest rule:
direct GEMM while the working set fits the WorkspaceBudget (N ≲ 380 on a 16 GiB cap);
above it, the ladder — batched/blocked (the Stage 3.4 canonical RI-MP2 blocking, the
handoff target), then recompute, then the D53 disk store LAST — replaces the "revisit at
Phase 7" deferral, which was a fence at N ≈ 380, not Phase 7.

### 4.2 Task 3.2.2: Open-Shell RI-MP2 (UHF Reference)

**Owner:** Core developer
**Estimated time:** 2 days
**Priority:** Important
**Decision:** recorded at kickoff

Theory (spin-orbital, UHF reference):

For UHF, we have separate α and β orbital sets. The RI-MP2 correlation energy is:

```
E_corr = Σ_ijab (ia|jb)² / (ε_i + ε_j - ε_a - ε_b)          (opposite-spin, αα+ββ)
       + Σ_ijab (ia|jb)² / (ε_i + ε_j - ε_a - ε_b)          (same-spin αα)
       + Σ_ijab (ia|jb)² / (ε_i + ε_j - ε_a - ε_b)          (same-spin ββ)
```

where (ia|jb) uses the appropriate spin orbital energies.

Implementation:

```
template <typename Backend>
class URiMp2Energy {
public:
    struct Input {
        const scf::UhfResult& scf_result;      // converged UHF: C_α, C_β, ε_α, ε_β
        const RiIntegralProvider<Backend>& provider;
        CorrelationAccuracy accuracy;
    };
    
    struct Output {
        double correlation_energy;
        double total_energy;
        // ... same diagnostics as closed-shell
    };
    
    static Result<Output> Compute(const Input& input, ExecutionContext& ctx);
};
```

Algorithm:

Build B_ia^P for α and β separately (different C, different ε)

Compute αα, αβ, βα, ββ contributions separately

Sum with appropriate prefactors

Decision (at kickoff): First implementation uses the spin-orbital formulation (no spin adaptation). This is simpler and validates against pyscf directly. Spin-adapted UHF-MP2 is a later optimization (Phase 7).

### 4.3 Task 3.2.3: MP2 Amplitude Storage

**Owner:** Core developer
**Estimated time:** 1 day
**Priority:** Important
**Decision:** recorded at kickoff

Design:

For canonical RI-MP2, amplitudes are stored as:

```
Tensor<double, 2, Backend>  // shape (n_occ × n_virt, n_occ × n_virt)
```

This is the dense representation with compound index (ia, jb). It's chosen because:

BLAS-3 can operate directly on it

Memory is O(N^4) but acceptable for Phase 3 targets — **corrected (2026-08-30, D103,
A811 §(a) finding 1): one dense (OV)² tensor crosses 16 GiB at N ≈ 500 (0.281·N⁴ B;
583 GB at 1200 basis, 1.42 TB at 1500) — acceptable only within the WorkspaceBudget
(D86/C3-res pre-flight), which is the decision the admission gate makes, not this
paragraph**

No sparsity in canonical MP2 (all orbitals contribute)

Future extension (Stage 3.3): Laplace-MP2 will introduce rank-4 Tensor with sparsity. The canonical representation remains as the reference.

Decision (at kickoff, amended 2026-08-30, D103): Store amplitudes as dense rank-2 Tensor
for canonical RI-MP2 while the (OV)² tensor fits the WorkspaceBudget; the D38
batched-GEMM seam as landed (GemmKernel fixed-shape + MultiplyBatched uniform-shape)
covers the canonical-ld contractions (canonical-ld is the D38 precondition) — the dtype
parameter stays scheduled, triggered by the D44-amplitude work, not pre-empted. Do not
introduce rank-4 storage until Laplace-MP2 (Stage 3.3) forces it; the Stage 3.4
canonical blocking handles the beyond-budget sizes.

### 4.4 Task 3.2.4: Integration with io/driver

**Owner:** Integration developer
**Estimated time:** 2 days
**Priority:** Blocking (must work before validation)
**Decision:** recorded at kickoff

Input schema addition:

```
[method]
type = "ri-mp2"          # or "rimp2", "mp2-ri"
reference = "rhf"        # or "uhf"

[method.mp2]
frozen_core = false      # future: core-valence separation
scaling_factor = 1.0     # for SCS variants later

[method.mp2.ri]
aux_basis = "auto"       # or explicit basis name
```

Result JSON addition:

```
{
  "method": "ri-mp2",
  "energy": {
    "hf": -76.026632,
    "mp2_correlation": -0.220845,
    "mp2_total": -76.247477,
    "ri_error_estimate": 1.2e-7
  },
  "amplitudes": {
    "max_abs": 0.0234,
    "denominator_min": 0.823
  },
  "timings": {
    "ri_integrals": 0.12,
    "mo_transform": 0.08,
    "gemm": 0.45,
    "total": 0.65
  }
}
```

Driver integration:

```
// in driver/run_driver.cpp
if (input.method.type == "ri-mp2") {
    auto scf_result = RunRhfScf(input, ctx);
    auto provider = RiIntegralProvider<CpuTag>::Create(input.molecule, input.basis, config, ctx);
    auto mp2_result = RiMp2Energy<CpuTag>::Compute({scf_result, *provider, accuracy}, ctx);
    result_json["energy"]["mp2_correlation"] = mp2_result->correlation_energy;
    result_json["energy"]["mp2_total"] = mp2_result->total_energy;
}
```

Decision (at kickoff): The [method] table gets a type field that dispatches to the appropriate energy method. MP2-specific options live in [method.mp2]. The RI options are nested under [method.mp2.ri].

### 4.5 Task 3.2.5: Validation Against Reference Data

**Owner:** Validation developer
**Estimated time:** 3 days
**Priority:** Blocking
**Decision:** recorded at kickoff

Reference data generation (pyscf):

```
# tools/gen_mp2_references.py
import pyscf
import pyscf.mp
import pyscf.mp.mp2

# Generate references for test set
test_systems = [
    ("H2", "STO-3G", 0.7414),       # bohr
    ("HF", "cc-pVDZ", 0.9170),
    ("H2O", "cc-pVDZ", None),       # from geometry file
    ("NH3", "cc-pVDZ", None),
    ("CH4", "cc-pVDZ", None),
    ("O2", "cc-pVDZ", None),        # triplet, UHF
]

for system, basis, bond_length in test_systems:
    mol = pyscf.M(atom=..., basis=basis, spin=...)
    mf = pyscf.RHF(mol)  # or UHF
    mf.kernel()
    mp2 = pyscf.mp.MP2(mf)
    e_corr = mp2.kernel()[0]
    e_total = mf.e_tot + e_corr
    # Write to TOML reference file
```

Reference TOML structure:

```
[[references]]
method_name = "ri-mp2"
basis_name = "cc-pVDZ"
geometry_name = "H2O"
energy_reference = -0.220845
energy_tolerance = 1e-8
reference_source = "pyscf"
reference_version = "2.14.0"
commit_hash = "abc123"
notes = "RI auxiliary: cc-pVDZ-RIFIT"
```

Validation test suite:

Decision (at kickoff): Reference energies for all correlation methods are generated by a Python script using pyscf 2.14.0, committed to the repo with the exact commit hash recorded. Regeneration is controlled by QCX_REFERENCE_REGENERATION_CHECK.

### 4.6 Task 3.2.6: CUDA Backend Dispatch

**Owner:** GPU developer
**Estimated time:** 1–2 days
**Priority:** Nice-to-have
**Decision:** recorded at kickoff

Objective: Enable CUDA execution for the GEMM steps in RI-MP2 (the dominant cost).

Implementation:

The RiMp2Energy<Backend<CudaTag>> specialization dispatches the GEMM operations to cuBLAS through the D23 seam

The AO→MO transformation also moves to GPU via batched GEMMs

Amplitudes stay on GPU until the final energy is computed

Host-device transfer only at the beginning (integrals) and end (energy)

Decision (at kickoff): CUDA acceleration for RI-MP2 is limited to BLAS-3 operations (GEMM). Integral generation remains on CPU until Stage 3.6 (CCSD) brings GPU integral classes.

Test: H2O/cc-pVDZ RI-MP2 on CPU vs CUDA matches to 1e-10.

## 5. Test Summary

CI requirements:

All tests green on: MSVC Debug+Release, wsl-gcc, wsl-clang, ASan

CUDA tests only on hardware with GPU

## 6. Performance Benchmarks

Benchmark file: benchmarks/ri_mp2_benchmark.cpp

## 7. Gate Review Checklist

All 21 tests pass on all CI platforms
- [ ]
Kickoff decision recorded: direct GEMM approach for amplitude construction
- [ ]
Kickoff decision recorded: spin-orbital formulation for open-shell
- [ ]
Kickoff decision recorded: dense rank-2 amplitude storage
- [ ]
Kickoff decision recorded: input schema for [method.mp2]
- [ ]
Kickoff decision recorded: reference data generation procedure
- [ ]
Kickoff decision recorded: CUDA acceleration scope
- [ ]
qcx run input.toml --method ri-mp2 works end-to-end
- [ ]
Performance benchmarks meet targets
- [ ]
Architecture doc §14 updated with Stage 3.2 progress
- [ ]
docs/phase-3-close-plan.md updated
- [ ]
ASan clean
- [ ]
## 8. Risks and Mitigations

## 9. Open Questions for Gate Review

Should frozen_core be implemented now or deferred to Phase 7? (Proposal: defer; it's a performance optimization, not a correctness issue)

Is the scaling_factor in [method.mp2] needed now, or is it premature for Stage 3.4? (Proposal: include the field but ignore it until Stage 3.4)

Should RI-MP2 be the default correlation method when [method] is absent? (Proposal: no — RHF stays the default; MP2 must be explicitly requested)

## 10. Deliverables Summary

RiMp2Energy<Backend> class (closed-shell)

URiMp2Energy<Backend> class (open-shell)

Amplitude storage in dense rank-2 Tensor

[method.mp2] input schema and driver integration

Result JSON extension for MP2 energies

pyscf reference generation script

21+ passing tests

3+ performance benchmarks

Updated architecture doc §14

Updated docs/phase-3-close-plan.md

Stage 3.2 Completion: When qcx run --method ri-mp2 reproduces pyscf MP2 energies for the canonical test set to 1e-8 and all gate review items are checked.

Next Stage: Stage 3.3 (Laplace-MP2 + Local Correlation Infrastructure) can begin in parallel once Stage 3.1 is complete. Stage 3.4 (SOS-MP2) depends on Stage 3.3.
