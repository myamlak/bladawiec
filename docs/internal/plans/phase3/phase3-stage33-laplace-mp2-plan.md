# Stage 3.3 Plan: Laplace-MP2 + Local Correlation Infrastructure

**Document Version:** 1.0  
**Date:** 2026-08-29  
**Status:** Planning  
**Parent Document:** `docs/phase3/phase3-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (agent-drafted Phase 3
plans; transformed via `tools/transform_phase3_plans.py` from the saved chat HTML).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers in the source were placeholders; the executing lane claims
the next free D-slot at kickoff.  
**Milestone:** M3.3 — Laplace-MP2 with local domains matches canonical RI-MP2 to preset accuracy  
**Duration:** 4–5 weeks (largest stage)  
**Decisions Expected:** D-number series claimed at kickoff (source labels were placeholders)
**Depends On:** Stage 3.1 (all), Stage 3.2 (for energy reference)

---

## 1. Stage Objective

Deliver the Laplace-transform MP2 method with local correlation infrastructure that reduces the formal scaling from O(N^5) to near-linear for spatially extended systems. This stage creates the reusable localization, domain-building, and pair-list machinery that all future local correlation methods (CC, CASPT2) will use.

**Exit Criteria:** Laplace-MP2 at `kTight` preset matches canonical RI-MP2 to 1e-6 for H2O/cc-pVDZ; alkane chain C10H22/cc-pVDZ shows near-linear scaling in a documented benchmark.

---

## 2. Scope

### 2.1 In Scope
- Laplace quadrature (Almlöf-Häser minimax tables)
- Boys and Pipek-Mezey localization
- PAO and OSV domain builders
- Orbital pair-list builder
- Laplace-MP2 energy engine (Coulomb + exchange terms)
- Symmetry/sparsity integration for rank-4 `Tensor`
- Scaling benchmarks (alkane chain)

### 2.2 Out of Scope
- SOS-MP2 (Stage 3.4)
- CCSD local correlation (Stage 3.6)
- QFMM for local MP2 (Phase 5)
- Distributed-memory parallelization (Phase 7)

---

## 3. Dependencies

### 3.1 Upstream
- Stage 3.1: rank-4 `Tensor` validation, `RiIntegralProvider`
- Stage 3.2: canonical RI-MP2 (reference energies)
- `symmetry` module: `SymmetryPolicy` for D2h
- `linalg` module: Jacobi rotations, GEMM

### 3.2 Downstream
- Stage 3.4: SOS-MP2 uses Laplace quadrature and local domains
- Stage 3.6: CCSD uses localization and pair lists
- Phase 5: CASPT2 uses domain builder

---

## 4. Work Breakdown

### 4.1 Task 3.3.1: Laplace Quadrature

**Owner:** Numerical methods developer  
**Estimated time:** 2 days  
**Priority:** Blocking  
**Decision:** recorded at kickoff

**Theory:**

The Laplace transform:
```

1/x = ∫_0^∞ e^{-xt} dt

```
For MP2 denominators x = ε_a + ε_b - ε_i - ε_j ∈ [Δ_min, Δ_max], we approximate:
```

1/x ≈ Σ_α w_α e^{-x·t_α}

```
using minimax rational approximation (Almlöf-Häser quadrature).

**Implementation:**

```cpp
// include/qcx/correlation/mp2/laplace_quadrature.hpp

#pragma once

#include <qcx/error.hpp>
#include <vector>

namespace qcx::correlation {

struct LaplaceQuadrature {
    std::vector<double> roots;      // t_α (positive, increasing)
    std::vector<double> weights;    // w_α (positive)
    int num_points;
    double error_estimate;          // max reconstruction error over [Δ_min, Δ_max]
    
    // Reconstruct 1/x at a given x
    double Reconstruct(double x) const;
    
    // Validate against exact 1/x over a range
    Result<double> ValidateError(double x_min, double x_max, int n_samples = 1000) const;
};

class LaplaceQuadratureBuilder {
public:
    static Result<LaplaceQuadrature> Build(int num_points, double error_tolerance);
};

} // namespace qcx::correlation
```

Minimax tables (precomputed):

For 5 points (loose, ~1e-4 accuracy):

```
t_α = {0.013, 0.091, 0.328, 0.986, 3.194}
w_α = {0.067, 0.211, 0.389, 0.422, 0.148}
```

For 7 points (normal, ~1e-6 accuracy):

```
t_α = {0.005, 0.038, 0.146, 0.434, 1.104, 2.675, 7.204}
w_α = {0.031, 0.113, 0.239, 0.361, 0.348, 0.194, 0.044}
```

For 10 points (tight, ~1e-8 accuracy):

```
t_α = {0.002, 0.014, 0.056, 0.167, 0.412, 0.881, 1.701, 3.139, 5.832, 12.913}
w_α = {0.014, 0.055, 0.129, 0.228, 0.319, 0.351, 0.287, 0.171, 0.065, 0.010}
```

Decision (at kickoff): Use precomputed minimax tables for 5/7/10 points rather than computing quadrature on-the-fly. This is standard practice and avoids numerical optimization at runtime.

Tests:

Reconstruct 1/x for x ∈ [1e-4, 1e4]; max error < tolerance

All roots and weights are positive

Roots are strictly increasing

ValidateError returns correct error estimates

### 4.2 Task 3.3.2: Localization Module

**Owner:** Core developer
**Estimated time:** 4–5 days
**Priority:** Blocking
**Decision:** recorded at kickoff

Theory:

Boys localization: Maximize Σ_i |⟨i|r|i⟩|² (orbital variance)Pipek-Mezey: Maximize Σ_i Σ_A [Q_i(A)]² (Mulliken charges per atom)

Both are iterative 2×2 Jacobi rotation methods.

Implementation:

```
// include/qcx/correlation/local/localization.hpp

#pragma once

#include <qcx/error.hpp>
#include <qcx/memory/tensor.hpp>

namespace qcx::correlation {

enum class LocalizationMethod {
    Boys,
    PipekMezey
};

template <typename Backend>
class Localizer {
public:
    struct Input {
        const Tensor<double, 2, Backend>& C_occ;          // (n_ao, n_occ)
        const Tensor<double, 2, Backend>& overlap;        // (n_ao, n_ao)
        const Tensor<double, 3, Backend>& dipole;         // (3, n_ao, n_ao) for Boys
        LocalizationMethod method;
        double convergence_threshold = 1e-8;
        int max_iterations = 1000;
    };
    
    struct Output {
        Tensor<double, 2, Backend> C_localized;           // (n_ao, n_occ)
        Tensor<double, 2, Backend> U;                     // unitary transform (n_occ, n_occ)
        int iterations;
        double gradient_norm;
        bool converged;
    };
    
    static Result<Output> Localize(const Input& input, ExecutionContext& ctx);
};

} // namespace qcx::correlation
```

Algorithm (Boys):

Compute AO dipole matrices in the occupied basis: μ_i = C^T · D · C (3 matrices, n_occ × n_occ)

Compute orbital variance: V = Σ_μ Σ_i ⟨i|μ|i⟩²

Iterate over pairs (i, j):

Compute the 2×2 Jacobi rotation angle θ that maximizes V

Apply rotation to C and dipole matrices

Repeat until gradient norm < threshold

Algorithm (Pipek-Mezey):

Compute Mulliken population matrices for each atom: Q_A = C^T · S_A · C (per atom)

Maximize Σ_A Σ_i [Q_A(i,i)]²

Same 2×2 Jacobi iteration

Decision (at kickoff): Implement both Boys and Pipek-Mezey. Boys is default (faster, simpler); Pipek-Mezey available for systems with diffuse basis sets where Boys fails. The choice is made per-run via input.

Tests:

Localized H2O orbitals: σ/π separation achieved

Boys: dipole moment preserved (orbital variance increases)

Pipek-Mezey: Mulliken charges concentrate on individual atoms

C60: localized to bond-like orbitals (sp² hybrids)

Unitary property: U^T · U = I

### 4.3 Task 3.3.3: Domain Builder (PAO/OSV)

**Owner:** Core developer
**Estimated time:** 4–5 days
**Priority:** Blocking
**Decision:** recorded at kickoff

Theory:

Projected Atomic Orbitals (PAOs):

For each atom A, take its AOs |μ_A⟩

Project out occupied space: |μ̃_A⟩ = (1 - P_occ) |μ_A⟩

These are non-orthogonal; orthonormalize within the atom's PAO space

A virtual domain for occupied orbital i is the union of PAOs from atoms close to i

Orbital-Specific Virtuals (OSVs):

For each occupied orbital i, diagonalize the virtual-virtual block of the Fock matrix in the PAO basis

Keep the lowest eigenvalues (most important virtuals for this occupied orbital)

Tighter domains than PAOs, but more expensive to build

Implementation:

```
// include/qcx/correlation/local/domain_builder.hpp

#pragma once

#include <qcx/error.hpp>
#include <qcx/memory/tensor.hpp>

namespace qcx::correlation {

enum class DomainType {
    ProjectedAtomicOrbitals,
    OrbitalSpecificVirtuals
};

struct VirtualDomain {
    std::vector<int> atom_indices;              // atoms in this domain
    Tensor<double, 2, CpuTag> C_domain;         // domain orbitals (n_ao, n_domain)
    double truncation_error;                    // estimated error from domain truncation
    int num_domain_orbitals;
};

template <typename Backend>
class DomainBuilder {
public:
    struct Input {
        const Tensor<double, 2, Backend>& C_occ_localized;   // localized occupied
        const Tensor<double, 2, Backend>& C_virt;            // canonical virtuals
        const Tensor<double, 2, Backend>& overlap;           // AO overlap
        const Molecule& molecule;
        DomainType domain_type = DomainType::ProjectedAtomicOrbitals;
        double ivo_threshold = 1e-4;                          // from accuracy preset
        double distance_threshold = 3.0;                      // bohr, for initial selection
    };
    
    struct Output {
        std::vector<VirtualDomain> domains;     // one per occupied orbital
        double total_truncation_error;
    };
    
    static Result<Output> BuildDomains(const Input& input, ExecutionContext& ctx);
};

} // namespace qcx::correlation
```

Algorithm (PAO):

For each atom A:

Extract its AOs: indices from molecule atom-basis mapping

Form P_occ = C_occ · C_occ^T · S

Project: C_PAO = (1 - P_occ) · C_AO(A)

Orthonormalize: C_PAO = C_PAO · (C_PAO^T · S · C_PAO)^{-1/2}

For each occupied orbital i (localized):

Compute overlap with PAOs on each atom: O_iA = C_occ^T · S · C_PAO(A)

Select atoms where max overlap > threshold

Collect PAOs from selected atoms → domain

Estimate truncation error: 1 - Σ_{a ∈ domain} |⟨i|a⟩|²

Decision (at kickoff): Implement PAOs first (simpler, faster). OSVs are deferred to Phase 7 (they're an optimization, not a correctness requirement).

### 4.4 Task 3.3.4: Pair-List Builder

**Owner:** Core developer
**Estimated time:** 2–3 days
**Priority:** Blocking
**Decision:** recorded at kickoff

Theory:

With localized occupied orbitals, electron pairs (i, j) have decaying importance with distance. The pair list determines which pairs are "strong" (computed exactly) vs "weak" (approximated or neglected).

Implementation:

```
// include/qcx/correlation/local/pair_list.hpp

#pragma once

#include <qcx/error.hpp>
#include <vector>

namespace qcx::correlation {

struct OrbitalPair {
    int i, j;                       // occupied orbital indices
    double pair_strength;           // estimated contribution
    double distance;                // orbital centroid distance
    bool is_strong_pair;
};

class PairListBuilder {
public:
    struct Input {
        const Tensor<double, 2, CpuTag>& C_occ_localized;
        const Tensor<double, 2, CpuTag>& overlap;
        const Molecule& molecule;
        double pair_cutoff = 1e-5;              // from accuracy preset
        double distance_cutoff = 5.0;           // bohr
    };
    
    struct Output {
        std::vector<OrbitalPair> strong_pairs;
        std::vector<OrbitalPair> weak_pairs;
        int num_strong;
        int num_weak;
        int num_neglected;
    };
    
    static Result<Output> BuildPairList(const Input& input, ExecutionContext& ctx);
};

} // namespace qcx::correlation
```

Algorithm:

Compute orbital centroids: r_i = ⟨i|r|i⟩

Compute pair distances: d_ij = |r_i - r_j|

For each pair (i, j):

If d_ij < distance_cutoff: strong pair (if also passes overlap criterion)

Else if overlap integral < pair_cutoff: weak pair

Else: neglected

Pair strength estimate: s_ij = max_a,b |(ia|jb)| / Δ_ij^ab (approximate from domain)

Decision (at kickoff): Distance-based screening is primary; overlap-based is secondary validation. Strong pairs are computed with full domains; weak pairs use smaller domains or are neglected (documented accuracy impact).

### 4.5 Task 3.3.5: Laplace-MP2 Energy Engine

**Owner:** Core developer
**Estimated time:** 5–7 days
**Priority:** Blocking
**Decision:** recorded at kickoff

Implementation:

```
// include/qcx/correlation/mp2/laplace_mp2.hpp

#pragma once

#include <qcx/correlation/local/localization.hpp>
#include <qcx/correlation/local/domain_builder.hpp>
#include <qcx/correlation/local/pair_list.hpp>
#include <qcx/correlation/mp2/laplace_quadrature.hpp>

namespace qcx::correlation {

template <typename Backend>
class LaplaceMp2Energy {
public:
    struct Input {
        const scf::RhfResult& scf_result;
        const RiIntegralProvider<Backend>& provider;
        CorrelationAccuracy accuracy;
        LocalizationMethod localization = LocalizationMethod::Boys;
        DomainType domain_type = DomainType::ProjectedAtomicOrbitals;
    };
    
    struct Output {
        double correlation_energy;
        double total_energy;
        LaplaceQuadrature quadrature;
        std::vector<OrbitalPair> pair_list;
        std::vector<VirtualDomain> domains;
        double coulomb_energy;
        double exchange_energy;
        // ... timing breakdown
    };
    
    static Result<Output> Compute(const Input& input, ExecutionContext& ctx);
};

} // namespace qcx::correlation
```

Algorithm (step-by-step):

Step 1: Localize occupied orbitals

Input: canonical occupied orbitals

Output: unitary transform U, localized orbitals C̃ = C · U

Step 2: Build pair list and domains

Only for occupied orbitals that survive pair screening

Domains built for each occupied orbital in strong pairs

Step 3: Build Laplace quadrature

Based on orbital energy range: Δ_min = min(ε_a - ε_i), Δ_max = max(ε_a - ε_i)

Use CorrelationAccuracy::laplace_points

Step 4: For each Laplace point t_α:

a. Form weighted MO integrals:

```
B_ia^P(α) = B_ia^P · e^{-(ε_i - ε_a) t_α / 2}
```

(element-wise scaling; cheap)

b. Coulomb term (no localization needed):

```
J_α = Σ_P [Σ_ia B_ia^P(α)]²
```

This is the dominant term; O(N^3) per Laplace point.

c. Exchange term (localized):

```
K_α = Σ_ij ∈ strong Σ_ab ∈ domains B_ia^P(α) B_jb^P(α)
```

Loop over strong pairs; contract within domains.

Step 5: Sum over Laplace points:

```
E_corr = Σ_α w_α (2·J_α - K_α)
```

Decision (at kickoff): The Coulomb term uses the density-fitting approach (O(N^3)). The exchange term uses the local-domain approach (O(N^2) for localized systems). For canonical (non-localized) calculations, the exchange term uses the full virtual space (falls back to Stage 3.2 algorithm).

### 4.6 Task 3.3.6: Symmetry/Sparsity Integration

**Owner:** Memory module developer + correlation developer
**Estimated time:** 2–3 days
**Priority:** Important
**Decision:** recorded at kickoff

Objective: Store Laplace-MP2 amplitudes as rank-4 Tensor with SymmetryPolicy = D2hSubgroup and SparsityPolicy = PairListSparse.

Implementation:

Define PairListSparse policy:

```
// in memory/tensor_sparsity.hpp
struct PairListSparse {
    std::vector<std::pair<int, int>> nonzero_pairs;  // (i, j) occupied pairs
    int total_blocks;                                 // total (i,j) pairs
    int nonzero_blocks;                               // strong pairs only
};
```

Extend Tensor to handle:

Symmetry-blocked storage (D2h)

Sparse block indices (pair list)

Contraction with rank-2/3 tensors

Decision (at kickoff): The PairListSparse policy is separate from the SymmetryPolicy. They compose: a tensor can be both symmetry-blocked and pair-sparse.

Tests:

Symmetry-unique block count matches group theory for D2h water

Sparsity pattern matches pair list (strong pairs only)

Contraction with RI integrals produces correct energy

Serialization preserves both symmetry and sparsity structure

## 7. Test Summary

CI requirements: Same as Stage 3.2, plus scaling benchmark documentation.

## 8. Performance Benchmarks

## 9. Gate Review Checklist

All 33 tests pass on all CI platforms
- [ ]
Kickoff decision recorded: minimax quadrature tables
- [ ]
Kickoff decision recorded: localization method choice
- [ ]
Kickoff decision recorded: PAO vs OSV decision
- [ ]
Kickoff decision recorded: pair-list screening criteria
- [ ]
Kickoff decision recorded: Laplace-MP2 algorithm structure
- [ ]
Kickoff decision recorded: symmetry/sparsity integration
- [ ]
Laplace-MP2 matches canonical RI-MP2 to 1e-6 (tight preset)
- [ ]
Scaling benchmark shows near-linear for alkane chain
- [ ]
Architecture doc §10.5 validated as "prototype satisfied"
- [ ]
docs/phase-3-scaling.md created with benchmark results
- [ ]
ASan clean
- [ ]
## 10. Risks and Mitigations

## 11. Open Questions for Gate Review

Is the distance_cutoff of 5.0 bohr too aggressive for weak pairs? (Proposal: make it configurable per accuracy preset)

Should OSVs be implemented now for tight domains? (Proposal: defer to Phase 7)

Should the exchange term use multipole approximation for weak pairs? (Proposal: defer to Phase 5)

## 12. Deliverables Summary

LaplaceQuadrature class with minimax tables

Localizer (Boys + Pipek-Mezey)

DomainBuilder (PAO)

PairListBuilder

LaplaceMp2Energy engine

PairListSparse sparsity policy for Tensor

33+ passing tests

Scaling benchmarks

Architecture doc §10.5 validation

Updated docs/phase-3-scaling.md

Stage 3.3 Completion: When Laplace-MP2 matches canonical RI-MP2 to preset accuracy and the scaling benchmark demonstrates near-linear behavior.

Next Stage: Stage 3.4 (SOS-MP2 Variants + Validation Suite) depends on this stage.
