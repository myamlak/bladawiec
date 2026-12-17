# Stage 5.6 Plan (Phase 5): THC/LSDF and Reduced-Scaling QFMM

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Tensor hypercontraction (THC) and least-squares density fitting (LSDF) for reduced-scaling multireference, plus QFMM for F12 integrals.

Prerequisites
Phase 2 QFMM implementation

Phase 3 RI infrastructure

Stage 5.4 (CASPT2/NEVPT2)

Detailed Work Plan
Week 1: THC Implementation
Day 1-2: THC core classes

cpp
// qcx/integrals/thc.hpp
class THCIntegrals {
public:
    // Factory
    static Result<std::unique_ptr<THCIntegrals>> Create(
        const Tensor4D& eri,
        const THCParams& params
    );
    
    // Compute THC factors
    Result<void> ComputeFactors();
    
    // Reconstruct integrals
    Result<double> GetIntegral(int p, int q, int r, int s) const;
    Result<Tensor4D> ReconstructAll() const;
    
    // SVD-based decomposition
    Result<Matrix> DecomposeSVD(
        const Matrix& matrix,
        int rank,
        double tolerance
    );
    
    // Interpolative separable density fitting (ISDF)
    Result<Matrix> DecomposeISDF(
        const Matrix& density_matrix,
        int rank,
        double tolerance
    );
    
    // Accessors
    const Matrix& xFactors() const { return x_factors_; }
    const Matrix& auxiliary() const { return auxiliary_; }
    int rank() const { return rank_; }
    
    // Options
    struct Params {
        double tolerance = 1e-8;
        int max_rank = 0;  // 0 = auto
        bool use_svd = true;  // Use SVD vs. randomized
        bool use_isdf = false; // Use ISDF instead of SVD
    };
    
private:
    Tensor4D original_eri_;
    Matrix x_factors_;      // X_pμ factors (N × Rank)
    Matrix auxiliary_;      // Auxiliary basis
    int rank_;
    Params params_;
    
    // Decomposition methods
    Result<Matrix> ComputeSVDDecomposition(
        const Tensor4D& eri,
        int rank
    );
    
    Result<Matrix> ComputeISDFDecomposition(
        const Tensor4D& eri,
        int rank
    );
};
Day 3-4: THC integral transformation

cpp
// qcx/integrals/thc_transform.hpp
class THCTransform {
public:
    // Transform MO integrals to THC representation
    static Result<THCIntegrals> TransformToTHC(
        const Matrix& mo_coeffs,
        const Tensor4D& eri_ao,
        const THCParams& params
    );
    
    // Transform integrals for CASPT2
    static Result<THCIntegrals> TransformToTHC_CASPT2(
        const Matrix& mo_coeffs,
        const Tensor4D& eri_ao,
        const ActiveSpace& active,
        const THCParams& params
    );
    
    // Transform integrals for CCSD
    static Result<THCIntegrals> TransformToTHC_CCSD(
        const Matrix& mo_coeffs,
        const Tensor4D& eri_ao,
        const THCParams& params
    );
    
    // Error estimates
    static Result<double> EstimateError(
        const THCIntegrals& thc,
        const Tensor4D& original,
        double tolerance
    );
    
    // Adaptive rank selection
    static Result<int> SelectRank(
        const Tensor4D& eri,
        double tolerance,
        int max_rank = 0
    );
};
Day 5: THC-based correlation methods

cpp
// qcx/correlation/thc_mp2.hpp
class THCMP2Solver {
public:
    // MP2 with THC integrals
    static Result<double> ComputeEnergy(
        const Matrix& mo_energies,
        const THCIntegrals& thc,
        const THCParams& params
    );
};

// qcx/correlation/thc_ccsd.hpp
class THCCCSDSolver {
public:
    // CCSD with THC integrals
    static Result<double> ComputeEnergy(
        const Matrix& mo_energies,
        const THCIntegrals& thc,
        const THCParams& params
    );
};

// qcx/multireference/thc_caspt2.hpp
class THCCASPT2Solver {
public:
    // CASPT2 with THC integrals
    static Result<double> ComputeEnergy(
        const CasscfSolver& casscf,
        const THCIntegrals& thc,
        const THCParams& params
    );
};
Week 2: LSDF Implementation
Day 6-7: LSDF core classes

cpp
// qcx/integrals/lsdf.hpp
class LSDFIntegrals {
public:
    // Factory
    static Result<std::unique_ptr<LSDFIntegrals>> Create(
        const Tensor4D& eri,
        const LSDFParams& params
    );
    
    // Compute LSDF factors
    Result<void> ComputeFactors();
    
    // Reconstruct integrals
    Result<double> GetIntegral(int p, int q, int r, int s) const;
    Result<Tensor4D> ReconstructAll() const;
    
    // Least-squares fitting
    Result<Matrix> Fit(
        const Matrix& target,
        const Matrix& basis,
        double tolerance
    );
    
    // Accessors
    const Matrix& fitting_coeffs() const { return coeffs_; }
    const Matrix& basis_functions() const { return basis_; }
    int rank() const { return rank_; }
    
    // Options
    struct Params {
        double tolerance = 1e-8;
        int max_rank = 0;
        bool use_cholesky = true;  // Cholesky vs. direct
        bool use_regularization = true;
        double regularization_parameter = 1e-10;
    };
    
private:
    Tensor4D original_eri_;
    Matrix coeffs_;         // Fitting coefficients
    Matrix basis_;          // Fitting basis
    int rank_;
    Params params_;
};
Day 8: LSDF integral transformation

cpp
// qcx/integrals/lsdf_transform.hpp
class LSDFTransform {
public:
    // Transform MO integrals to LSDF representation
    static Result<LSDFIntegrals> TransformToLSDF(
        const Matrix& mo_coeffs,
        const Tensor4D& eri_ao,
        const LSDFParams& params
    );
    
    // Transform with density fitting
    static Result<LSDFIntegrals> TransformWithDF(
        const Matrix& mo_coeffs,
        const Tensor4D& eri_ao,
        const BasisSet& aux_basis,
        const LSDFParams& params
    );
    
    // Error estimates
    static Result<double> EstimateError(
        const LSDFIntegrals& lsdf,
        const Tensor4D& original,
        double tolerance
    );
};
Day 9-10: LSDF-based correlation methods

cpp
// qcx/correlation/lsdf_mp2.hpp
class LSDFMP2Solver {
public:
    // MP2 with LSDF integrals
    static Result<double> ComputeEnergy(
        const Matrix& mo_energies,
        const LSDFIntegrals& lsdf,
        const LSDFParams& params
    );
};

// qcx/correlation/lsdf_ccsd.hpp
class LSDFCCSDSolver {
public:
    // CCSD with LSDF integrals
    static Result<double> ComputeEnergy(
        const Matrix& mo_energies,
        const LSDFIntegrals& lsdf,
        const LSDFParams& params
    );
};

// qcx/multireference/lsdf_caspt2.hpp
class LSDFCASPT2Solver {
public:
    // CASPT2 with LSDF integrals
    static Result<double> ComputeEnergy(
        const CasscfSolver& casscf,
        const LSDFIntegrals& lsdf,
        const LSDFParams& params
    );
};
Week 3: Testing and Validation
Day 11-12: THC and LSDF tests

THC vs. conventional integrals for H2O (small system)

LSDF vs. RI for H2O (error norms)

THC/LSDF accuracy vs. integral threshold

Adaptive rank selection for THC

Day 13-14: Reduced-scaling tests

THC-MP2 vs. conventional MP2 for benzene

LSDF-CCSD vs. conventional CCSD for benzene

Scaling tests: benzene → C60 (THC/DFT)

QFMM-F12 integrals vs. Rys quadrature

Day 15: Integration and documentation

THC/LSDF driver integration

Documentation (theory + examples)

Performance benchmarks

Deliverables Checklist
□ THCIntegrals (SVD and ISDF decomposition)
□ LSDFIntegrals (least-squares fitting)
□ Integral transformation to THC/LSDF
□ THC-MP2, THC-CCSD, THC-CASPT2
□ LSDF-MP2, LSDF-CCSD, LSDF-CASPT2
□ Adaptive rank selection
□ Error estimation
□ Unit tests (THC, LSDF vs. conventional)
□ Integration tests (benzene, C60)
□ Performance benchmarks
□ Documentation
Acceptance Criteria
THC error vs. conventional integrals < 1e-6 for H2O

LSDF error vs. RI < 1e-6 for H2O

THC-MP2 energy matches conventional MP2 to 1e-6 for benzene

LSDF-CCSD energy matches conventional CCSD to 1e-6 for benzene

THC/LSDF scaling is O(N³) vs. O(N⁴) for large systems

QFMM-F12 integrals match Rys quadrature to 1e-6

All tests pass on all platforms
