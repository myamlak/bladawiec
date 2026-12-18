# Stage 5.5 Plan (Phase 5): F12 Explicit Correlation

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
F12 explicitly correlated methods (MP2-F12, CCSD-F12, CASPT2-F12).

Prerequisites
Stage 5.4 (CASPT2/NEVPT2)

Phase 3 correlation (MP2, CCSD)

Phase 2 QFMM (for geminal integrals)

Detailed Work Plan
Week 1: F12 Infrastructure
Day 1-2: F12 core classes

cpp
// qcx/correlation/f12/f12_core.hpp
class F12Hamiltonian {
public:
    // Constructor with basis set
    static Result<std::unique_ptr<F12Hamiltonian>> Create(
        const BasisSet& basis,
        const BasisSet& aux_basis,
        const F12Options& options
    );
    
    // F12 integrals
    Result<Tensor4D> ComputeF12Integrals(
        const Matrix& mo_coeffs,
        const std::vector<int>& orbital_indices
    );
    
    // Commutator integrals
    Result<Tensor4D> ComputeCommutatorIntegrals(
        const Matrix& mo_coeffs,
        const std::vector<int>& orbital_indices
    );
    
    // S† resolution (from CABS)
    Result<Matrix> ComputeSResolution(
        const Matrix& mo_coeffs,
        const std::vector<int>& orbital_indices
    );
    
    // Options
    struct Options {
        enum Ansatz { kAnsatz1, kAnsatz2, kAnsatz3 };
        Ansatz ansatz = kAnsatz2;  // Most common
        double geminal_exponent = 1.0;  // Slater exponent for F12
        bool use_stg = true;  // Slater-type geminal vs. linear r12
        bool use_cabs = true;  // CABS resolution
    };
    
private:
    BasisSet basis_;
    BasisSet aux_basis_;
    F12Options options_;
    
    // QFMM for far-field integrals
    std::unique_ptr<QFMM> qfmm_;
    
    // Precomputed integrals
    std::unordered_map<std::tuple<int,int,int,int>, Tensor4D> integral_cache_;
};
Day 3-4: F12 basis set management

cpp
// qcx/correlation/f12/f12_basis.hpp
class F12BasisSet {
public:
    // Factory
    static Result<std::unique_ptr<F12BasisSet>> Create(
        const BasisSet& orbital_basis,
        const BasisSet& auxiliary_basis,
        const F12Options& options
    );
    
    // CABS generation
    Result<BasisSet> GenerateCABS() const;
    
    // Geminal basis functions
    Result<std::vector<GaussianFunction>> GenerateGeminalBasis() const;
    
    // Auxiliary matching
    Result<std::vector<int>> MatchAuxiliary(
        const std::vector<int>& orbital_indices
    ) const;
    
    // Accessors
    const BasisSet& cabs() const { return cabs_; }
    const BasisSet& geminal() const { return geminal_; }
    
private:
    BasisSet cabs_;      // Complementary auxiliary basis set
    BasisSet geminal_;   // Geminal basis functions
    BasisSet aux_basis_; // Auxiliary basis
    
    // CABS construction
    static BasisSet BuildCABS(
        const BasisSet& orb_basis,
        const BasisSet& aux_basis
    );
    
    // Geminal basis construction
    static BasisSet BuildGeminalBasis(
        const BasisSet& orb_basis,
        double exponent
    );
};
Day 5: F12 decorator pattern

cpp
// qcx/correlation/f12/f12_decorator.hpp
class F12Decorator {
public:
    // Generic decorator for any correlation method
    template<typename Method>
    static Result<double> Decorate(
        Method& method,
        const F12Hamiltonian& f12_hamiltonian,
        const F12Options& options
    );
    
    // Individual contributions
    static Result<double> ComputeDeltaE(
        const Vector& mo_energies,
        const Matrix& mo_coeffs,
        const F12Hamiltonian& f12_hamiltonian,
        const F12Options& options
    );
    
    // F12 correction components
    struct F12Correction {
        double e2_direct;      // Direct term
        double e2_exchange;    // Exchange term
        double e2_commutator;  // Commutator term
        double e2_geminal;     // Geminal contribution
        double total_correction;
    };
    
    static Result<F12Correction> ComputeCorrection(
        const Matrix& mo_coeffs,
        const Vector& mo_energies,
        const F12Hamiltonian& f12_hamiltonian,
        const F12Options& options
    );
};
Week 2: Specific F12 Methods
Day 6-7: MP2-F12

cpp
// qcx/correlation/f12/mp2_f12.hpp
class MP2F12Solver {
public:
    // Factory
    static Result<std::unique_ptr<MP2F12Solver>> Create(
        const Molecule& molecule,
        const BasisSet& basis,
        const F12Options& options
    );
    
    // Compute MP2-F12 energy
    Result<double> ComputeEnergy();
    
    // Individual components
    Result<double> ComputeConventionalMP2();
    Result<double> ComputeF12Correction();
    
    // Options
    struct Options {
        bool use_ri = true;           // RI-MP2
        bool use_f12 = true;          // F12 correction
        bool use_fixed_amplitude = true; // Fixed-amplitude approximation
        double geminal_exponent = 1.0;
    };
    
private:
    Molecule molecule_;
    BasisSet basis_;
    Options options_;
    
    // F12-specific
    std::unique_ptr<F12Hamiltonian> f12_hamiltonian_;
    std::unique_ptr<F12BasisSet> f12_basis_;
    
    // Results
    double mp2_energy_;
    double f12_correction_;
    double total_energy_;
};
Day 8: CCSD-F12

cpp
// qcx/correlation/f12/ccsd_f12.hpp
class CCSDF12Solver {
public:
    // Factory
    static Result<std::unique_ptr<CCSDF12Solver>> Create(
        const ScfResult& scf,
        const BasisSet& basis,
        const F12Options& options
    );
    
    // Compute CCSD-F12 energy
    Result<double> ComputeEnergy();
    
    // Options
    struct Options {
        bool use_ri = true;
        bool use_f12 = true;
        bool use_fixed_amplitude = true;
        bool use_commutator_approximation = false;
        double geminal_exponent = 1.0;
    };
    
private:
    ScfResult scf_;
    BasisSet basis_;
    Options options_;
    
    // F12 infrastructure
    std::unique_ptr<F12Hamiltonian> f12_hamiltonian_;
    std::unique_ptr<F12BasisSet> f12_basis_;
    
    // CCSD amplitudes
    std::vector<Tensor4D> t1_amplitudes_;
    std::vector<Tensor4D> t2_amplitudes_;
    std::vector<Tensor4D> t_f12_amplitudes_;  // F12-specific amplitudes
    
    // Helper functions
    Result<void> SolveAmplitudes();
    Result<double> ComputeF12Correction();
};
Day 9-10: CASPT2-F12 and NEVPT2-F12

cpp
// qcx/multireference/caspt2_f12.hpp
class CASPT2F12Solver {
public:
    // Factory
    static Result<std::unique_ptr<CASPT2F12Solver>> Create(
        const CasscfSolver& casscf,
        const F12Options& options
    );
    
    // Compute CASPT2-F12 energy
    Result<double> ComputeEnergy();
    
private:
    const CasscfSolver& casscf_;
    F12Options options_;
    
    // F12 infrastructure
    std::unique_ptr<F12Hamiltonian> f12_hamiltonian_;
    std::unique_ptr<F12BasisSet> f12_basis_;
    
    // CASPT2 results
    double caspt2_energy_;
    double f12_correction_;
};

// qcx/multireference/nevpt2_f12.hpp
class NEVPT2F12Solver {
public:
    // Similar to CASPT2-F12 but for NEVPT2
    static Result<std::unique_ptr<NEVPT2F12Solver>> Create(
        const CasscfSolver& casscf,
        const F12Options& options
    );
    
    Result<double> ComputeEnergy();
    
private:
    const CasscfSolver& casscf_;
    F12Options options_;
    
    std::unique_ptr<F12Hamiltonian> f12_hamiltonian_;
    std::unique_ptr<F12BasisSet> f12_basis_;
    
    double nevpt2_energy_;
    double f12_correction_;
};
Week 3: Testing and Validation
Day 11-12: MP2-F12 tests

MP2-F12 for H2O vs. reference (Molpro/ORCA)

Basis set convergence: cc-pVDZ-F12 → cc-pVTZ-F12

Fixed-amplitude vs. variable-amplitude approximation

Day 13-14: CCSD-F12 and CASPT2-F12 tests

CCSD-F12 for H2O vs. reference

CASPT2-F12 for H2O vs. reference

F12 correction magnitude vs. conventional method

Day 15: Integration and documentation

F12 driver integration

Documentation (theory + examples)

Performance benchmarks

Deliverables Checklist
□ F12Hamiltonian (integrals, commutator, resolution)
□ F12BasisSet (CABS, geminal basis)
□ F12Decorator (generic decorator pattern)
□ MP2F12Solver (MP2-F12)
□ CCSDF12Solver (CCSD-F12)
□ CASPT2F12Solver (CASPT2-F12)
□ NEVPT2F12Solver (NEVPT2-F12)
□ Unit tests (all F12 methods)
□ Integration tests vs. reference
□ Basis set convergence tests
□ Documentation
Acceptance Criteria
MP2-F12 energy matches reference to 1e-5 for H2O

CCSD-F12 energy matches reference to 1e-5 for H2O

CASPT2-F12 energy matches reference to 1e-5 for H2O

F12 correction improves basis set convergence (smaller basis → closer to CBS)

All tests pass on all platforms

F12 methods integrated with correlation driver
