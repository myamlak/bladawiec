# Stage 5.7 Plan (Phase 5): DMRG Integration

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Density matrix renormalization group (DMRG) for large active spaces.

Prerequisites
Stage 5.1 (ActiveSpace, Hamiltonian)

Stage 5.3 (CASSCF)

linalg module (Davidson diagonalization)

Detailed Work Plan
Week 1: DMRG Core
Day 1-2: DmrgSolver implementation

cpp
// qcx/multireference/dmrg_solver.hpp
class DmrgSolver : public SolverInterface<DmrgSolver> {
public:
    // Factory
    static Result<std::unique_ptr<DmrgSolver>> Create(
        const ActiveSpace& active,
        const Hamiltonian& hamiltonian,
        const DmrgOptions& options
    );
    
    // SolverInterface implementation
    Result<double> ComputeEnergyImpl(const Hamiltonian&) override;
    Result<Vector> ComputeGradientImpl(const Hamiltonian&) override;
    Result<Properties> ComputePropertiesImpl(const Hamiltonian&) override;
    Result<void> SetStateImpl(const Vector& coeffs) override;
    Result<Vector> GetStateImpl() const override;
    
    // DMRG-specific
    Result<double> Optimize();
    Result<double> ComputeEnergyMPS();
    
    // Options
    struct Options {
        int max_bond_dimension = 1000;
        double energy_tolerance = 1e-10;
        double sweep_tolerance = 1e-6;
        int max_sweeps = 20;
        bool use_symmetry = true;    // Spin and spatial symmetry
        bool use_davidson = true;    // Davidson for block diagonalization
        bool use_compression = true;  // SVD compression
        int max_iterations = 1000;
    };
    
private:
    ActiveSpace active_space_;
    Hamiltonian hamiltonian_;
    Options options_;
    
    // MPS representation
    struct MPS {
        std::vector<Matrix> tensors;  // Each tensor has shape [d, m_left, m_right]
        std::vector<int> dimensions;  // Physical dimensions
        std::vector<int> bond_dims;   // Bond dimensions
    };
    MPS mps_;
    
    // MPO representation
    struct MPO {
        std::vector<Matrix> tensors;  // Each tensor has shape [d, d, m_left, m_right]
        std::vector<int> bond_dims;
    };
    MPO mpo_;
    
    // Helper functions
    Result<MPO> BuildMPO();
    Result<void> InitializeMPS();
    Result<void> SweepLeftToRight();
    Result<void> SweepRightToLeft();
    Result<double> ComputeLocalEnergy();
    Result<void> CompressMPS();
};
Day 3-4: MPO construction

cpp
// qcx/multireference/dmrg_mpo.hpp
class DMRGMPO {
public:
    // Build MPO from Hamiltonian
    static Result<MPO> BuildMPO(
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active,
        const DmrgOptions& options
    );
    
    // MPO for specific operators
    static Result<MPO> BuildOneBodyMPO(
        const Matrix& one_body_ints,
        const ActiveSpace& active
    );
    
    static Result<MPO> BuildTwoBodyMPO(
        const Tensor4D& two_body_ints,
        const ActiveSpace& active
    );
    
    // Compression
    static Result<MPO> CompressMPO(
        const MPO& mpo,
        double tolerance
    );
    
private:
    // Product operator basis
    static std::vector<Matrix> GenerateOperators(
        const ActiveSpace& active
    );
};
Day 5: MPS operations

cpp
// qcx/multireference/dmrg_mps.hpp
class DMRGMPS {
public:
    // Initialize MPS (random, canonical)
    static Result<MPS> InitializeCanonical(
        const ActiveSpace& active,
        int max_bond_dim
    );
    
    // MPS operations
    static Result<MPS> ApplyOperator(
        const MPS& mps,
        const MPO& mpo
    );
    
    static Result<double> InnerProduct(
        const MPS& left,
        const MPS& right
    );
    
    static Result<void> CompressMPS(
        MPS& mps,
        double tolerance,
        int max_bond_dim
    );
    
    static Result<void> CanonicalizeMPS(
        MPS& mps,
        int center_site = -1
    );
    
    // Expectation values
    static Result<double> ExpectationValue(
        const MPS& mps,
        const MPO& operator_mpo
    );
};
Week 2: Symmetry-Adapted DMRG
Day 6-7: Symmetry-adapted DMRG

cpp
// qcx/multireference/dmrg_symmetry.hpp
class SymmetryAdaptedDMRG {
public:
    // Build symmetry-adapted MPS
    static Result<MPS> BuildSymmetryMPS(
        const ActiveSpace& active,
        const Symmetry& symmetry,
        int max_bond_dim
    );
    
    // Symmetry-preserving operations
    static Result<MPS> ApplySymmetry(
        const MPS& mps,
        const SymmetryOperation& op
    );
    
    static Result<MPO> BuildSymmetryMPO(
        const Hamiltonian& hamiltonian,
        const Symmetry& symmetry
    );
    
    static Result<MPS> ProjectSymmetry(
        const MPS& mps,
        const Symmetry& symmetry,
        int target_irrep
    );
    
    // Spin symmetry (SU(2))
    static Result<MPS> BuildSpinSymmetryMPS(
        const ActiveSpace& active,
        int total_spin,  // 2S
        int max_bond_dim
    );
};
Day 8: DMRG-CASSCF

cpp
// qcx/multireference/dmrg_casscf.hpp
class DMRGCASSCF {
public:
    // Factory
    static Result<std::unique_ptr<DMRGCASSCF>> Create(
        const Molecule& molecule,
        const BasisSet& basis,
        const ActiveSpace& active,
        const DmrgOptions& options
    );
    
    // Optimize orbitals with DMRG
    Result<double> Optimize();
    
    // Access
    const Matrix& moCoefficients() const { return mo_coeffs_; }
    const MPS& mps() const { return mps_; }
    double energy() const { return energy_; }
    
private:
    Molecule molecule_;
    BasisSet basis_;
    ActiveSpace active_;
    DmrgOptions options_;
    
    Matrix mo_coeffs_;
    MPS mps_;
    double energy_;
    
    // Helper functions
    Result<void> OptimizeCI();       // DMRG optimization
    Result<void> OptimizeOrbitals(); // Orbital rotations (CASSCF style)
    Result<void> ComputeGradient();
};
Day 9-10: DMRG-CASPT2

cpp
// qcx/multireference/dmrg_caspt2.hpp
class DMRGCASPT2 {
public:
    // Factory
    static Result<std::unique_ptr<DMRGCASPT2>> Create(
        const DMRGCASSCF& dmrg_casscf,
        const Caspt2Options& options
    );
    
    // Compute DMRG-CASPT2 energy
    Result<double> ComputeEnergy();
    
    // Multi-state DMRG-CASPT2
    Result<std::vector<double>> ComputeMSEnergy();
    
private:
    const DMRGCASSCF& dmrg_casscf_;
    Caspt2Options options_;
    
    // DMRG-specific perturbation
    Result<double> ComputeSecondOrder();
    Result<double> ComputePT2Correction();
};
Week 3: Testing and Validation
Day 11-12: DMRG tests

DMRG vs. FCI for H2O CAS(2,2)

DMRG vs. FCI for benzene CAS(6,6)

DMRG convergence vs. bond dimension

Symmetry-adapted DMRG (spin and spatial)

Day 13-14: DMRG-CASSCF and DMRG-CASPT2 tests

DMRG-CASSCF vs. CASSCF for small systems

DMRG-CASPT2 vs. CASPT2 for small systems

Scaling: trans-polyacetylene (C8H10)

Entanglement entropy as diagnostic

Day 15: Integration and documentation

DMRG driver integration

Documentation (theory + examples)

Performance benchmarks

Deliverables Checklist
□ DmrgSolver (MPS/MPO implementation)
□ MPO construction from Hamiltonian
□ MPS operations (apply, contract, compress)
□ Symmetry-adapted DMRG
□ DMRGCASSCF (orbital optimization)
□ DMRGCASPT2 (perturbation theory)
□ Unit tests (DMRG vs. FCI)
□ Integration tests (DMRG-CASSCF, DMRG-CASPT2)
□ Scaling benchmarks
□ Documentation
Acceptance Criteria
DMRG energy matches FCI to 1e-8 for H2O CAS(2,2)

DMRG converges with bond dimension 100 for benzene CAS(6,6)

DMRG-CASSCF matches CASSCF to 1e-6 for H2O

DMRG-CASPT2 matches CASPT2 to 1e-6 for H2O

DMRG scales to active spaces with 20+ orbitals

All tests pass on all platforms
