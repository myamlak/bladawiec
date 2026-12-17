# Stage 5.4 Plan (Phase 5): CASPT2 / NEVPT2

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Internally contracted multireference perturbation theory (CASPT2 and NEVPT2).

Prerequisites
Stage 5.3 (CASSCF optimized orbitals and CI coefficients)

Phase 3 correlation (MP2 infrastructure)

Phase 4 response (CPHF/CPKS)

Detailed Work Plan
Week 1: CASPT2 Core
Day 1-2: Caspt2Solver implementation

cpp
// qcx/multireference/caspt2_solver.hpp
class Caspt2Solver {
public:
    // Factory
    static Result<std::unique_ptr<Caspt2Solver>> Create(
        const CasscfSolver& casscf,
        const Caspt2Options& options
    );
    
    // Compute CASPT2 energy correction
    Result<double> ComputeEnergy();
    
    // Multi-state CASPT2
    Result<std::vector<double>> ComputeMSEnergy();
    
    // Options
    struct Options {
        double level_shift = 0.0;        // Imaginary shift for intruder states
        double shift_type = 0;           // 0=real, 1=imaginary
        bool use_rs2 = false;            // RS2 variant (no intruder states)
        bool use_rs2c = false;           // RS2c variant (corrected)
        bool use_ionization = false;     // IP/EA variants
        int max_iterations = 50;
        double tolerance = 1e-8;
    };
    
private:
    const CasscfSolver& casscf_;
    Options options_;
    
    // Internal contraction data
    struct InternalContraction {
        std::vector<Determinant> reference_dets;
        std::vector<double> reference_coeffs;
        std::vector<Determinant> external_dets;
        std::vector<double> perturbation_coeffs;
    };
    InternalContraction contraction_;
    
    // Computed results
    double e2_correction_;
    std::vector<double> ms_corrections_;
    bool converged_;
    
    // Helper functions
    Result<InternalContraction> BuildInternalContraction();
    Result<double> SolveFirstOrderWavefunction();
    Result<double> ComputeSecondOrderEnergy();
    Result<void> ApplyLevelShift();
};
Day 3-4: First-order wavefunction construction

cpp
// qcx/multireference/caspt2_wavefunction.hpp
class Caspt2Wavefunction {
public:
    // Build first-order wavefunction
    static Result<InternalContraction> BuildFirstOrder(
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active,
        const Caspt2Options& options
    );
    
    // Internally contracted basis
    static Result<std::vector<Determinant>> BuildICBasis(
        const DeterminantSpace& reference_space,
        const ActiveSpace& active
    );
    
    // Excitation classes (single/double)
    static Result<std::vector<Determinant>> GenerateExcitations(
        const Determinant& reference,
        int excitation_level,
        const ActiveSpace& active
    );
    
    // External space generation
    static Result<DeterminantSpace> GenerateExternalSpace(
        const DeterminantSpace& reference_space,
        const ActiveSpace& active,
        const Caspt2Options& options
    );
};
Day 5: Intruder state handling

cpp
// qcx/multireference/intruder_handler.hpp
class IntruderHandler {
public:
    // Level shifting (real or imaginary)
    static Result<double> ApplyLevelShift(
        const Matrix& hamiltonian,
        const Vector& coefficients,
        double level_shift,
        double shift_type = 0  // 0=real, 1=imaginary
    );
    
    // Intruder state detection
    static Result<std::vector<int>> DetectIntruderStates(
        const Matrix& hamiltonian,
        double threshold = 0.01
    );
    
    // RS2/RS2c handling (no intruder states)
    static Result<double> ComputeRS2(
        const Matrix& hamiltonian,
        const Vector& coefficients
    );
    
    // IP/EA variants for states with different charge
    static Result<double> ComputeIPCASPT2(
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active
    );
};
Week 2: NEVPT2
Day 6-7: Nevpt2Solver implementation

cpp
// qcx/multireference/nevpt2_solver.hpp
class Nevpt2Solver {
public:
    // Factory
    static Result<std::unique_ptr<Nevpt2Solver>> Create(
        const CasscfSolver& casscf,
        const Nevpt2Options& options
    );
    
    // Compute NEVPT2 energy correction
    Result<double> ComputeEnergy();
    
    // Options
    struct Options {
        bool strongly_contracted = true;   // SC-NEVPT2 (default)
        bool partially_contracted = false; // PC-NEVPT2
        bool use_perturbative = false;      // Perturbative NEVPT2
        double tolerance = 1e-8;
    };
    
private:
    const CasscfSolver& casscf_;
    Options options_;
    
    // NEVPT2 specific
    struct Nevpt2Data {
        // Eight classes of contributions
        double e2_single_occ_occ;   // Single excitation from occupied
        double e2_single_vir_vir;   // Single excitation to virtual
        double e2_double_occ_occ;   // Double excitation from occupied
        double e2_double_vir_vir;   // Double excitation to virtual
        double e2_single_occ_vir;   // Single from occupied to virtual
        double e2_double_occ_vir;   // Double from occupied to virtual
        double e2_single_occ_occ_vir; // Single from occ to occ + vir
        double e2_double_occ_vir_vir; // Double from occ + vir to vir
    };
    Nevpt2Data contributions_;
    double total_correction_;
    
    // Helper functions
    Result<Nevpt2Data> ComputeContributions();
    Result<double> ComputeContributionSC(int class_index);
    Result<double> ComputeContributionPC(int class_index);
};
Day 8-9: NEVPT2 contributions

cpp
// qcx/multireference/nevpt2_contributions.hpp
class Nevpt2Contributions {
public:
    // Strongly contracted (SC) contributions
    static Result<double> ComputeSCContribution(
        int class_index,
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active
    );
    
    // Partially contracted (PC) contributions
    static Result<double> ComputePCContribution(
        int class_index,
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active
    );
    
    // Compute density matrices needed for NEVPT2
    static Result<NEVPT2DensityMatrices> ComputeDensityMatrices(
        const Vector& ci_coeffs,
        const DeterminantSpace& space
    );
    
    // NEVPT2 density matrices
    struct DensityMatrices {
        Matrix gamma1;    // 1-electron density
        Tensor4D gamma2;  // 2-electron density
        Matrix gamma1_act; // 1-electron active density
        Tensor4D gamma2_act; // 2-electron active density
    };
};
Day 10: Multi-state NEVPT2

cpp
// qcx/multireference/ms_nevpt2.hpp
class MsNevpt2 {
public:
    // Multi-state NEVPT2
    static Result<std::vector<double>> ComputeMSNEVPT2(
        const StateAveragedCasscf& sacasscf,
        const std::vector<double>& weights,
        const Nevpt2Options& options
    );
    
    // State-specific NEVPT2 (for comparison)
    static Result<double> ComputeStateSpecific(
        const CasscfSolver& casscf,
        int state_index,
        const Nevpt2Options& options
    );
    
private:
    // Effective Hamiltonian for MS-NEVPT2
    static Result<Matrix> BuildEffectiveHamiltonian(
        const std::vector<CasscfSolver>& states,
        const Nevpt2Options& options
    );
};
Week 3: Testing and Validation
Day 11-12: CASPT2 tests

CASPT2 for H2O vs. pyscf

CASPT2 intruder state handling (level shift)

CASPT2 vs. NEVPT2 for small systems

MS-CASPT2 for H2O excited states

Day 13-14: NEVPT2 tests

NEVPT2 for H2O vs. pyscf

SC-NEVPT2 vs. PC-NEVPT2 comparison

NEVPT2 for benzene (larger active space)

MS-NEVPT2 for H2O excited states

Day 15: Integration and documentation

CASPT2/NEVPT2 driver integration

Checkpoint/restart for perturbation calculations

Documentation (theory + examples)

Deliverables Checklist
□ Caspt2Solver (internally contracted CASPT2)
□ Level shifting (intruder state handling)
□ RS2/RS2c variants
□ IP/EA-CASPT2 variants
□ Nevpt2Solver (SC + PC variants)
□ NEVPT2 contributions (all 8 classes)
□ MS-CASPT2 and MS-NEVPT2
□ Density matrix computation for NEVPT2
□ Unit tests (CASPT2, NEVPT2)
□ Integration tests vs. pyscf
□ Checkpoint/restart
□ Documentation
Acceptance Criteria
CASPT2 energy matches pyscf to 1e-6 for H2O CAS(2,2)

NEVPT2 energy matches pyscf to 1e-6 for H2O CAS(2,2)

CASPT2 and NEVPT2 agree to within 1e-5 for small systems

MS-CASPT2 correctly handles multiple states with correct ordering

SC-NEVPT2 and PC-NEVPT2 agree for well-behaved systems

All tests pass on all platforms

Perturbation theory integrated with CASSCF driver
