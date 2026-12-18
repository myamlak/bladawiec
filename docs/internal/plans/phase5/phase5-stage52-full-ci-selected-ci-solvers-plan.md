# Stage 5.2 Plan (Phase 5): Full CI and Selected-CI Solvers

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Working FCI (full configuration interaction) within active spaces, with selected-CI as the large-space fallback.

Prerequisites
Stage 5.1 (ActiveSpace, SolverInterface, Hamiltonian)

linalg module (Davidson diagonalization)

memory module (DeviceBuffer for large vectors)

Detailed Work Plan
Week 1: FCI Solver
Day 1-2: FciSolver implementation

cpp
// qcx/multireference/fci_solver.hpp
class FciSolver : public SolverInterface<FciSolver> {
public:
    // Factory
    static Result<std::unique_ptr<FciSolver>> Create(
        const ActiveSpace& active,
        const Hamiltonian& hamiltonian
    );
    
    // SolverInterface implementation
    Result<double> ComputeEnergyImpl(const Hamiltonian&) override;
    Result<Vector> ComputeGradientImpl(const Hamiltonian&) override;
    Result<Properties> ComputePropertiesImpl(const Hamiltonian&) override;
    Result<void> SetStateImpl(const Vector& coeffs) override;
    Result<Vector> GetStateImpl() const override;
    
    // FCI-specific
    Result<double> ComputeGroundState();
    Result<double> ComputeExcitedState(int state_index);
    
    // Davidson diagonalization (matrix-free)
    Result<Vector> Davidson(int n_states, double tolerance = 1e-10);
    
private:
    ActiveSpace active_space_;
    Hamiltonian hamiltonian_;
    DeterminantSpace determinant_space_;
    Vector coefficients_;
    Vector eigenvalues_;
    std::vector<Vector> eigenvectors_;
    
    // Precomputed connectivity for efficiency
    struct Connectivity {
        std::vector<std::vector<size_t>> excitations;  // determinant index -> connected determinants
        std::vector<std::vector<double>> integrals;    // corresponding integrals
    };
    Connectivity connectivity_;
};
Day 3-4: Sigma vector computation (σ = H * C)

cpp
// qcx/multireference/sigma_computer.hpp
class SigmaComputer {
public:
    // Direct CI sigma vector (matrix-free)
    static Result<Vector> ComputeSigma(
        const Vector& coefficients,
        const Hamiltonian& hamiltonian,
        const DeterminantSpace& space
    );
    
    // Optimized with precomputed connectivity
    static Result<Vector> ComputeSigmaFast(
        const Vector& coefficients,
        const FciSolver::Connectivity& connectivity
    );
    
    // GPU-accelerated sigma (if CUDA available)
    static Result<Vector> ComputeSigmaGPU(
        const Vector& coefficients,
        const Hamiltonian& hamiltonian,
        const DeterminantSpace& space
    );
};
Day 5: Spin-adapted FCI (CSF basis)

cpp
// qcx/multireference/csf_fci_solver.hpp
class CsfFciSolver : public SolverInterface<CsfFciSolver> {
public:
    // Factory from CSF space
    static Result<std::unique_ptr<CsfFciSolver>> Create(
        const ActiveSpace& active,
        const Hamiltonian& hamiltonian,
        const std::vector<CSF>& csf_basis
    );
    
    // SolverInterface implementation
    Result<double> ComputeEnergyImpl(const Hamiltonian&) override;
    Result<Vector> ComputeGradientImpl(const Hamiltonian&) override;
    Result<Properties> ComputePropertiesImpl(const Hamiltonian&) override;
    Result<void> SetStateImpl(const Vector& coeffs) override;
    Result<Vector> GetStateImpl() const override;
    
    // Spin-adapted sigma via GUGA (graphical unitary group approach)
    Result<Vector> ComputeSigmaGUGA(const Vector& coefficients);
    
private:
    ActiveSpace active_space_;
    std::vector<CSF> csf_basis_;
    Hamiltonian hamiltonian_;
    Vector coefficients_;
    Vector eigenvalues_;
    
    // GUGA graph
    class GUGA;  // Implementation details
    std::unique_ptr<GUGA> guga_;
};
Week 2: Selected-CI Solver
Day 6-7: SelectedCiSolver (CIPSI)

cpp
// qcx/multireference/selected_ci_solver.hpp
class SelectedCiSolver : public SolverInterface<SelectedCiSolver> {
public:
    // Factory
    static Result<std::unique_ptr<SelectedCiSolver>> Create(
        const ActiveSpace& active,
        const Hamiltonian& hamiltonian,
        const SelectedCiOptions& options
    );
    
    // SolverInterface implementation
    Result<double> ComputeEnergyImpl(const Hamiltonian&) override;
    Result<Vector> ComputeGradientImpl(const Hamiltonian&) override;
    Result<Properties> ComputePropertiesImpl(const Hamiltonian&) override;
    Result<void> SetStateImpl(const Vector& coeffs) override;
    Result<Vector> GetStateImpl() const override;
    
    // CIPSI iteration
    Result<double> Iterate();
    
    // Selection criteria
    Result<void> SelectDeterminants(double threshold);
    Result<double> ComputePT2Correction();
    
    // Options
    struct Options {
        int max_determinants = 100000;
        double selection_threshold = 1e-5;
        double pt2_threshold = 1e-4;
        int max_iterations = 100;
    };
    
private:
    ActiveSpace active_space_;
    Hamiltonian hamiltonian_;
    Options options_;
    
    DeterminantSpace variational_space_;
    std::vector<Determinant> external_space_;
    Vector variational_coeffs_;
    double variational_energy_;
    double pt2_correction_;
    
    // Selection loop
    Result<void> SelectNewDeterminants();
    Result<void> DiagonalizeVariationalSpace();
    Result<double> ComputeSecondOrderCorrection();
};
Day 8: Determinant selection algorithm

cpp
// qcx/multireference/determinant_selector.hpp
class DeterminantSelector {
public:
    // CIPSI selection: |⟨Φ|H|Ψ⟩|^2 / (E0 - EΦ) > threshold
    static Result<std::vector<Determinant>> SelectCIPSI(
        const Vector& coefficients,
        const Hamiltonian& hamiltonian,
        const DeterminantSpace& current_space,
        double threshold,
        int max_new_determinants = 1000
    );
    
    // Heat-bath CI selection
    static Result<std::vector<Determinant>> SelectHeatBath(
        const Vector& coefficients,
        const Hamiltonian& hamiltonian,
        const DeterminantSpace& current_space,
        double threshold,
        int max_new_determinants = 1000
    );
    
    // Screening via integral thresholds
    static Result<std::vector<Determinant>> SelectScreened(
        const Vector& coefficients,
        const Hamiltonian& hamiltonian,
        const DeterminantSpace& current_space,
        double integral_threshold,
        int max_new_determinants = 1000
    );
};
Day 9-10: PT2 correction computation

cpp
// qcx/multireference/pt2_correction.hpp
class Pt2Corrector {
public:
    // Epstein-Nesbet PT2
    static Result<double> ComputeENPT2(
        const Vector& coefficients,
        const Hamiltonian& hamiltonian,
        const DeterminantSpace& variational_space,
        const std::vector<Determinant>& external_determinants,
        double threshold = 1e-10
    );
    
    // CASPT2-style PT2 (intruder state aware)
    static Result<double> ComputeCASPT2Style(
        const Vector& coefficients,
        const Hamiltonian& hamiltonian,
        const DeterminantSpace& variational_space,
        const std::vector<Determinant>& external_determinants,
        double level_shift = 0.0
    );
    
    // Multi-reference PT2 (for state averaging)
    static Result<std::vector<double>> ComputeMRPT2(
        const std::vector<Vector>& states,
        const Hamiltonian& hamiltonian,
        const DeterminantSpace& variational_space,
        const std::vector<Determinant>& external_determinants
    );
};
Week 3: Testing and Validation
Day 11-12: FCI tests

FCI vs. pyscf for H2O CAS(2,2), benzene CAS(6,6)

FCI excited states vs. pyscf

FCI vs. CSF-FCI (spin-adapted) for small systems

Davidson diagonalization convergence

Day 13-14: Selected-CI tests

Selected-CI convergence to FCI for H2O CAS(2,2)

Selected-CI PT2 correction accuracy

Scaling tests: LiH CAS(4,4) → CAS(8,8)

CIPSI selection vs. heat-bath CI selection

Day 15: Performance benchmarks

FCI for benzene CAS(6,6) (1225 determinants)

Selected-CI for benzene CAS(6,6) (convergence)

GPU sigma vs. CPU sigma (if CUDA available)

Deliverables Checklist
□ FciSolver with Davidson diagonalization
□ SigmaComputer (CPU + GPU)
□ CsfFciSolver with GUGA (spin adaptation)
□ SelectedCiSolver with CIPSI
□ DeterminantSelector (CIPSI, heat-bath, screened)
□ Pt2Corrector (ENPT2, CASPT2-style)
□ Unit tests (FCI, selected-CI, PT2)
□ Integration tests (H2O, benzene vs. pyscf)
□ Performance benchmarks
□ Checkpoint/restart for selected-CI
□ Documentation (FCI, selected-CI, PT2)
Acceptance Criteria
FCI energy matches pyscf to 1e-8 for H2O CAS(2,2)

Selected-CI converges to FCI for H2O CAS(2,2) within 1e-6

PT2 correction improves selected-CI energy to within 1e-5 of FCI

Selected-CI scales to 100,000+ determinants for benzene CAS(6,6)

GPU sigma (if available) is faster than CPU sigma for large spaces

All tests pass on all platforms
