# Stage 5.3 Plan (Phase 5): CASSCF Orbital Optimization

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Complete active space self-consistent field with stable orbital optimization.

Prerequisites
Stage 5.2 (FCI, selected-CI solvers)

Phase 1-2 SCF infrastructure (RHF/UHF)

Phase 4 response (for CPHF/CPKS response terms)

Detailed Work Plan
Week 1: CASSCF Core Infrastructure
Day 1-2: CasscfSolver implementation

cpp
// qcx/multireference/casscf_solver.hpp
class CasscfSolver : public SolverInterface<CasscfSolver> {
public:
    // Factory
    static Result<std::unique_ptr<CasscfSolver>> Create(
        const Molecule& molecule,
        const BasisSet& basis,
        const ActiveSpace& active,
        const CasscfOptions& options
    );
    
    // SolverInterface implementation
    Result<double> ComputeEnergyImpl(const Hamiltonian&) override;
    Result<Vector> ComputeGradientImpl(const Hamiltonian&) override;
    Result<Properties> ComputePropertiesImpl(const Hamiltonian&) override;
    Result<void> SetStateImpl(const Vector& coeffs) override;
    Result<Vector> GetStateImpl() const override;
    
    // CASSCF-specific
    Result<double> Optimize();
    Result<double> ComputeMCSCFEnergy();
    
    // Options
    struct Options {
        int max_iterations = 100;
        double energy_tolerance = 1e-10;
        double gradient_tolerance = 1e-6;
        double davidson_tolerance = 1e-10;
        
        bool use_super_ci = true;      // Super-CI vs. Newton-Raphson
        bool use_diis = true;
        int diis_history = 8;
        double level_shift = 0.0;
        double trust_radius = 0.1;
    };
    
private:
    Molecule molecule_;
    BasisSet basis_;
    ActiveSpace active_;
    Options options_;
    
    // Orbital spaces
    std::vector<int> frozen_occ_;      // frozen occupied orbitals
    std::vector<int> active_occ_;      // active occupied orbitals
    std::vector<int> virtual_occ_;     // virtual orbitals
    
    // Current state
    Matrix mo_coefficients_;
    Vector ci_coefficients_;
    double energy_;
    bool converged_;
    
    // Helper functions
    Result<void> ComputeInitialGuess();
    Result<void> OptimizeCI();
    Result<void> OptimizeOrbitals();
    Result<Matrix> ComputeOrbitalGradient();
};
Day 3-4: Orbital optimization algorithms

cpp
// qcx/multireference/orbital_optimizer.hpp
class OrbitalOptimizer {
public:
    // Super-CI method (Werner-Meyer)
    static Result<Matrix> OptimizeSuperCI(
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active,
        const CasscfOptions& options
    );
    
    // Newton-Raphson method (second-order)
    static Result<Matrix> OptimizeNewtonRaphson(
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active,
        const CasscfOptions& options
    );
    
    // DIIS acceleration (Pulay)
    static Result<Matrix> OptimizeDIIS(
        const std::vector<Matrix>& gradient_history,
        const std::vector<Matrix>& step_history,
        const CasscfOptions& options
    );
    
    // Trust-region Newton
    static Result<Matrix> OptimizeTrustRegion(
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active,
        const CasscfOptions& options
    );
};
Day 5: CI optimization within CASSCF

cpp
// qcx/multireference/ci_optimizer.hpp
class CiOptimizer {
public:
    // Optimize CI coefficients with current orbitals
    static Result<Vector> OptimizeCI(
        const Matrix& mo_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active,
        const CasscfOptions& options
    );
    
    // Compute CI gradient
    static Result<Vector> ComputeCIGradient(
        const Vector& ci_coeffs,
        const Matrix& mo_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active
    );
    
    // Compute CI Hessian (diagonal approximation)
    static Result<Matrix> ComputeCIHessian(
        const Vector& ci_coeffs,
        const Matrix& mo_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active
    );
};
Week 2: State-Averaged and RAS CASSCF
Day 6-7: StateAveragedCasscf

cpp
// qcx/multireference/state_averaged_casscf.hpp
class StateAveragedCasscf {
public:
    // Factory
    static Result<std::unique_ptr<StateAveragedCasscf>> Create(
        const Molecule& molecule,
        const BasisSet& basis,
        const ActiveSpace& active,
        const std::vector<double>& weights,  // state weights
        const CasscfOptions& options
    );
    
    // Optimize multiple states
    Result<std::vector<double>> Optimize();
    
    // Access states
    const std::vector<Vector>& ciCoefficients() const;
    const std::vector<double>& energies() const;
    const Matrix& moCoefficients() const;
    
    // State-specific properties
    Result<Properties> ComputeStateProperties(int state_index);
    Result<double> ComputeStateDipole(int state_index);
    Result<double> ComputeTransitionDipole(int state_i, int state_j);
    
private:
    // Same structure as CasscfSolver, but with multiple CI vectors
    std::vector<Vector> ci_coefficients_;
    std::vector<double> energies_;
    std::vector<double> weights_;
    
    // State-averaged Fock operator
    Matrix ComputeStateAveragedFock();
};
Day 8: RestrictedActiveSpace (RAS)

cpp
// qcx/multireference/ras_casscf.hpp
class RestrictedActiveSpace {
public:
    // RAS options
    struct RasOptions {
        int ras1_max_elec;  // maximum electrons in RAS1 (hole space)
        int ras2_elec;      // electrons in RAS2 (active space)
        int ras3_min_elec;  // minimum electrons in RAS3 (particle space)
        int ras1_size;      // number of RAS1 orbitals
        int ras2_size;      // number of RAS2 orbitals
        int ras3_size;      // number of RAS3 orbitals
    };
    
    // Factory
    static Result<std::unique_ptr<RestrictedActiveSpace>> Create(
        const Molecule& molecule,
        const BasisSet& basis,
        const RasOptions& ras_options,
        const CasscfOptions& options
    );
    
    // Similar interface to CasscfSolver
    Result<double> Optimize();
    const Matrix& moCoefficients() const;
    const Vector& ciCoefficients() const;
    
private:
    // RAS-specific determinant space generation
    DeterminantSpace GenerateRASSpace(const RasOptions& options);
};
Day 9-10: CASSCF gradient computation

cpp
// qcx/multireference/casscf_gradient.hpp
class CasscfGradient {
public:
    // Analytic gradient (Handy-Schaefer Z-vector)
    static Result<Vector> ComputeAnalyticGradient(
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active,
        const Molecule& molecule
    );
    
    // Numerical gradient (finite difference)
    static Result<Vector> ComputeNumericalGradient(
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active,
        const Molecule& molecule,
        double step_size = 1e-5
    );
    
    // Z-vector equation solve
    static Result<Vector> SolveZVector(
        const Matrix& mo_coeffs,
        const Vector& ci_coeffs,
        const Hamiltonian& hamiltonian,
        const ActiveSpace& active
    );
};
Week 3: Testing and Validation
Day 11-12: CASSCF tests

CASSCF(2,2) for H2O vs. pyscf

CASSCF(6,6) for benzene vs. pyscf (D6h symmetry preservation)

CASSCF(4,4) for O2 (triplet ground state)

Orbital optimization convergence

Day 13-14: State-averaged and RAS tests

SA-CASSCF(2,2) for H2O (2 states)

SA-CASSCF(6,6) for benzene (3 states)

RAS-CASSCF for ethylene (RAS(2,2,2))

Gradient tests: numerical vs. analytic for H2O CAS(2,2)

Day 15: Integration with rest of codebase

CASSCF driver integration

Checkpoint/restart for CASSCF

Documentation (theory + examples)

Deliverables Checklist
□ CasscfSolver (two-step orbital optimization)
□ OrbitalOptimizer (Super-CI, Newton-Raphson, DIIS)
□ CiOptimizer (CI within CASSCF)
□ StateAveragedCasscf (SA-CASSCF)
□ RestrictedActiveSpace (RAS-CASSCF)
□ CasscfGradient (analytic + numerical)
□ Unit tests (CASSCF, SA-CASSCF, RAS-CASSCF)
□ Integration tests vs. pyscf
□ Gradient tests (analytic vs. numerical)
□ Checkpoint/restart for CASSCF
□ Documentation (theory + API)
Acceptance Criteria
CASSCF energy matches pyscf to 1e-7 for H2O CAS(2,2)

CASSCF orbital optimization converges within 20 iterations

SA-CASSCF correctly optimizes multiple states with correct state ordering

RAS-CASSCF works for ethylene with correct active space selection

Analytic gradient matches numerical gradient to 1e-6 (H2O CAS(2,2))

All tests pass on all platforms

CASSCF driver integrated with Phase 6 optimizer
