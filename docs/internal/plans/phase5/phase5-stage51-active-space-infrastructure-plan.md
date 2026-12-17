# Stage 5.1 Plan (Phase 5): Active-Space Infrastructure

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Build the foundational abstractions for active spaces, determinant/CSF representations, and the solver interface that all multireference methods will implement.

Prerequisites
Phase 3 correlation infrastructure (MO integrals, orbital spaces)

Phase 4 response theory (for later gradient coupling)

symmetry module (irrep classification)

linalg module (matrix operations)

storage module (checkpointing)

Detailed Work Plan
Week 1: Active Space Core Classes
Day 1-2: ActiveSpace class design

cpp
// qcx/multireference/active_space.hpp
class ActiveSpace {
public:
    // Constructor with validation
    static Result<ActiveSpace> Create(
        int n_electrons,
        int n_orbitals,
        const std::vector<int>& orbital_irreps,  // length n_orbitals
        int spin_multiplicity,                    // 1=singlet, 2=doublet, etc.
        const std::vector<int>& active_irreps     // subset of irreps to include
    );
    
    // Accessors
    int nElectrons() const;
    int nOrbitals() const;
    int nIrreps() const;
    int spinMultiplicity() const;
    const std::vector<int>& orbitalIrreps() const;
    
    // Symmetry operations
    bool IsSymmetryAllowed(const Determinant& det) const;
    bool IsSpinAllowed(const Determinant& det) const;
    
    // Subspace generation
    std::vector<Determinant> GenerateDeterminants() const;
    std::vector<CSF> GenerateCSFs() const;
    
private:
    int n_electrons_;
    int n_orbitals_;
    std::vector<int> orbital_irreps_;
    int spin_multiplicity_;
    std::vector<int> active_irreps_;
};
Day 3-4: Determinant and CSF representations

cpp
// qcx/multireference/determinant.hpp
class Determinant {
public:
    // Bitstring representation (64-bit for up to 64 orbitals)
    using BitString = uint64_t;
    
    static Determinant FromOccupation(const std::vector<int>& occupied);
    static Determinant FromBitString(BitString bits);
    
    BitString bits() const;
    int nElectrons() const;
    int nAlpha() const;
    int nBeta() const;
    int spin() const;  // 2S
    
    // Symmetry
    int irrep() const;  // direct product of occupied orbital irreps
    
    // Operations
    Determinant ApplyCreation(int orbital) const;
    Determinant ApplyAnnihilation(int orbital) const;
    double Overlap(const Determinant& other) const;
    
private:
    BitString bits_;
};

// qcx/multireference/csf.hpp
class CSF {
public:
    // Configuration state function (spin-adapted)
    static CSF FromDeterminants(const std::vector<Determinant>& dets, 
                                const std::vector<double>& coeffs);
    
    int nElectrons() const;
    int spin() const;  // 2S
    int irrep() const;
    
    // Coupling coefficients
    const std::vector<Determinant>& determinants() const;
    const std::vector<double>& coefficients() const;
};
Day 5: Determinant space generation

cpp
// qcx/multireference/determinant_space.hpp
class DeterminantSpace {
public:
    // Generate full CI space
    static Result<DeterminantSpace> CreateFullSpace(const ActiveSpace& active);
    
    // Generate selected subspace (for selected-CI)
    static Result<DeterminantSpace> CreateSelectedSpace(
        const ActiveSpace& active,
        const std::vector<Determinant>& selected_dets
    );
    
    // Iteration
    size_t size() const;
    const Determinant& operator[](size_t i) const;
    
    // Symmetry blocks
    std::vector<DeterminantSpace> SplitByIrrep() const;
    std::vector<DeterminantSpace> SplitBySpin() const;
    
    // Connectivity
    std::vector<Determinant> Connect(const Determinant& det) const;
    
private:
    std::vector<Determinant> determinants_;
    std::unordered_map<BitString, size_t> index_map_;
};
Week 2: Solver Interface
Day 6-7: SolverInterface CRTP base

cpp
// qcx/multireference/solver_interface.hpp
template<typename Derived>
class SolverInterface {
public:
    // Energy computation
    Result<double> ComputeEnergy(const Hamiltonian& hamiltonian);
    
    // Gradient computation
    Result<Vector> ComputeGradient(const Hamiltonian& hamiltonian);
    
    // Property computation
    Result<Properties> ComputeProperties(const Hamiltonian& hamiltonian);
    
    // State management
    Result<void> SetState(const Vector& coefficients);
    Result<Vector> GetState() const;
    
    // Checkpointing
    Result<void> SaveCheckpoint(const std::string& path) const;
    Result<void> LoadCheckpoint(const std::string& path);
    
protected:
    // Derived class must implement
    virtual Result<double> ComputeEnergyImpl(const Hamiltonian&) = 0;
    virtual Result<Vector> ComputeGradientImpl(const Hamiltonian&) = 0;
    virtual Result<Properties> ComputePropertiesImpl(const Hamiltonian&) = 0;
    virtual Result<void> SetStateImpl(const Vector&) = 0;
    virtual Result<Vector> GetStateImpl() const = 0;
};
Day 8-9: Hamiltonian abstraction

cpp
// qcx/multireference/hamiltonian.hpp
class Hamiltonian {
public:
    // Constructor from MO integrals
    static Result<Hamiltonian> Create(
        const Matrix& h_core,           // one-electron integrals
        const Tensor4D& eri,            // two-electron integrals (chemist's notation)
        const ActiveSpace& active_space
    );
    
    // Matrix-vector multiply (sigma = H * C)
    Result<Vector> Apply(const Vector& coefficients) const;
    
    // Diagonal elements (for perturbation theory)
    Result<double> DiagonalElement(const Determinant& det) const;
    
    // Off-diagonal elements (for selected-CI selection)
    Result<double> OffDiagonalElement(const Determinant& det1, 
                                      const Determinant& det2) const;
    
    // Active-space integrals
    const Matrix& hCore() const;
    const Tensor4D& eri() const;
    
private:
    Matrix h_core_;
    Tensor4D eri_;
    ActiveSpace active_space_;
    
    // Precomputed for efficiency
    std::vector<double> diagonal_;
    std::unordered_map<std::pair<size_t,size_t>, double> off_diagonal_;
};
Day 10: SolverRegistry dispatch

cpp
// qcx/multireference/solver_registry.hpp
class SolverRegistry {
public:
    enum SolverType {
        kFCI,
        kSelectedCI,
        kDMRG,
        kCustom
    };
    
    // Register a solver
    static void RegisterSolver(SolverType type, 
                               std::function<Result<std::unique_ptr<SolverInterface>>(
                                   const ActiveSpace&)> factory);
    
    // Create solver
    static Result<std::unique_ptr<SolverInterface>> CreateSolver(
        SolverType type,
        const ActiveSpace& active
    );
};
Week 3: Testing and Validation
Day 11-12: Unit tests

ActiveSpace validation: H2O CAS(2,2), benzene CAS(6,6)

Determinant bitstring operations: creation, spin, irrep

DeterminantSpace: generation, indexing, symmetry splitting

Hamiltonian: matrix-vector multiply vs. explicit matrix

Day 13-14: Integration tests

ActiveSpace + Hamiltonian builder vs. pyscf for H2O CAS(2,2)

DeterminantSpace generation for small spaces (H2O: 6 orbitals, 2 electrons)

SolverInterface CRTP with toy solver

Day 15: Documentation and cleanup

API documentation (Doxygen)

Theory documentation (active space, determinants, CSFs)

Example: H2O CAS(2,2) setup

Deliverables Checklist
□ ActiveSpace class with validation
□ Determinant class with bitstring representation
□ CSF class with spin adaptation
□ DeterminantSpace with full CI generation
□ SolverInterface CRTP base
□ Hamiltonian with matrix-vector multiply
□ SolverRegistry for dispatch
□ Unit tests (all classes)
□ Integration tests (H2O CAS(2,2) vs. pyscf)
□ Documentation (API + theory)
□ Checkpoint/restart for ActiveSpace
Acceptance Criteria
ActiveSpace correctly validates electron count, orbital count, and spin

Determinant bitstring operations are bit-exact for reference cases

Hamiltonian applies correctly (sigma = H*C) vs. explicit matrix for small spaces

DeterminantSpace generation matches manual enumeration for H2O CAS(2,2)

All tests pass on MSVC Debug+Release, wsl-gcc, wsl-clang

Documentation compiles without warnings
