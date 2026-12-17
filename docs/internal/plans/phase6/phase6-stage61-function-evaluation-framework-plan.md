# Stage 6.1 Plan (Phase 6): Function Evaluation Framework

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Core abstractions for energy, gradient, and Hessian evaluation across all methods.

Prerequisites
Phase 5 all methods (for gradients)

molecule module (coordinate transformations)

linalg module (matrix operations)

Detailed Work Plan
Week 1: Function Evaluator Interface
Day 1-2: FunctionEvaluator CRTP base

cpp
// qcx/optimization/function_evaluator.hpp
template<typename Derived>
class FunctionEvaluator {
public:
    // Required methods
    Result<double> ComputeEnergy(const Coordinates& coords);
    Result<Vector> ComputeGradient(const Coordinates& coords);
    Result<Matrix> ComputeHessian(const Coordinates& coords);
    
    // Combined evaluation (for efficiency)
    struct EvaluationResult {
        double energy;
        Vector gradient;
        Matrix hessian;  // optional
    };
    Result<EvaluationResult> ComputeEnergyGradientHessian(
        const Coordinates& coords
    );
    
    // Derived class must implement
    virtual Result<double> ComputeEnergyImpl(const Coordinates&) = 0;
    virtual Result<Vector> ComputeGradientImpl(const Coordinates&) = 0;
    virtual Result<Matrix> ComputeHessianImpl(const Coordinates&) = 0;
    virtual bool HasHessian() const = 0;
    
    // Optional: checkpointing
    virtual Result<void> SaveState(const std::string& path) const { return {}; }
    virtual Result<void> LoadState(const std::string& path) { return {}; }
    
protected:
    // Common utilities
    Result<Coordinates> SanitizeCoordinates(const Coordinates& coords);
    Result<Vector> CheckGradientAccuracy(const Coordinates& coords);
};
Day 3-4: Coordinates abstraction

cpp
// qcx/optimization/coordinates.hpp
class Coordinates {
public:
    // Construction
    static Coordinates FromCartesian(const Matrix& cartesian);
    static Coordinates FromInternal(const std::vector<double>& internal);
    
    // Accessors
    const Matrix& cartesian() const;
    const std::vector<double>& internal() const;
    int nAtoms() const;
    int nCoordinates() const;
    
    // Transformations
    Result<Coordinates> TransformToInternal() const;
    Result<Coordinates> TransformToCartesian() const;
    
    // Norms
    double Norm() const;
    double Distance(const Coordinates& other) const;
    
private:
    Matrix cartesian_;
    std::vector<double> internal_;
    bool has_internal_;
};

// Coordinates conversion tools
class CoordinateConverter {
public:
    // B-matrix for internal coordinates
    static Result<Matrix> BuildBMatrix(
        const Matrix& cartesian,
        const std::vector<std::tuple<int,int>>& bonds,
        const std::vector<std::tuple<int,int,int>>& angles,
        const std::vector<std::tuple<int,int,int,int>>& dihedrals
    );
    
    // Cartesian → Internal transformation
    static Result<std::vector<double>> CartesianToInternal(
        const Matrix& cartesian,
        const Matrix& b_matrix
    );
    
    // Internal → Cartesian transformation
    static Result<Matrix> InternalToCartesian(
        const std::vector<double>& internal,
        const Matrix& b_matrix,
        const Matrix& reference_cart
    );
    
    // Natural internal coordinates
    static Result<Coordinates> NaturalInternalCoordinates(
        const Molecule& mol
    );
};
Day 5: Hessian calculator

cpp
// qcx/optimization/hessian_calculator.hpp
class HessianCalculator {
public:
    // Factory
    static Result<std::unique_ptr<HessianCalculator>> Create(
        FunctionEvaluator& evaluator
    );
    
    // Analytic Hessian (if available)
    Result<Matrix> ComputeAnalyticHessian(const Coordinates& coords);
    
    // Numerical Hessian (finite difference)
    Result<Matrix> ComputeNumericalHessian(
        const Coordinates& coords,
        double step_size = 1e-5
    );
    
    // Automatic selection
    Result<Matrix> ComputeHessian(const Coordinates& coords);
    
    // Hessian preconditioning
    Result<Matrix> PreconditionHessian(
        const Matrix& hessian,
        double shift = 0.0
    );
    
private:
    FunctionEvaluator& evaluator_;
    double step_size_;
    
    // Finite difference
    Result<Matrix> ComputeGradientFD(
        const Coordinates& coords,
        int atom,
        int direction
    );
};
Week 2: Gradient Driver
Day 6-7: Lagrangian-based gradient driver

cpp
// qcx/optimization/gradient_driver.hpp
class GradientDriver {
public:
    // Factory
    static Result<std::unique_ptr<GradientDriver>> Create(
        FunctionEvaluator& evaluator
    );
    
    // Compute gradient with Z-vector
    Result<Vector> ComputeTotalGradient(const Coordinates& coords);
    
    // Add energy piece
    template<typename Method>
    void AddEnergyPiece(
        const std::string& name,
        Result<double> (*compute)(const Coordinates&),
        const std::vector<std::string>& response_terms
    );
    
    // Add response equation
    struct ResponseEquation {
        Matrix A;  // linear response matrix
        Vector b;  // right-hand side
        Vector x;  // solution (Z-vector)
    };
    void AddResponseEquation(const ResponseEquation& equation);
    
    // Compute total gradient
    Result<Vector> ComputeGradient();
    
private:
    FunctionEvaluator& evaluator_;
    std::vector<EnergyPiece> energy_pieces_;
    std::vector<ResponseEquation> response_equations_;
    
    // Helper functions
    Result<Vector> SolveZVectorEquations();
    Result<Vector> ComputeLagrangianDerivatives();
};
Day 8: Method-specific gradients

cpp
// qcx/optimization/method_gradients.hpp
class MethodGradients {
public:
    // SCF gradients
    struct ScfGradient {
        static Result<Vector> Compute(const ScfResult& scf);
    };
    
    // MP2 gradients
    struct Mp2Gradient {
        static Result<Vector> Compute(const Mp2Result& mp2);
    };
    
    // CCSD gradients
    struct CcsdGradient {
        static Result<Vector> Compute(const CcsdResult& ccsd);
    };
    
    // CASSCF gradients
    struct CasscfGradient {
        static Result<Vector> Compute(const CasscfResult& casscf);
    };
    
    // TDDFT gradients
    struct TddftGradient {
        static Result<Vector> Compute(const TddftResult& tddft);
    };
};
Day 9-10: Gradient validation

cpp
// qcx/optimization/gradient_validator.hpp
class GradientValidator {
public:
    // Validate gradient vs. finite difference
    static Result<double> ValidateGradient(
        FunctionEvaluator& evaluator,
        const Coordinates& coords,
        double tolerance = 1e-6
    );
    
    // Validate Hessian vs. finite difference
    static Result<double> ValidateHessian(
        FunctionEvaluator& evaluator,
        const Coordinates& coords,
        double tolerance = 1e-5
    );
    
    // Compare gradients from different methods
    static Result<double> CompareGradients(
        const Vector& g1,
        const Vector& g2,
        double tolerance = 1e-6
    );
    
    // Compute gradient error norm
    static Result<double> ComputeErrorNorm(
        const Vector& computed,
        const Vector& reference
    );
};
Week 3: Testing and Validation
Day 11-12: Function evaluator tests

H2O SCF: energy, gradient, Hessian (analytic vs. numerical)

H2O MP2: energy, gradient (Z-vector)

H2O CCSD: energy, gradient

Day 13-14: Gradient driver tests

H2O gradient driver: analytic vs. numerical

H2O Z-vector equations: solve correctly

H2O gradient validation

Day 15: Integration and documentation

Gradient driver integration

Documentation (theory + API)

Example: H2O gradient calculation

Deliverables Checklist
□ FunctionEvaluator CRTP base
□ Coordinates abstraction (Cartesian + internal)
□ CoordinateConverter (B-matrix)
□ HessianCalculator (analytic + numerical)
□ GradientDriver (Lagrangian-based)
□ Method-specific gradients (SCF, MP2, CCSD, CASSCF, TDDFT)
□ GradientValidator (finite difference comparison)
□ Unit tests (all components)
□ Integration tests (H2O gradients)
□ Documentation
Acceptance Criteria
FunctionEvaluator interface works for all methods

Coordinates conversions (Cartesian ↔ internal) are reversible

Hessian (analytic) matches numerical to 1e-5 for H2O

Gradient driver matches numerical for H2O to 1e-6

Z-vector equations solve correctly for H2O MP2

All tests pass on all platforms
