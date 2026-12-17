# Stage 6.4 Plan (Phase 6): Optimization Framework

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Core optimization algorithms (minimum and transition state).

Prerequisites
Stage 6.1 (FunctionEvaluator)

Stage 6.2 (Gradient implementations)

Stage 6.3 (Internal coordinates)

Detailed Work Plan
Week 1: Minimizers
Day 1-2: Minimizer base class

cpp
// qcx/optimization/minimizer.hpp
class Minimizer {
public:
    // Factory
    static Result<std::unique_ptr<Minimizer>> Create(
        const MinimizerOptions& options
    );
    
    // Minimize function
    Result<Coordinates> Minimize(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
    
    // Convergence criteria
    struct Convergence {
        double energy_tolerance = 1e-8;
        double gradient_tolerance = 1e-6;
        double displacement_tolerance = 1e-6;
        double step_tolerance = 1e-6;
        int max_iterations = 100;
    };
    
    // Options
    struct Options {
        enum Algorithm {
            kSteepestDescent,
            kConjugateGradient,
            kQuasiNewton,
            kRFO,
            kGDIIS
        };
        Algorithm algorithm = kQuasiNewton;
        Convergence convergence;
        double trust_radius = 0.1;
        int diis_history = 8;
    };
    
private:
    Options options_;
    
    // Algorithm implementations
    Result<Coordinates> SteepestDescent(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
    
    Result<Coordinates> ConjugateGradient(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
    
    Result<Coordinates> QuasiNewton(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
    
    Result<Coordinates> RFO(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
    
    Result<Coordinates> GDIIS(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
};
Day 3-4: Quasi-Newton algorithms

cpp
// qcx/optimization/quasi_newton.hpp
class QuasiNewton {
public:
    // BFGS update
    static Result<Matrix> BFGSUpdate(
        const Matrix& hessian,
        const Vector& delta_x,
        const Vector& delta_g
    );
    
    // SR1 update
    static Result<Matrix> SR1Update(
        const Matrix& hessian,
        const Vector& delta_x,
        const Vector& delta_g
    );
    
    // Bofill update (for TS searches)
    static Result<Matrix> BofillUpdate(
        const Matrix& hessian,
        const Vector& delta_x,
        const Vector& delta_g,
        const Vector& g
    );
    
    // Line search
    struct LineSearchResult {
        Coordinates coords;
        double energy;
        Vector gradient;
        double step_size;
        bool success;
    };
    
    static Result<LineSearchResult> LineSearch(
        FunctionEvaluator& evaluator,
        const Coordinates& coords,
        const Vector& direction,
        const LineSearchOptions& options
    );
    
private:
    // Wolfe conditions
    static Result<bool> CheckWolfeConditions(
        double energy0,
        double gradient0,
        double energy1,
        double gradient1,
        double step_size,
        double c1,
        double c2
    );
};
Day 5: GDIIS and RFO minimizers

cpp
// qcx/optimization/gdiis.hpp
class GDIIS {
public:
    // GDIIS step (Pulay)
    static Result<Vector> ComputeStep(
        const std::vector<Vector>& gradient_history,
        const std::vector<Coordinates>& coord_history,
        const Matrix& hessian
    );
    
    // DIIS extrapolation
    static Result<Vector> Extrapolate(
        const std::vector<Vector>& x_history,
        const std::vector<Vector>& error_history
    );
    
    // Complete orthogonal decomposition
    static Result<Matrix> CompleteOrthogonalDecomposition(
        const Matrix& A
    );
};

// qcx/optimization/rfo.hpp
class RFO {
public:
    // RFO step (trust-region)
    static Result<Vector> ComputeStep(
        const Vector& gradient,
        const Matrix& hessian,
        double trust_radius
    );
    
    // Partitioned RFO (for TS searches)
    static Result<Vector> ComputePRFOStep(
        const Vector& gradient,
        const Matrix& hessian,
        int follow_mode,
        double trust_radius
    );
    
    // Trust-region adjustment
    static Result<double> AdjustTrustRadius(
        double predicted_decrease,
        double actual_decrease,
        double trust_radius,
        double ratio_threshold = 0.25
    );
};
Week 2: TS Optimizers
Day 6-7: PRFO and eigen-following

cpp
// qcx/optimization/ts_optimizer.hpp
class TsOptimizer {
public:
    // Factory
    static Result<std::unique_ptr<TsOptimizer>> Create(
        const TsOptions& options
    );
    
    // Find transition state
    Result<Coordinates> Optimize(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
    
    // Options
    struct Options {
        enum Algorithm {
            kPRFO,          // Partitioned RFO
            kEigenFollow,   // Eigen-following
            kNEB            // Nudged elastic band
        };
        Algorithm algorithm = kPRFO;
        Convergence convergence;
        int follow_mode = -1;  // -1 = auto select
        double trust_radius = 0.1;
    };
    
private:
    Options options_;
    
    // Algorithm implementations
    Result<Coordinates> PRFO(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
    
    Result<Coordinates> EigenFollow(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
    
    Result<Coordinates> NEB(
        FunctionEvaluator& evaluator,
        const Coordinates& initial
    );
};
Day 8-9: NEB and string methods

cpp
// qcx/optimization/neb.hpp
class NEB {
public:
    // Nudged elastic band
    struct Options {
        int n_images = 20;
        double spring_constant = 1.0;
        double convergence_tolerance = 1e-4;
        int max_iterations = 100;
        bool use_climbing_image = true;
        bool use_optimized_path = true;
    };
    
    // Compute NEB path
    static Result<std::vector<Coordinates>> ComputePath(
        FunctionEvaluator& evaluator,
        const Coordinates& start,
        const Coordinates& end,
        const Options& options
    );
    
    // Climbing image NEB (CI-NEB)
    static Result<Coordinates> FindClimbingImage(
        FunctionEvaluator& evaluator,
        const std::vector<Coordinates>& path,
        int image_index
    );
    
    // Path optimization
    static Result<std::vector<Coordinates>> OptimizePath(
        FunctionEvaluator& evaluator,
        std::vector<Coordinates>& path,
        const Options& options
    );
};

// qcx/optimization/string_method.hpp
class StringMethod {
public:
    // Growing string method
    static Result<std::vector<Coordinates>> GrowingString(
        FunctionEvaluator& evaluator,
        const Coordinates& start,
        const Coordinates& end,
        int n_images,
        double convergence_tolerance
    );
};
Day 10: Optimizer integration

cpp
// qcx/optimization/optimizer_factory.hpp
class OptimizerFactory {
public:
    // Create optimizer based on options
    static Result<std::unique_ptr<Minimizer>> CreateMinimizer(
        const MinimizerOptions& options
    );
    
    static Result<std::unique_ptr<TsOptimizer>> CreateTsOptimizer(
        const TsOptions& options
    );
    
    // Automatic selection
    static Result<std::unique_ptr<Minimizer>> AutoMinimizer(
        FunctionEvaluator& evaluator,
        const Coordinates& coords
    );
    
    static Result<std::unique_ptr<TsOptimizer>> AutoTsOptimizer(
        FunctionEvaluator& evaluator,
        const Coordinates& coords
    );
};
Week 3: Testing and Validation
Day 11-12: Minimizer tests

H2O potential energy surface: minimum optimization

Benzene: large molecule optimization

Rosenbrock function: convergence test

Day 13-14: TS optimizer tests

H2O → H + OH transition state

H + H2 → H2 + H (NEB)

Eigen-following convergence

NEB path vs. IRC

Day 15: Integration and documentation

Optimizer integration

Documentation (theory + API)

Example: geometry optimization

Deliverables Checklist
□ Minimizer (SteepestDescent, CG, QuasiNewton, RFO, GDIIS)
□ QuasiNewton (BFGS, SR1, Bofill)
□ GDIIS (Pulay extrapolation)
□ RFO (RFO, PRFO, trust-region)
□ TsOptimizer (PRFO, eigen-following, NEB)
□ NEB (nudged elastic band)
□ StringMethod (growing string)
□ OptimizerFactory (automatic selection)
□ Unit tests (minimizers, TS optimizers)
□ Integration tests (H2O, benzene)
□ Documentation
Acceptance Criteria
Minimizer finds H2O minimum to 1e-8 in energy

Minimizer converges for benzene within 50 iterations

TS optimizer finds H2O → H + OH transition state

NEB finds barrier for H + H2 → H2 + H

All optimizers converge to correct stationary points

All tests pass on all platforms
