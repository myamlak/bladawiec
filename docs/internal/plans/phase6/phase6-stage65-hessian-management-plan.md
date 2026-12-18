# Stage 6.5 Plan (Phase 6): Hessian Management

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Efficient Hessian handling (analytical, numerical, updates).

Prerequisites
Stage 6.1 (FunctionEvaluator)

Stage 6.4 (Optimizers)

Storage module (HDF5)

Detailed Work Plan
Week 1: Hessian Storage and Management
Day 1-2: HessianManager

cpp
// qcx/optimization/hessian_manager.hpp
class HessianManager {
public:
    // Factory
    static Result<std::unique_ptr<HessianManager>> Create(
        FunctionEvaluator& evaluator,
        const HessianOptions& options
    );
    
    // Compute Hessian
    Result<Matrix> ComputeHessian(const Coordinates& coords);
    
    // Storage
    Result<void> StoreHessian(const Coordinates& coords, const Matrix& hessian);
    Result<Matrix> LoadHessian(const Coordinates& coords);
    Result<bool> HasHessian(const Coordinates& coords) const;
    
    // Options
    struct Options {
        bool use_analytical = true;
        bool use_numerical = false;
        bool use_storage = true;
        double numerical_step = 1e-5;
        std::string storage_path = "hessian.h5";
    };
    
private:
    FunctionEvaluator& evaluator_;
    Options options_;
    
    // HDF5 storage
    std::unique_ptr<Storage> storage_;
    
    // Cache
    std::unordered_map<std::string, Matrix> cache_;
    
    // Hash for coordinates
    std::string HashCoordinates(const Coordinates& coords) const;
};
Day 3-4: Hessian updates

cpp
// qcx/optimization/hessian_update.hpp
class HessianUpdate {
public:
    // BFGS update
    static Result<Matrix> BFGS(
        const Matrix& hessian,
        const Vector& delta_x,
        const Vector& delta_g
    );
    
    // SR1 update
    static Result<Matrix> SR1(
        const Matrix& hessian,
        const Vector& delta_x,
        const Vector& delta_g
    );
    
    // Bofill update (for TS searches)
    static Result<Matrix> Bofill(
        const Matrix& hessian,
        const Vector& delta_x,
        const Vector& delta_g,
        const Vector& g
    );
    
    // Powell-symmetric BFGS (PSB)
    static Result<Matrix> PSB(
        const Matrix& hessian,
        const Vector& delta_x,
        const Vector& delta_g
    );
    
    // Update selection
    static Result<Matrix> SelectUpdate(
        const Matrix& hessian,
        const Vector& delta_x,
        const Vector& delta_g,
        HessianType type = kBFGS
    );
    
private:
    enum HessianType {
        kBFGS,
        kSR1,
        kBofill,
        kPSB
    };
};
Day 5: Hessian preconditioning

cpp
// qcx/optimization/hessian_preconditioner.hpp
class HessianPreconditioner {
public:
    // Diagonal scaling
    static Result<Matrix> DiagonalScale(const Matrix& hessian);
    
    // Eigenvalue filtering
    static Result<Matrix> FilterEigenvalues(
        const Matrix& hessian,
        double min_eigenvalue = 1e-3,
        double max_eigenvalue = 1e3
    );
    
    // Trust-region preconditioning
    static Result<Matrix> TrustRegionPrecondition(
        const Matrix& hessian,
        double trust_radius
    );
    
    // TS preconditioning (make one mode negative)
    static Result<Matrix> TSPrecondition(
        const Matrix& hessian,
        const Vector& gradient
    );
    
    // Regularization
    static Result<Matrix> Regularize(
        const Matrix& hessian,
        double shift = 1e-6
    );
};
Week 2: Trust-Region and Hessian-Free
Day 6-7: Trust-region implementation

cpp
// qcx/optimization/trust_region.hpp
class TrustRegion {
public:
    // Trust-region minimization
    struct Options {
        double initial_radius = 0.1;
        double max_radius = 10.0;
        double min_radius = 1e-6;
        double convergence_tolerance = 1e-6;
        int max_iterations = 100;
    };
    
    // Solve trust-region subproblem
    static Result<Vector> SolveSubproblem(
        const Vector& gradient,
        const Matrix& hessian,
        double radius
    );
    
    // Dogleg method
    static Result<Vector> Dogleg(
        const Vector& gradient,
        const Matrix& hessian,
        double radius
    );
    
    // TRON (Trust Region Newton)
    static Result<Vector> TRON(
        const Vector& gradient,
        const Matrix& hessian,
        double radius
    );
    
    // Update radius
    static Result<double> UpdateRadius(
        double predicted_decrease,
        double actual_decrease,
        double radius,
        double ratio_threshold = 0.25
    );
    
    // Convergence check
    static Result<bool> IsConverged(
        const Vector& gradient,
        const Vector& step,
        double tolerance
    );
};
Day 8-9: Hessian-free optimization

cpp
// qcx/optimization/hessian_free.hpp
class HessianFreeOptimizer {
public:
    // Hessian-free Newton (Newton-Krylov)
    static Result<Vector> NewtonKrylov(
        FunctionEvaluator& evaluator,
        const Coordinates& coords,
        const Vector& gradient
    );
    
    // Conjugate gradient for linear system
    static Result<Vector> CGLinearSolve(
        FunctionEvaluator& evaluator,
        const Coordinates& coords,
        const Vector& b,
        double tolerance,
        int max_iterations
    );
    
    // Matrix-vector product (without explicit Hessian)
    static Result<Vector> HessianVectorProduct(
        FunctionEvaluator& evaluator,
        const Coordinates& coords,
        const Vector& vector
    );
    
    // Preconditioned CG
    static Result<Vector> PCGLinearSolve(
        FunctionEvaluator& evaluator,
        const Coordinates& coords,
        const Vector& b,
        const Matrix& preconditioner,
        double tolerance,
        int max_iterations
    );
};
Day 10: Hessian management integration

cpp
// qcx/optimization/hessian_factory.hpp
class HessianFactory {
public:
    // Create Hessian manager based on options
    static Result<std::unique_ptr<HessianManager>> Create(
        FunctionEvaluator& evaluator,
        const HessianOptions& options
    );
    
    // Automatic selection
    static Result<std::unique_ptr<HessianManager>> AutoCreate(
        FunctionEvaluator& evaluator,
        const Coordinates& coords
    );
    
    // Update Hessian from previous step
    static Result<Matrix> UpdateHessian(
        const Matrix& old_hessian,
        const Vector& delta_x,
        const Vector& delta_g,
        bool is_ts_search = false
    );
};
Week 3: Testing and Validation
Day 11-12: Hessian management tests

Hessian storage: HDF5 round-trip

Hessian updates: BFGS convergence for H2O

Hessian preconditioning: eigenvalue filtering

Day 13-14: Trust-region tests

Trust-region convergence for H2O

Dogleg vs. TRON comparison

Hessian-free Newton for H2O

Day 15: Integration and documentation

Hessian management integration

Documentation (theory + API)

Performance benchmarks

Deliverables Checklist
□ HessianManager (compute, store, load)
□ HessianUpdate (BFGS, SR1, Bofill, PSB)
□ HessianPreconditioner (scaling, filtering, regularization)
□ TrustRegion (subproblem, dogleg, TRON)
□ HessianFreeOptimizer (Newton-Krylov, CG)
□ HessianFactory (automatic selection)
□ Unit tests (Hessian management, updates)
□ Integration tests (H2O optimization)
□ Documentation
Acceptance Criteria
Hessian storage/restore is bit-exact (HDF5)

BFGS update matches analytic Hessian to 1e-6 for H2O

Trust-region convergences in fewer iterations than line-search

Hessian-free Newton converges for H2O

All tests pass on all platforms
