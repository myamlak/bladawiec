# Stage 6.8 Plan (Phase 6): Constrained Optimization

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Optimization with constraints (fixed coordinates, frozen atoms, symmetry).

Prerequisites
Stage 6.3 (Constraints)

Stage 6.4 (Optimizers)

Detailed Work Plan
Week 1: Constraint Framework
Day 1-2: Constraint optimizer

cpp
// qcx/optimization/constraint_optimizer.hpp
class ConstraintOptimizer {
public:
    // Factory
    static Result<std::unique_ptr<ConstraintOptimizer>> Create(
        FunctionEvaluator& evaluator,
        const ConstraintSet& constraints,
        const OptimizerOptions& options
    );
    
    // Optimize with constraints
    Result<Coordinates> Optimize(const Coordinates& initial);
    
    // Projected gradient
    Result<Vector> ProjectedGradient(const Coordinates& coords);
    
    // Projected Hessian
    Result<Matrix> ProjectedHessian(const Coordinates& coords);
    
    // Lagrange multipliers
    Result<std::vector<double>> ComputeMultipliers(
        const Coordinates& coords,
        const Vector& gradient
    );
    
private:
    FunctionEvaluator& evaluator_;
    ConstraintSet constraints_;
    OptimizerOptions options_;
    
    // Optimization algorithms
    Result<Coordinates> ProjectedBFGS(const Coordinates& initial);
    Result<Coordinates> ProjectedRFO(const Coordinates& initial);
    Result<Coordinates> LagrangeNewton(const Coordinates& initial);
};
Day 3-4: Constraint sets

cpp
// qcx/optimization/constraint_set.hpp
class ConstraintSet {
public:
    // Add constraints
    void AddFixedAtom(int atom_index);
    void AddFixedCoordinate(int atom_index, int dimension, double value);
    void AddDistance(int atom1, int atom2, double distance);
    void AddAngle(int atom1, int atom2, int atom3, double angle);
    void AddDihedral(int atom1, int atom2, int atom3, int atom4, double dihedral);
    void AddSymmetry(const Symmetry& symmetry);
    
    // Apply constraints
    Result<Matrix> Apply(const Matrix& cartesian) const;
    Result<Vector> ProjectGradient(const Vector& gradient) const;
    Result<Matrix> ProjectHessian(const Matrix& hessian) const;
    
    // Evaluate constraints
    Result<Vector> Evaluate(const Matrix& cartesian) const;
    Result<Matrix> Jacobian(const Matrix& cartesian) const;
    
    // Check satisfaction
    Result<bool> IsSatisfied(const Matrix& cartesian, double tolerance = 1e-6) const;
    
private:
    std::vector<Constraint> constraints_;
    std::vector<SymmetryOperation> symmetry_ops_;
    
    // Helper functions
    Result<Matrix> BuildJacobian(const Matrix& cartesian) const;
    Result<Vector> EvaluateAll(const Matrix& cartesian) const;
};
Day 5: Penalty methods

cpp
// qcx/optimization/penalty_method.hpp
class PenaltyMethod {
public:
    // Quadratic penalty
    static Result<Coordinates> QuadraticPenalty(
        FunctionEvaluator& evaluator,
        const ConstraintSet& constraints,
        const Coordinates& initial,
        const PenaltyOptions& options
    );
    
    // Augmented Lagrangian
    static Result<Coordinates> AugmentedLagrangian(
        FunctionEvaluator& evaluator,
        const ConstraintSet& constraints,
        const Coordinates& initial,
        const PenaltyOptions& options
    );
    
    // Adaptive penalty
    static Result<Coordinates> AdaptivePenalty(
        FunctionEvaluator& evaluator,
        const ConstraintSet& constraints,
        const Coordinates& initial,
        const PenaltyOptions& options
    );
    
    // Options
    struct Options {
        double initial_penalty = 1.0;
        double penalty_factor = 10.0;
        double penalty_tolerance = 1e-6;
        int max_iterations = 100;
        bool use_adaptive = true;
    };
};
Week 2: Advanced Constraints
Day 6-7: Symmetry constraints

cpp
// qcx/optimization/symmetry_optimizer.hpp
class SymmetryOptimizer {
public:
    // Factory
    static Result<std::unique_ptr<SymmetryOptimizer>> Create(
        FunctionEvaluator& evaluator,
        const Symmetry& symmetry,
        const OptimizerOptions& options
    );
    
    // Optimize with symmetry
    Result<Coordinates> Optimize(const Coordinates& initial);
    
    // Symmetry-unique coordinates
    Result<Coordinates> UniqueCoordinates(const Coordinates& coords);
    
    // Symmetry-adapted gradient
    Result<Vector> SymmetryGradient(const Coordinates& coords);
    
    // Symmetry-adapted Hessian
    Result<Matrix> SymmetryHessian(const Coordinates& coords);
    
private:
    FunctionEvaluator& evaluator_;
    Symmetry symmetry_;
    OptimizerOptions options_;
    
    // Symmetry operations
    std::vector<SymmetryOperation> operations_;
    
    // Helper functions
    Result<Matrix> Symmetrize(const Matrix& cartesian) const;
    Result<Vector> ProjectSymmetry(const Vector& vector) const;
    Result<Matrix> BuildSymmetryProjection() const;
};
Day 8-9: Coordinate constraints

cpp
// qcx/optimization/coordinate_constraints.hpp
class CoordinateConstraints {
public:
    // Fixed atoms    static Result<Coordinates> FixAtoms(
        const Coordinates& coords,
        const std::vector<int>& atom_indices
    );
    
    // Fixed distances
    static Result<Coordinates> FixDistances(
        const Coordinates& coords,
        const std::vector<std::pair<int,int>>& atom_pairs,
        const std::vector<double>& distances
    );
    
    // Fixed angles
    static Result<Coordinates> FixAngles(
        const Coordinates& coords,
        const std::vector<std::tuple<int,int,int>>& angle_atoms,
        const std::vector<double>& angles
    );
    
    // Fixed dihedrals
    static Result<Coordinates> FixDihedrals(
        const Coordinates& coords,
        const std::vector<std::tuple<int,int,int,int>>& dihedral_atoms,
        const std::vector<double>& dihedrals
    );
    
    // Hybrid constraints
    static Result<Coordinates> HybridConstraints(
        const Coordinates& coords,
        const std::vector<Constraint>& constraints
    );
};
Day 10: Constraint handling in optimizers

cpp
// qcx/optimization/optimizer_constraints.hpp
class OptimizerConstraints {
public:
    // Adapt optimizer for constraints
    static Result<void> AdaptOptimizer(
        Minimizer& optimizer,
        const ConstraintSet& constraints
    );
    
    // Modify gradient
    static Result<Vector> ModifyGradient(
        const Vector& gradient,
        const ConstraintSet& constraints
    );
    
    // Modify step
    static Result<Vector> ModifyStep(
        const Vector& step,
        const ConstraintSet& constraints,
        const Coordinates& coords
    );
    
    // Check constraints after step
    static Result<bool> CheckConstraints(
        const Coordinates& coords,
        const ConstraintSet& constraints,
        double tolerance = 1e-6
    );
    
    // Project onto feasible set
    static Result<Coordinates> ProjectFeasible(
        const Coordinates& coords,
        const ConstraintSet& constraints
    );
};
Week 3: Testing and Validation
Day 11-12: Constrained optimization tests

Fixed atoms: H2O optimization with frozen O

Distance constraint: H2 with fixed bond length

Angle constraint: H2O with fixed angle

Day 13-14: Symmetry optimization tests

D6h symmetry: benzene optimization

C2v symmetry: H2O optimization

D∞h symmetry: H2 optimization

Day 15: Integration and documentation

Constrained optimization integration

Documentation (theory + API)

Example: constrained optimization

Deliverables Checklist
□ ConstraintOptimizer (projected gradient, BFGS, RFO)
□ ConstraintSet (fixed atoms, distances, angles, dihedrals)
□ PenaltyMethod (quadratic, augmented Lagrangian)
□ SymmetryOptimizer (symmetry-adapted optimization)
□ CoordinateConstraints (fixed coordinates)
□ OptimizerConstraints (constraint adaptation)
□ Unit tests (constrained optimization)
□ Integration tests (H2O, benzene)
□ Documentation
Acceptance Criteria
Constrained optimizer correctly handles fixed atoms for H2O

Distance constraints enforced to 1e-6 for H2

Symmetry constraints preserve D6h symmetry for benzene

Constrained optimization converges to correct geometry

All tests pass on all platforms
