# Stage 6.3 Plan (Phase 6): Internal Coordinates

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Redundant internal coordinates (Z-matrix-like) for efficient optimization.

Prerequisites
molecule module (connectivity)

symmetry module (for constraints)

Detailed Work Plan
Week 1: Internal Coordinate Core
Day 1-2: Internal coordinate definitions

cpp
// qcx/optimization/internal_coords.hpp
class InternalCoordinate {
public:
    enum Type {
        kStretch,      // bond distance
        kBend,         // angle
        kTorsion,      // dihedral
        kOutOfPlane,   // out-of-plane bend
        kLinearBend    // linear bend (for linear molecules)
    };
    
    // Factory
    static Result<InternalCoordinate> CreateStretch(
        int atom1, int atom2,
        double equilibrium = 0.0
    );
    
    static Result<InternalCoordinate> CreateBend(
        int atom1, int atom2, int atom3,
        double equilibrium = 0.0
    );
    
    static Result<InternalCoordinate> CreateTorsion(
        int atom1, int atom2, int atom3, int atom4,
        double equilibrium = 0.0
    );
    
    // Evaluate coordinate from Cartesian
    Result<double> Evaluate(const Matrix& cartesian) const;
    
    // Derivatives
    Result<Vector> EvaluateDerivative(const Matrix& cartesian) const;
    Result<Matrix> EvaluateSecondDerivative(const Matrix& cartesian) const;
    
    // Accessors
    Type type() const { return type_; }
    const std::vector<int>& atoms() const { return atoms_; }
    double equilibrium() const { return equilibrium_; }
    void SetEquilibrium(double eq) { equilibrium_ = eq; }
    
private:
    Type type_;
    std::vector<int> atoms_;
    double equilibrium_;
    
    // Evaluation functions
    Result<double> EvaluateStretch(const Matrix& cartesian) const;
    Result<double> EvaluateBend(const Matrix& cartesian) const;
    Result<double> EvaluateTorsion(const Matrix& cartesian) const;
    Result<double> EvaluateOOP(const Matrix& cartesian) const;
};
Day 3-4: Internal coordinate system

cpp
// qcx/optimization/internal_system.hpp
class InternalCoordinateSystem {
public:
    // Factory
    static Result<InternalCoordinateSystem> Create(
        const Molecule& molecule,
        const InternalCoordinateOptions& options
    );
    
    // Generate coordinates
    Result<std::vector<InternalCoordinate>> GenerateCoordinates();
    
    // B-matrix (Wilson)
    Result<Matrix> BuildBMatrix(const Matrix& cartesian) const;
    
    // G-matrix (Wilson)
    Result<Matrix> BuildGMatrix(const Matrix& cartesian) const;
    
    // Transform Cartesian → Internal
    Result<std::vector<double>> CartesianToInternal(const Matrix& cartesian) const;
    
    // Transform Internal → Cartesian
    Result<Matrix> InternalToCartesian(
        const std::vector<double>& internal,
        const Matrix& reference_cart
    ) const;
    
    // Projection
    Result<Matrix> ProjectionMatrix(const Matrix& cartesian) const;
    
    // Options
    struct Options {
        bool include_all_stretches = true;
        bool include_all_bends = true;
        bool include_all_torsions = true;
        bool use_natural_coords = true;
        bool use_redundant = true;
        double bend_threshold = 90.0;  // degrees for linear bends
    };
    
private:
    Molecule molecule_;
    Options options_;
    std::vector<InternalCoordinate> coordinates_;
    
    // Helper functions
    Result<void> GenerateStretches();
    Result<void> GenerateBends();
    Result<void> GenerateTorsions();
    Result<void> GenerateOutOfPlane();
    Result<void> GenerateLinearBends();
};
Day 5: Natural internal coordinates

cpp
// qcx/optimization/natural_coords.hpp
class NaturalInternalCoordinates {
public:
    // Factory
    static Result<NaturalInternalCoordinates> Create(
        const Molecule& molecule,
        const InternalCoordinateOptions& options
    );
    
    // Generate natural coordinates
    Result<InternalCoordinateSystem> Generate();
    
    // Transform to delocalized coordinates
    Result<Matrix> Delocalize(const Matrix& cartesian) const;
    
    // Transform from delocalized to Cartesian
    Result<Matrix> Undelocalize(
        const std::vector<double>& delocalized,
        const Matrix& reference_cart
    ) const;
    
private:
    Molecule molecule_;
    Options options_;
    
    // Natural coordinate generation
    Result<Matrix> ComputeNaturalBasis();
    Result<std::vector<double>> ComputeNaturalFrequencies();
    Result<Matrix> ProjectRedundantSpace();
};
Week 2: Coordinate Constraints
Day 6-7: Constraint handling

cpp
// qcx/optimization/constraints.hpp
class CoordinateConstraints {
public:
    // Constraint types
    struct FixedCoordinate {
        int atom_index;
        int dimension;  // 0=x, 1=y, 2=z
        double value;
    };
    
    struct DistanceConstraint {
        int atom1, atom2;
        double distance;
    };
    
    struct AngleConstraint {
        int atom1, atom2, atom3;
        double angle;
    };
    
    struct DihedralConstraint {
        int atom1, atom2, atom3, atom4;
        double dihedral;
    };
    
    // Add constraints
    void AddFixedCoordinate(const FixedCoordinate& constraint);
    void AddDistanceConstraint(const DistanceConstraint& constraint);
    void AddAngleConstraint(const AngleConstraint& constraint);
    void AddDihedralConstraint(const DihedralConstraint& constraint);
    
    // Apply constraints
    Result<Matrix> ApplyConstraints(const Matrix& cartesian) const;
    Result<Vector> ProjectGradient(const Vector& gradient) const;
    Result<Matrix> ProjectHessian(const Matrix& hessian) const;
    
    // Lagrangian multipliers
    Result<std::vector<double>> ComputeMultipliers(
        const Matrix& cartesian,
        const Vector& gradient
    ) const;
};
Day 8: Constrained optimization

cpp
// qcx/optimization/constrained_optimizer.hpp
class ConstrainedOptimizer {
public:
    // Factory
    static Result<std::unique_ptr<ConstrainedOptimizer>> Create(
        FunctionEvaluator& evaluator,
        const CoordinateConstraints& constraints
    );
    
    // Optimize with constraints
    Result<Coordinates> Optimize(const Coordinates& initial);
    
    // Lagrange multiplier method
    Result<Vector> ComputeLagrangian(const Coordinates& coords);
    Result<Vector> ComputeLagrangianGradient(const Coordinates& coords);
    
    // Penalty method
    Result<Vector> ComputePenaltyGradient(const Coordinates& coords);
    
private:
    FunctionEvaluator& evaluator_;
    CoordinateConstraints constraints_;
    
    // Optimization parameters
    double penalty_parameter_ = 1.0;
    double penalty_factor_ = 10.0;
    int max_penalty_iterations_ = 10;
};
Day 9-10: Symmetry constraints

cpp
// qcx/optimization/symmetry_constraints.hpp
class SymmetryConstraints {
public:
    // Factory
    static Result<SymmetryConstraints> Create(
        const Molecule& molecule,
        const Symmetry& symmetry
    );
    
    // Generate constraints from symmetry
    Result<CoordinateConstraints> GenerateConstraints(
        const std::string& point_group
    );
    
    // Preserve symmetry during optimization
    Result<Matrix> PreserveSymmetry(const Matrix& cartesian) const;
    Result<Vector> ProjectSymmetryGradient(const Vector& gradient) const;
    
    // Symmetry-unique coordinates
    Result<std::vector<InternalCoordinate>> UniqueCoordinates(
        const InternalCoordinateSystem& system
    ) const;
    
private:
    Molecule molecule_;
    Symmetry symmetry_;
    
    // Symmetry operation utilities
    Result<Matrix> ApplySymmetryOperation(
        const Matrix& cartesian,
        const SymmetryOperation& op
    ) const;
};
Week 3: Testing and Validation
Day 11-12: Internal coordinate tests

H2O: Cartesian ↔ internal round-trip

Benzene: automatic coordinate generation

Natural coordinates: improved convergence

Day 13-14: Constraint tests

Fixed atoms: H2O with frozen O

Distance constraint: H2 with fixed bond length

Symmetry constraint: D6h symmetry for benzene

Constrained optimization: H2O with constraints

Day 15: Integration and documentation

Internal coordinate integration

Documentation (theory + API)

Example: constrained optimization

Deliverables Checklist
□ InternalCoordinate (stretch, bend, torsion, OOP)
□ InternalCoordinateSystem (B-matrix, G-matrix)
□ NaturalInternalCoordinates (natural coordinates)
□ CoordinateConstraints (fixed, distance, angle, dihedral)
□ ConstrainedOptimizer (Lagrangian + penalty)
□ SymmetryConstraints (symmetry preservation)
□ Unit tests (coordinate transformations)
□ Integration tests (H2O, benzene)
□ Documentation
Acceptance Criteria
Cartesian ↔ internal transformation reversible to 1e-8

B-matrix correctly maps Cartesian → internal derivatives

Natural coordinates improve convergence for H2O optimization

Constraints correctly enforce fixed atoms, distances, angles

Symmetry constraints preserve point group during optimization

All tests pass on all platforms
