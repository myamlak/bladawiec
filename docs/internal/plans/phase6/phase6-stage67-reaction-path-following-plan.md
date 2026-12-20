# Stage 6.7 Plan (Phase 6): Reaction Path Following

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
IRC and NEB for reaction path following.

Prerequisites
Stage 6.4 (TS Optimizer)

Stage 6.2 (Gradient implementations)

Detailed Work Plan
Week 1: IRC Implementation
Day 1-2: IRC solver

cpp
// qcx/optimization/irc.hpp
class IRC {
public:
    // Factory
    static Result<std::unique_ptr<IRC>> Create(
        FunctionEvaluator& evaluator,
        const Coordinates& ts_coords,
        const IRCOptions& options
    );
    
    // Follow IRC
    Result<std::pair<Coordinates, Coordinates>> FollowIRC();
    
    // Options
    struct Options {
        double step_size = 0.1;  // amu^(1/2) bohr
        double integration_tolerance = 1e-6;
        double convergence_tolerance = 1e-4;
        int max_steps = 1000;
        bool mass_weighted = true;
        bool forward_backward = true;
    };
    
    // IRC path
    struct IRCPath {
        std::vector<Coordinates> coords;
        std::vector<double> energies;
        std::vector<double> arc_lengths;
    };
    
private:
    FunctionEvaluator& evaluator_;
    Coordinates ts_coords_;
    Options options_;
    
    // Integration methods
    Result<IRCPath> EulerMethod(const Vector& gradient);
    Result<IRCPath> RK4Method(const Vector& gradient);
    Result<IRCPath> PredictorCorrector(const Vector& gradient);
    
    // Helper functions
    Result<Vector> ComputeGradient(const Coordinates& coords);
    Result<double> ComputeEnergy(const Coordinates& coords);
    Result<double> ComputeArcLength(const Coordinates& c1, const Coordinates& c2);
};
Day 3-4: IRC optimization

cpp
// qcx/optimization/irc_optimizer.hpp
class IRCOptimizer {
public:
    // Optimize along IRC
    static Result<Coordinates> OptimizePath(
        const IRC::IRCPath& path,
        FunctionEvaluator& evaluator
    );
    
    // Find minimum along path
    static Result<Coordinates> FindMinimum(
        const IRC::IRCPath& path,
        FunctionEvaluator& evaluator
    );
    
    // Locate saddle point along path
    static Result<Coordinates> FindSaddle(
        const IRC::IRCPath& path,
        FunctionEvaluator& evaluator
    );
    
    // Compute energy profile
    static Result<std::vector<double>> EnergyProfile(
        const IRC::IRCPath& path,
        FunctionEvaluator& evaluator
    );
};
Day 5: NEB refinement

cpp
// qcx/optimization/neb_refinement.hpp
class NEBRefinement {
public:
    // Refine NEB path with IRC
    static Result<IRC::IRCPath> RefineWithIRC(
        const std::vector<Coordinates>& neb_path,
        FunctionEvaluator& evaluator
    );
    
    // Interpolate path
    static Result<std::vector<Coordinates>> InterpolatePath(
        const Coordinates& start,
        const Coordinates& end,
        int n_points
    );
    
    // Re-parameterize path
    static Result<std::vector<Coordinates>> Reparameterize(
        const std::vector<Coordinates>& path,
        int n_points
    );
    
    // Compute tangent vectors
    static Result<std::vector<Vector>> ComputeTangents(
        const std::vector<Coordinates>& path
    );
};
Week 2: NEB and String Methods
Day 6-7: NEB with constraints

cpp
// qcx/optimization/neb_constrained.hpp
class NEBConstrained {
public:
    // NEB with constraints (fixed atoms, etc.)
    static Result<std::vector<Coordinates>> ComputeConstrainedPath(
        FunctionEvaluator& evaluator,
        const Coordinates& start,
        const Coordinates& end,
        const CoordinateConstraints& constraints,
        const NEB::Options& options
    );
    
    // NEB with symmetry
    static Result<std::vector<Coordinates>> ComputeSymmetryPath(
        FunctionEvaluator& evaluator,
        const Coordinates& start,
        const Coordinates& end,
        const Symmetry& symmetry,
        const NEB::Options& options
    );
    
    // NEB with variable spring constants
    static Result<std::vector<Coordinates>> ComputeAdaptivePath(
        FunctionEvaluator& evaluator,
        const Coordinates& start,
        const Coordinates& end,
        const NEB::Options& options
    );
};
Day 8: String method integration

cpp
// qcx/optimization/string_integration.hpp
class StringIntegration {
public:
    // String method with NEB initialization
    static Result<std::vector<Coordinates>> StringNEB(
        FunctionEvaluator& evaluator,
        const Coordinates& start,
        const Coordinates& end,
        const StringMethod::Options& options
    );
    
    // Growing string with NEB
    static Result<std::vector<Coordinates>> GrowingStringNEB(
        FunctionEvaluator& evaluator,
        const Coordinates& start,
        const Coordinates& end,
        const StringMethod::Options& options
    );
    
    // Simplified string method
    static Result<std::vector<Coordinates>> SimplifiedString(
        FunctionEvaluator& evaluator,
        const Coordinates& start,
        const Coordinates& end,
        int n_images,
        double convergence_tolerance
    );
};
Day 9-10: Reaction path analysis

cpp
// qcx/optimization/path_analysis.hpp
class PathAnalysis {
public:
    // Analyze reaction path
    static Result<ReactionData> AnalyzePath(
        const std::vector<Coordinates>& path,
        const std::vector<double>& energies
    );
    
    // Reaction data
    struct ReactionData {
        double barrier_energy;
        double reaction_energy;
        Coordinates reactant_minimum;
        Coordinates product_minimum;
        Coordinates transition_state;
        std::vector<double> energy_profile;
        std::vector<double> arc_lengths;
    };
    
    // Find stationary points
    static Result<std::vector<Coordinates>> FindStationaryPoints(
        const std::vector<Coordinates>& path,
        const std::vector<double>& energies
    );
    
    // Compute curvature
    static Result<std::vector<double>> ComputeCurvature(
        const std::vector<Coordinates>& path
    );
    
    // Visualize path
    static Result<void> SavePathXYZ(
        const std::vector<Coordinates>& path,
        const std::string& filename
    );
};
Week 3: Testing and Validation
Day 11-12: IRC tests

H2O → H + OH: IRC from TS

IRC vs. NEB for same reaction

IRC convergence test

Day 13-14: NEB and path tests

H + H2 → H2 + H: NEB barrier

H2O → H + OH: NEB vs. IRC

Path analysis: barrier height, reaction energy

Day 15: Integration and documentation

Reaction path integration

Documentation (theory + API)

Example: H2O dissociation

Deliverables Checklist
□ IRC (Euler, RK4, predictor-corrector)
□ IRCOptimizer (path optimization)
□ NEBRefinement (NEB + IRC refinement)
□ NEBConstrained (constraints, symmetry)
□ StringIntegration (string + NEB)
□ PathAnalysis (barrier, reaction energy)
□ Unit tests (IRC, NEB)
□ Integration tests (H2O dissociation)
□ Documentation
Acceptance Criteria
IRC follows path from TS to reactants/products for H2O

NEB finds correct barrier for H + H2 → H2 + H

IRC and NEB agree for H2O dissociation

Path analysis correctly identifies barrier and reaction energy

All tests pass on all platforms
