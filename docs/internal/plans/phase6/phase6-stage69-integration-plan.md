# Stage 6.9 Plan (Phase 6): Phase 6 Integration and Validation

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
End-to-end geometry optimization, TS search, and vibrational analysis workflows.

Prerequisites
All previous Phase 6 stages complete

Detailed Work Plan
Week 1: Driver Integration
Day 1-2: Geometry driver

cpp
// qcx/driver/geometry_driver.hpp
class GeometryDriver {
public:
    // Factory
    static Result<std::unique_ptr<GeometryDriver>> Create(
        const RunInput& input,
        FunctionEvaluator& evaluator
    );
    
    // Optimize geometry
    Result<GeometryResult> Optimize();
    
    // Compute frequencies
    Result<FrequencyResult> ComputeFrequencies();
    
    // Compute thermochemistry
    Result<ThermoResult> ComputeThermochemistry();
    
    // Full workflow
    Result<FullResult> RunFullWorkflow();
    
private:
    const RunInput& input_;
    FunctionEvaluator& evaluator_;
    std::unique_ptr<Minimizer> minimizer_;
    std::unique_ptr<HessianManager> hessian_manager_;
    std::unique_ptr<VibrationalAnalysis> vib_analysis_;
    
    // Helper functions
    Result<Coordinates> OptimizeGeometry();
    Result<Matrix> ComputeHessian(const Coordinates& coords);
    Result<std::vector<double>> ComputeFrequencies(const Matrix& hessian);
    Result<ThermoData> ComputeThermo(const std::vector<double>& frequencies);
};
Day 3-4: Transition state driver

cpp
// qcx/driver/ts_driver.hpp
class TransitionStateDriver {
public:
    // Factory
    static Result<std::unique_ptr<TransitionStateDriver>> Create(
        const RunInput& input,
        FunctionEvaluator& evaluator
    );
    
    // Find TS
    Result<Coordinates> FindTS();
    
    // Follow IRC
    Result<std::pair<Coordinates, Coordinates>> FollowIRC();
    
    // NEB path
    Result<std::vector<Coordinates>> ComputeNEBPath(
        const Coordinates& start,
        const Coordinates& end
    );
    
    // Full workflow
    Result<TSResult> RunFullWorkflow();
    
private:
    const RunInput& input_;
    FunctionEvaluator& evaluator_;
    std::unique_ptr<TsOptimizer> ts_optimizer_;
    std::unique_ptr<IRC> irc_;
    std::unique_ptr<NEB> neb_;
    
    // Helper functions
    Result<Coordinates> FindTransitionState();
    Result<IRC::IRCPath> ComputeIRC(const Coordinates& ts);
    Result<std::vector<Coordinates>> ComputeNEB(
        const Coordinates& start,
        const Coordinates& end
    );
};
Day 5: Result handling

cpp
// qcx/driver/optimization_result.hpp
struct GeometryResult {
    Coordinates geometry;
    double energy;
    Vector gradient;
    Matrix hessian;
    std::vector<double> frequencies;
    ThermoData thermodynamics;
    bool converged;
    int iterations;
    std::vector<double> energy_history;
    std::vector<double> gradient_history;
};

struct TSResult {
    Coordinates transition_state;
    double energy;
    Vector gradient;
    Matrix hessian;
    std::vector<double> frequencies;
    Coordinates reactant;
    Coordinates product;
    double barrier_energy;
    double reaction_energy;
    std::vector<double> irc_energies;
    std::vector<Coordinates> irc_path;
    std::vector<double> neb_energies;
    std::vector<Coordinates> neb_path;
    bool converged;
    int iterations;
};
Week 2: Validation Suite
Day 6-7: Benchmark suite

cpp
// qcx/tests/benchmark/optimization_benchmark.hpp
class OptimizationBenchmark {
public:
    // Benchmark molecules
    struct Molecule {
        std::string name;
        Coordinates geometry;
        Coordinates expected_geometry;
        double expected_energy;
        std::vector<double> expected_frequencies;
    };
    
    // Run benchmark
    static Result<BenchmarkResults> RunBenchmark(
        const std::vector<Molecule>& molecules,
        const std::vector<Method>& methods
    );
    
    // Benchmark set
    static std::vector<Molecule> GetBenchmarkSet();
};
Day 8-9: Comprehensive tests

H2O: geometry optimization, frequencies, thermochemistry

Benzene: symmetry-constrained optimization

H2O → H + OH: TS search, IRC, NEB

H + H2 → H2 + H: NEB barrier

Day 10: Performance benchmarks

Optimization scaling: H2O → benzene → C60

Hessian update performance

TS search performance

Week 3: Documentation and Release
Day 11-12: Documentation

Theory manual: geometry optimization, TS search, vibrations

API reference: all Phase 6 modules

Tutorials: geometry optimization, TS search, IRC

Examples: H2O, benzene, H2O dissociation

Day 13-14: Testing and debugging

Full test suite on all platforms

Performance benchmarks

Memory profiling

Day 15: Phase 6 release

Tag v0.6.0

Release notes

Documentation finalization

Deliverables Checklist
□ GeometryDriver (optimization, frequencies, thermochemistry)
□ TransitionStateDriver (TS, IRC, NEB)
□ Geometry and TS result handling
□ Benchmark suite
□ Validation tests
□ Performance benchmarks
□ Documentation (theory, API, tutorials)
□ Release v0.6.0
Acceptance Criteria
Geometry optimization finds H2O minimum to 1e-6 Å

Frequencies match reference to 1 cm⁻¹ for H2O

TS search finds H2O → H + OH TS correctly

IRC follows path from TS to reactants/products

NEB finds correct barrier for H + H2 → H2 + H

All tests pass on all platforms

Documentation complete and compiles without warnings

Performance benchmarks meet targets

PHASE 7: INDIVIDUAL STAGE PLANS
