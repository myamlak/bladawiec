# Stage 5.8 Plan (Phase 5): Phase 5 Integration and Validation

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
End-to-end multireference + F12 workflows, validation against benchmark set.

Prerequisites
All previous Phase 5 stages complete

Detailed Work Plan
Week 1: Driver Integration
Day 1-2: Multireference driver

cpp
// qcx/driver/multireference_driver.hpp
class MultireferenceDriver {
public:
    // Factory
    static Result<std::unique_ptr<MultireferenceDriver>> Create(
        const RunInput& input,
        const ScfResult& scf
    );
    
    // Run full multireference workflow
    Result<MultireferenceResult> Run();
    
    // Individual methods
    Result<Caspt2Result> RunCASPT2();
    Result<Nevpt2Result> RunNEVPT2();
    Result<F12Result> RunF12();
    Result<DmrgResult> RunDMRG();
    
    // Methods
    enum Method {
        kCASPT2,
        kNEVPT2,
        kCASPT2_F12,
        kNEVPT2_F12,
        kDMRG_CASPT2,
        kDMRG_NEVPT2
    };
    
private:
    const RunInput& input_;
    ScfResult scf_;
    std::unique_ptr<CasscfSolver> casscf_;
    
    // Helper functions
    Result<void> SetupCASSCF();
    Result<void> SetupPerturbation();
    Result<void> SetupF12();
    Result<void> SetupDMRG();
};
Day 3-4: State-average driver

cpp
// qcx/driver/state_average_driver.hpp
class StateAverageDriver {
public:
    // Factory
    static Result<std::unique_ptr<StateAverageDriver>> Create(
        const RunInput& input,
        const ScfResult& scf,
        const std::vector<double>& weights
    );
    
    // Run SA-CASSCF + SA-CASPT2
    Result<StateAverageResult> Run();
    
    // Excited states
    Result<std::vector<double>> ComputeExcitedStates(int n_states);
    Result<std::vector<double>> ComputeTransitionDipoles();
    
private:
    const RunInput& input_;
    ScfResult scf_;
    std::vector<double> weights_;
    
    std::unique_ptr<StateAveragedCasscf> sacasscf_;
    std::unique_ptr<MsCaspt2Solver> mscaspt2_;
};
Day 5: Conical intersection driver

cpp
// qcx/driver/ci_driver.hpp
class ConicalIntersectionDriver {
public:
    // Factory
    static Result<std::unique_ptr<ConicalIntersectionDriver>> Create(
        const RunInput& input,
        const ScfResult& scf
    );
    
    // Locate minimum energy conical intersection (MECI)
    Result<Geometry> FindMECI(
        const std::vector<int>& state_indices
    );
    
private:
    const RunInput& input_;
    ScfResult scf_;
    
    // Helper functions
    Result<Geometry> OptimizeGradient(const Geometry& geom, int state);
    Result<double> ComputeEnergyGap(const Geometry& geom);
    Result<Vector> ComputeBranchingPlane(const Geometry& geom);
};
Week 2: Validation Suite
Day 6-7: Benchmark suite

cpp
// qcx/tests/benchmark/multireference_benchmark.hpp
class MultireferenceBenchmark {
public:
    // Benchmark molecules
    struct Molecule {
        std::string name;
        Molecule geom;
        BasisSet basis;
        ActiveSpace active;
        double caspt2_reference;
        double nevpt2_reference;
        double f12_reference;
    };
    
    // Run benchmark
    static Result<BenchmarkResults> RunBenchmark(
        const std::vector<Molecule>& molecules,
        const std::vector<Method>& methods
    );
    
    // Compare to references
    static Result<double> CompareToReference(
        const double computed,
        const double reference,
        double tolerance
    );
    
    // Benchmark set
    static std::vector<Molecule> GetBenchmarkSet();
};
Day 8-9: Comprehensive tests

H2O CAS(2,2): CASPT2, NEVPT2, CASPT2-F12

Benzene CAS(6,6): CASPT2, NEVPT2

Fe-porphyrin: DMRG-CASPT2

Transition metal complexes: CASPT2 vs. NEVPT2

Day 10: Performance benchmarks

CASPT2 scaling: benzene → C60

DMRG scaling: trans-polyacetylene

THC/LSDF scaling: benzene → C60

Week 3: Documentation and Release
Day 11-12: Documentation

Theory manual: multireference methods

API reference: all Phase 5 modules

Tutorials: CASPT2, NEVPT2, DMRG-CASPT2

Examples: H2O, benzene, Fe-porphyrin

Day 13-14: Testing and debugging

Full test suite on all platforms

Performance benchmarks

Memory profiling

Day 15: Phase 5 release

Tag v0.5.0

Release notes

Documentation finalization

Deliverables Checklist
□ MultireferenceDriver (end-to-end workflow)
□ StateAverageDriver (SA-CASSCF, SA-CASPT2)
□ ConicalIntersectionDriver (MECI)
□ Benchmark suite (H2O, benzene, Fe-porphyrin)
□ Validation tests vs. pyscf, Molpro, ORCA
□ Performance benchmarks
□ Documentation (theory, API, tutorials)
□ Release v0.5.0
Acceptance Criteria
CASPT2 energy matches reference (pyscf/Molpro) to 1e-6 for H2O

NEVPT2 energy matches reference to 1e-6 for H2O

CASPT2-F12 energy matches reference to 1e-5 for H2O

DMRG-CASPT2 matches CASPT2 to 1e-5 for H2O

All tests pass on all platforms

Documentation complete and compiles without warnings

Performance benchmarks meet targets (CASPT2 for benzene < 1 hour)

PHASE 6: INDIVIDUAL STAGE PLANS
