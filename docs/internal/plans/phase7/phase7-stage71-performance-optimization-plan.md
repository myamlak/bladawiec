# Stage 7.1 Plan (Phase 7): Performance Optimization Pass

**Parent Document:** `docs/phase7/phase7-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Identify and fix performance bottlenecks in all modules.

Prerequisites
Phases 1-6 complete

Detailed Work Plan
Week 1: Profiling Framework
Day 1-2: Performance profiling

cpp
// qcx/performance/profiler.hpp
class PerformanceProfiler {
public:
    // Profile function
    template<typename F>
    static ProfileResult Profile(const std::string& name, F&& func);
    
    // Profile result
    struct ProfileResult {
        std::string name;
        double wall_time;  // seconds
        double cpu_time;   // seconds
        size_t memory_usage;  // bytes
        std::vector<ProfileResult> children;
    };
    
    // Start/stop
    static void StartProfiling();
    static void StopProfiling();
    static void ResetProfiling();
    static void SaveReport(const std::string& filename);
    
    // Markers
    static void Mark(const std::string& name);
    static void MarkValue(const std::string& name, double value);
};

// RAII profiler
class ScopedProfiler {
public:
    ScopedProfiler(const std::string& name);
    ~ScopedProfiler();
private:
    std::string name_;
    std::chrono::high_resolution_clock::time_point start_;
};
Day 3-4: Memory profiler

cpp
// qcx/performance/memory_profiler.hpp
class MemoryProfiler {
public:
    // Memory usage
    static size_t CurrentMemoryUsage();
    static size_t PeakMemoryUsage();
    static size_t MemoryAllocated();
    static size_t MemoryFreed();
    
    // Track allocations
    static void TrackAllocation(size_t size, const std::string& tag);
    static void TrackDeallocation(size_t size, const std::string& tag);
    
    // Memory report
    struct AllocationReport {
        std::string tag;
        size_t total_allocated;
        size_t current_usage;
        size_t peak_usage;
    };
    
    static std::vector<AllocationReport> GenerateReport();
    static void SaveReport(const std::string& filename);
    
    // Track specific module
    static void StartTracking(const std::string& module);
    static void StopTracking(const std::string& module);
};
Day 5: Performance benchmarks

cpp
// qcx/performance/benchmark.hpp
class PerformanceBenchmark {
public:
    // Benchmark functions
    template<typename F>
    static BenchmarkResult Run(const std::string& name, F&& func, int iterations = 1000);
    
    // Benchmark result
    struct BenchmarkResult {
        std::string name;
        double average_time;    // seconds
        double min_time;        // seconds
        double max_time;        // seconds
        double std_dev;         // seconds
        int iterations;
        size_t memory_usage;
    };
    
    // Scaling benchmark
    static std::vector<BenchmarkResult> RunScaling(
        const std::string& name,
        const std::vector<int>& sizes,
        std::function<void(int)> func,
        int iterations = 100
    );
    
    // Save benchmark results
    static void SaveResults(const std::string& filename);
};
Week 2: Optimization Targets
Day 6-7: SCF optimization

DIIS convergence optimization

Fock matrix construction screening

Memory usage reduction

GPU kernel optimization

Day 8-9: Integral optimization

Screening thresholds optimization

QFMM tree traversal optimization

THC/LSDF rank selection

RI contraction optimization

Day 10: Post-HF optimization

Tensor contraction optimization

Memory management for large tensors

Distributed tensor contractions

GPU acceleration optimization

Week 3: Performance Pass
Day 11-12: Optimization implementation

Implement identified optimizations

Profile before/after

Verify correctness

Day 13-14: Performance validation

Run full benchmark suite

Compare performance

Document improvements

Day 15: Documentation

Performance optimization guide

Benchmark results

Optimization recommendations

Deliverables Checklist
□ PerformanceProfiler (profiling framework)
□ MemoryProfiler (memory tracking)
□ PerformanceBenchmark (benchmarking)
□ SCF optimization pass
□ Integral optimization pass
□ Post-HF optimization pass
□ Performance validation
□ Documentation
Acceptance Criteria
Profiling framework works for all modules

Memory usage reduced by 20% in SCF

Integral evaluation speed improved by 30%

Post-HF tensor contractions improved by 25%

All tests pass with optimized code
