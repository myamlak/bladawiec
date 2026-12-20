# Stage 7.2 Plan (Phase 7): Distributed Tensor Contraction Integration

**Parent Document:** `docs/phase7/phase7-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

---

**RE-HOMED, 2026-09-17 — this stage is no longer Phase 7's work, and the plan is kept
rather than deleted so the record that it was planned survives.**

**Why.** The external architecture review of `.claude/agent-protocol/T2/Q-084.md` found
that Phase 5 promises production multireference and explicitly correlated methods while
distributed tensor contractions sat here — *too late if Phase 5 is meant to be
production-ready*. The owner ruled the review's first option: the infrastructure moves
into **Phase 5**, ahead of the methods that need it.

**Where it went.** Three new stages of Phase 5, none of them renumbering an existing
stage:

| This plan's item | New owner |
|---|---|
| The `DistributedTensor` / `DistributedOptions` wrapper, `use_block_sparse`, `block_size` | **Stage 5.9** (block-sparse layout) and **Stage 5.10** (the distributed layer) |
| CTF-vs-TiledArray choice, Week 1 Days 1-2 | **Stage 5.10, Step 2** — decided by measurement there |
| Distributed CCSD / CASPT2 / NEVPT2, the distributed driver | **Stage 5.10, Steps 3-4** |
| Distributed QFMM's far field (this objective's "large-scale post-HF", extended) | **Stage 5.11** |

The receiving worklist is `docs/phase5/carried-forward-from-phase7.md`; the stages are
`docs/phase5/phase5-stage59-block-sparse-tensor-infrastructure-plan.md`,
`phase5-stage510-distributed-tensor-contractions-plan.md` and
`phase5-stage511-parallel-qfmm-plan.md`.

**Two facts this plan's own text got wrong, recorded so the receiver does not inherit
them.** (1) Its Prerequisites list **MPI (cluster parallelization)** as though it
existed. It does not: Phase 2's Stage 13 (the MPI-distributed Fock build) is unlanded
and deferred (user ruling 2026-09-08), with no `find_package(MPI)`, no Boost.MPI and no
`mpi.h` anywhere in the tree at HEAD `30ac4e05`. **That is the gate on the receiving
stages**, and the three-week shape below assumed it away. (2) Its `use_symmetry` and
`use_sparsity` options presupposed symmetry-shaped sparsity as the distribution's lever;
the disk-backed RI-J three-center path has a **symmetry ceiling of zero by
construction** (D140), so a receiver that partitions on symmetry gains nothing there.

**Everything below stands unedited** as the record of what was planned: the work plan,
the code sketches, the deliverables checklist and the acceptance criteria. Read it as
prior art for the receiving stages, not as a plan of record.

---

Objective
CTF/TiledArray integration for distributed post-HF tensor contractions. *Re-homed — see
the banner above.*

Prerequisites
Phase 3 correlation

Phase 5 multireference

MPI (cluster parallelization) — **not a prerequisite, an unlanded dependency: Phase 2
Stage 13. See the banner.**

Detailed Work Plan
Week 1: Library Selection and Integration
Day 1-2: CTF vs TiledArray evaluation

Performance benchmarks

Memory usage comparison

Scalability testing

Integration difficulty assessment

Day 3-4: Distributed tensor wrapper

cpp
// qcx/distributed/tensor.hpp
template<typename T, int Rank>
class DistributedTensor {
public:
    // Constructors
    static Result<std::unique_ptr<DistributedTensor>> Create(
        const std::array<int, Rank>& dimensions,
        const DistributedOptions& options
    );
    
    // Accessors
    T Get(const std::array<int, Rank>& indices) const;
    void Set(const std::array<int, Rank>& indices, const T& value);
    
    // Contractions
    Result<DistributedTensor> Contract(
        const DistributedTensor& A,
        const std::vector<int>& a_indices,
        const DistributedTensor& B,
        const std::vector<int>& b_indices,
        const std::vector<int>& c_indices
    );
    
    // Symmetry handling
    void ApplySymmetry(const SymmetryPolicy& symmetry);
    
    // Distributed operations
    void Redistribute(const DistributedOptions& options);
    void Gather();
    void Scatter();
    
    // I/O
    void Save(const std::string& filename);
    void Load(const std::string& filename);
    
private:
    std::unique_ptr<DistributedTensorImpl> impl_;
};
Day 5: Distributed options

cpp
// qcx/distributed/options.hpp
struct DistributedOptions {
    enum Library { kCTF, kTiledArray };
    Library library = kCTF;
    
    int n_processes = -1;  // -1 = use all
    std::string backend = "cpu";  // cpu, cuda, hip, sycl
    bool use_gpu = false;
    bool use_symmetry = true;
    bool use_sparsity = false;
    
    // Memory options
    size_t memory_limit = 1024 * 1024 * 1024;  // 1GB
    double memory_factor = 0.8;
    
    // Performance options
    bool use_block_sparse = true;
    bool use_block_cyclic = true;
    int block_size = 32;
};
Week 2: Distributed Methods
Day 6-7: Distributed CCSD

cpp
// qcx/distributed/ccsd.hpp
class DistributedCCSD {
public:
    // Factory
    static Result<std::unique_ptr<DistributedCCSD>> Create(
        const ScfResult& scf,
        const DistributedOptions& options
    );
    
    // Compute CCSD
    Result<double> Compute();
    
    // Amplitudes
    Result<DistributedTensor<double, 4>> GetT1() const;
    Result<DistributedTensor<double, 8>> GetT2() const;
    
private:
    ScfResult scf_;
    DistributedOptions options_;
    
    // Distributed tensors
    std::unique_ptr<DistributedTensor<double, 4>> t1_;
    std::unique_ptr<DistributedTensor<double, 8>> t2_;
    std::unique_ptr<DistributedTensor<double, 4>> fock_;
    std::unique_ptr<DistributedTensor<double, 4>> integrals_;
    
    // Helper functions
    Result<void> BuildIntegrals();
    Result<void> InitializeAmplitudes();
    Result<void> Iterate();
    Result<double> ComputeEnergy();
};
Day 8: Distributed CASPT2

cpp
// qcx/distributed/caspt2.hpp
class DistributedCASPT2 {
public:
    // Factory
    static Result<std::unique_ptr<DistributedCASPT2>> Create(
        const CasscfSolver& casscf,
        const DistributedOptions& options
    );
    
    // Compute CASPT2
    Result<double> Compute();
    
private:
    CasscfSolver casscf_;
    DistributedOptions options_;
    
    // Distributed tensors
    std::unique_ptr<DistributedTensor<double, 4>> integrals_;
    std::unique_ptr<DistributedTensor<double, 4>> fock_;
    std::unique_ptr<DistributedTensor<double, 4>> density_;
    
    // Helper functions
    Result<void> BuildIntegrals();
    Result<void> BuildDensity();
    Result<double> ComputeEnergy();
};
Day 9-10: Distributed driver

cpp
// qcx/distributed/driver.hpp
class DistributedDriver {
public:
    // Factory
    static Result<std::unique_ptr<DistributedDriver>> Create(
        const RunInput& input,
        const DistributedOptions& options
    );
    
    // Run distributed calculation
    Result<DistributedResult> Run();
    
    // Methods
    enum Method {
        kCCSD,
        kCCSD_T,
        kCASPT2,
        kNEVPT2
    };
    
private:
    const RunInput& input_;
    DistributedOptions options_;
    
    // Method-specific drivers
    Result<double> RunCCSD();
    Result<double> RunCCSD_T();
    Result<double> RunCASPT2();
    Result<double> RunNEVPT2();
};
Week 3: Testing and Validation
Day 11-12: Distributed tests

CCSD: serial vs. distributed for H2O

CASPT2: serial vs. distributed for H2O

Scaling: distributed CCSD for C60

Day 13-14: Performance benchmarks

Scaling benchmarks

Memory usage benchmarks

I/O benchmarks

Day 15: Documentation

Distributed tensor API

Method-specific documentation

Scaling results

Deliverables Checklist — *all re-homed to Phase 5 Stages 5.9-5.11; ticked by the
receiver, not by this stage*
□ CTF/TiledArray integration
□ DistributedTensor wrapper
□ Distributed CCSD
□ Distributed CASPT2
□ Distributed NEVPT2
□ Distributed driver
□ Unit tests
□ Integration tests
□ Documentation
Acceptance Criteria — *re-homed with the deliverables; Stage 5.10 carries these and
adds the no-MPI conformance leg*
Distributed CCSD matches serial for H2O to 1e-8

Distributed CASPT2 matches serial for H2O to 1e-8

Distributed calculations scale to 64+ cores

Memory usage scales linearly with cores

All tests pass on all platforms
