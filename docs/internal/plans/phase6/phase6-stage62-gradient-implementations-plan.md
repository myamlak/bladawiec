# Stage 6.2 Plan (Phase 6): Gradient Implementations for All Methods

**Parent Document:** `docs/phase6/phase6-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

**CONSUMER (2026-09-17, owner-ruled) — read before the plan below.** The **machinery** this
stage's HF and DFT gradients call is no longer unowned; it is **Phase 2 Stages 16, 17 and 18**
(added 2026-09-17: derivative integral infrastructure, the DFT derivative layer = grid +
functional derivatives, CPHF/CPKS orbital response). **The gradient *implementations* stay in
this stage** — only the dependency edges change:

| This stage's deliverable | Consumes |
|---|---|
| `ScfGradient` (RHF, UHF) | Phase 2 **Stage 16 + Stage 18** |
| `DftGradient` | Phase 2 **Stage 16 + Stage 17 + Stage 18** |
| `Mp2Gradient`, `CcsdGradient`, `CcsdTGradient` | Phase 3 (3.5/3.6) — unchanged |
| `CasscfGradient`, `Caspt2Gradient`, `Nevpt2Gradient`, `DmrgGradient` | Phase 5 — unchanged |
| `ResponseGradient` (TDDFT/TDA, EOM-CC) | Phase 4 (4.1/4.2/4.4) — unchanged |

**What that buys:** the **HF/DFT subset alone** unblocks Phase 6 Stages 6.3, 6.4, 6.7 and 6.8 —
**HF and DFT geometry optimisation and TS search land immediately after the derivative work**,
without waiting for correlated gradients (the review's proposal; the master plan's "Dependency
correction" block carries the full statement). Schedule the HF/DFT slice as its own first
increment.

Objective
Analytic gradients for all methods from Phases 1-5.

Prerequisites
Stage 6.1 (FunctionEvaluator, GradientDriver)

Phase 1-5 method implementations

Detailed Work Plan
Week 1: SCF and DFT Gradients
Day 1-2: SCF gradients

cpp
// qcx/gradients/scf_gradient.hpp
class ScfGradientEvaluator : public FunctionEvaluator<ScfGradientEvaluator> {
public:
    // Factory
    static Result<std::unique_ptr<ScfGradientEvaluator>> Create(
        const Molecule& molecule,
        const BasisSet& basis,
        const ScfOptions& options
    );
    
    // FunctionEvaluator implementation
    Result<double> ComputeEnergyImpl(const Coordinates& coords) override;
    Result<Vector> ComputeGradientImpl(const Coordinates& coords) override;
    Result<Matrix> ComputeHessianImpl(const Coordinates& coords) override;
    bool HasHessian() const override { return true; }
    
private:
    Molecule molecule_;
    BasisSet basis_;
    ScfOptions options_;
    
    // Gradient computation
    Result<Vector> ComputeRHFGradient();
    Result<Vector> ComputeUHFGradient();
    Result<Vector> ComputeDFTGradient();
    
    // Density matrix derivatives
    Result<Matrix> ComputeDensityDerivative(
        const Matrix& mo_coeffs,
        const Vector& mo_energies
    );
};
Day 3: DFT gradients with Libxc

cpp
// qcx/gradients/dft_gradient.hpp
class DftGradientEvaluator : public ScfGradientEvaluator {
public:
    // Factory
    static Result<std::unique_ptr<DftGradientEvaluator>> Create(
        const Molecule& molecule,
        const BasisSet& basis,
        const DftOptions& options
    );
    
    // Gradient computation
    Result<Vector> ComputeDFTGradient();
    
private:
    DftOptions options_;
    std::unique_ptr<XC> xc_;
    
    // XC contributions
    Result<Matrix> ComputeXCContribution();
    Result<Matrix> ComputeXCEnergyDerivative();
    Result<Matrix> ComputeXCGradientContribution();
};
Day 4: Response gradients (TDDFT, EOM-CC)

cpp
// qcx/gradients/response_gradient.hpp
class ResponseGradientEvaluator : public FunctionEvaluator<ResponseGradientEvaluator> {
public:
    // Factory
    static Result<std::unique_ptr<ResponseGradientEvaluator>> Create(
        const ScfResult& scf,
        const ResponseOptions& options
    );
    
    // FunctionEvaluator implementation
    Result<double> ComputeEnergyImpl(const Coordinates& coords) override;
    Result<Vector> ComputeGradientImpl(const Coordinates& coords) override;
    Result<Matrix> ComputeHessianImpl(const Coordinates& coords) override;
    bool HasHessian() const override { return true; }
    
private:
    ScfResult scf_;
    ResponseOptions options_;
    
    // Gradient components
    Result<Vector> ComputeTDDFTGradient();
    Result<Vector> ComputeEOMCCGradient();
    Result<Vector> ComputeZVectorContribution();
};
Week 2: Correlation Gradients
Day 5-6: MP2 gradients

cpp
// qcx/gradients/mp2_gradient.hpp
class Mp2GradientEvaluator : public FunctionEvaluator<Mp2GradientEvaluator> {
public:
    // Factory
    static Result<std::unique_ptr<Mp2GradientEvaluator>> Create(
        const ScfResult& scf,
        const Mp2Options& options
    );
    
    // FunctionEvaluator implementation
    Result<double> ComputeEnergyImpl(const Coordinates& coords) override;
    Result<Vector> ComputeGradientImpl(const Coordinates& coords) override;
    Result<Matrix> ComputeHessianImpl(const Coordinates& coords) override;
    bool HasHessian() const override { return false; }
    
private:
    ScfResult scf_;
    Mp2Options options_;
    
    // MP2 gradient components
    Result<Vector> ComputeMP2Gradient();
    Result<Vector> ComputeRIMP2Gradient();
    
    // Z-vector
    Result<Vector> SolveZVector();
};
Day 7: CCSD gradients

cpp
// qcx/gradients/ccsd_gradient.hpp
class CcsdGradientEvaluator : public FunctionEvaluator<CcsdGradientEvaluator> {
public:
    // Factory
    static Result<std::unique_ptr<CcsdGradientEvaluator>> Create(
        const ScfResult& scf,
        const CcsdOptions& options
    );
    
    // FunctionEvaluator implementation
    Result<double> ComputeEnergyImpl(const Coordinates& coords) override;
    Result<Vector> ComputeGradientImpl(const Coordinates& coords) override;
    Result<Matrix> ComputeHessianImpl(const Coordinates& coords) override;
    bool HasHessian() const override { return false; }
    
private:
    ScfResult scf_;
    CcsdOptions options_;
    
    // CCSD gradient components
    Result<Vector> ComputeCCSDGradient();
    Result<Vector> ComputeCCSDTGradient();
    
    // One- and two-particle density matrices
    Result<Matrix> ComputeOnePDM();
    Result<Tensor4D> ComputeTwoPDM();
    
    // Z-vector
    Result<Vector> SolveZVector();
};
Day 8: CASSCF gradients

cpp
// qcx/gradients/casscf_gradient.hpp
class CasscfGradientEvaluator : public FunctionEvaluator<CasscfGradientEvaluator> {
public:
    // Factory
    static Result<std::unique_ptr<CasscfGradientEvaluator>> Create(
        const CasscfSolver& casscf
    );
    
    // FunctionEvaluator implementation
    Result<double> ComputeEnergyImpl(const Coordinates& coords) override;
    Result<Vector> ComputeGradientImpl(const Coordinates& coords) override;
    Result<Matrix> ComputeHessianImpl(const Coordinates& coords) override;
    bool HasHessian() const override { return false; }
    
private:
    CasscfSolver casscf_;
    
    // CASSCF gradient components
    Result<Vector> ComputeCASSCFGradient();
    Result<Vector> ComputeOrbitalGradient();
    Result<Vector> ComputeCIGradient();
    Result<Vector> ComputeZVector();
};
Week 3: Testing and Validation
Day 9-10: CASPT2 and NEVPT2 gradients

cpp
// qcx/gradients/caspt2_gradient.hpp
class Caspt2GradientEvaluator : public FunctionEvaluator<Caspt2GradientEvaluator> {
public:
    // Factory
    static Result<std::unique_ptr<Caspt2GradientEvaluator>> Create(
        const CasscfSolver& casscf,
        const Caspt2Options& options
    );
    
    // FunctionEvaluator implementation
    Result<double> ComputeEnergyImpl(const Coordinates& coords) override;
    Result<Vector> ComputeGradientImpl(const Coordinates& coords) override;
    Result<Matrix> ComputeHessianImpl(const Coordinates& coords) override;
    bool HasHessian() const override { return false; }
    
private:
    CasscfSolver casscf_;
    Caspt2Options options_;
    
    // CASPT2 gradient components
    Result<Vector> ComputeCASPT2Gradient();
    Result<Vector> ComputeZVector();
};

// qcx/gradients/nevpt2_gradient.hpp
class Nevpt2GradientEvaluator : public FunctionEvaluator<Nevpt2GradientEvaluator> {
public:
    // Similar to CASPT2 gradient
    Result<Vector> ComputeNEVPT2Gradient();
};
Day 11-12: Comprehensive gradient tests

H2O: SCF, MP2, CCSD gradients vs. numerical

H2O: CASSCF, CASPT2 gradients vs. numerical

H2O: TDDFT, EOM-CC gradients vs. numerical

Day 13-14: Gradient validation suite

Molecular geometries: H2O, NH3, CH4, C2H4

Methods: HF, DFT, MP2, CCSD, CASSCF, CASPT2

Numerical vs. analytic gradients

Day 15: Documentation and integration

Gradient evaluator integration

Documentation (theory + API)

Performance benchmarks

Deliverables Checklist
□ SCF gradients (RHF, UHF, RKS, UKS)
□ DFT gradients (with Libxc)
□ Response gradients (TDDFT, EOM-CC)
□ MP2 gradients (conventional + RI)
□ CCSD gradients (CCSD, CCSD(T))
□ CASSCF gradients
□ CASPT2 gradients
□ NEVPT2 gradients
□ Gradient validation suite
□ Unit tests (all gradient implementations)
□ Integration tests (H2O, NH3, CH4, C2H4)
□ Documentation
Acceptance Criteria
All gradients match numerical to 1e-6 for H2O

MP2 gradient matches pyscf to 1e-6 for H2O

CCSD gradient matches pyscf to 1e-6 for H2O

CASSCF gradient matches pyscf to 1e-6 for H2O

CASPT2 gradient matches pyscf to 1e-6 for H2O

All tests pass on all platforms
