# Stage 3.5 Plan: Analytic Gradients (HF/DFT/MP2)

**Document Version:** 1.0  
**Date:** 2026-08-29  
**Status:** Planning  
**Parent Document:** `docs/phase3/phase3-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (agent-drafted Phase 3
plans; transformed via `tools/transform_phase3_plans.py` from the saved chat HTML).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers in the source were placeholders; the executing lane claims
the next free D-slot at kickoff.  
**Milestone:** M3.5 — Analytic MP2 gradients match numerical gradients to 1e-6  
**Duration:** 3–4 weeks  
**Decisions Expected:** D-number series claimed at kickoff (source labels were placeholders)
**Depends On:** Stage 3.2 (RI-MP2 energy frozen); can run in parallel with Stages 3.3–3.4;
**+ Phase 2 Stages 16 and 18 (hard gate, added 2026-09-17 — see the RE-HOMED block below)**

---

## 0. RE-HOMED (2026-09-17, owner-ruled) — read this before the plan below

**Two of this stage's five tasks are no longer this stage's work.** An external architecture
review found Phase 3 carrying gradients for HF/DFT/MP2 alongside RI-MP2/Laplace/SOS, local
correlation, coupled cluster and the tensor infrastructure — *"not a small add-on to an RI-MP2
phase. It is a phase of its own"* — and the owner ruled the derivative and orbital-response
**infrastructure** into **Phase 2 as stages** (see `docs/phase2/phase2-master-plan.md`'s
added-stages block and its derivative/response sequencing notes).

| Section below | Status | Owner now |
|---|---|---|
| §4.1 "Task 3.5.1: Integral Derivatives" | **RE-HOMED** | Phase 2 **Stage 16** |
| §4.2 "Task 3.5.2: CPHF Solver" | **RE-HOMED** | Phase 2 **Stage 18** |
| §4.3 "Task 3.5.3: HF Gradient" | stays here — a **consumer** of Stages 16/18 | this stage |
| §4.4 "Task 3.5.4: RI-MP2 Gradient" | stays here — a **consumer** of Stages 16/18 | this stage |
| §4.5 "Task 3.5.5: Gradient Driver Framework" | stays here — a **consumer** of Stage 18 | this stage |

**The two re-homed sections are RETAINED, not deleted**, so the record that they were planned
here survives; they are marked re-homed so no lane executes them twice. Their own text already
supplied this stage's dependency on them — §3.1 "`integrals` module: integral derivatives
(**must be added**)" and "`linalg` module: CPHF solver infrastructure" — and those two "must be
added" items are precisely what the review found unowned.

**Sequencing consequence, which is the point of the re-home:** this stage **must not start**
before Phase 2 Stages **16 and 18** land (§3.2 of the phase master plan carries this as an
entry criterion), and the DFT half of §2.2 additionally needs Phase 2 **Stage 17**. What that
*removes* is the chain that made derivative work wait on correlation: M3.5's remaining entry
criterion — "Stage 3.2: RI-MP2 energy frozen" — now sits after the infrastructure rather than
before it.

**Also unchanged:** §2.2's "DFT gradients (requires XC kernel — **Phase 2** delivers this)"
was already correct about the phase and is now correct about the stage: it is Phase 2
**Stage 17**.

---

## 1. Stage Objective

Deliver analytic gradients for HF, DFT, and RI-MP2 using the Lagrangian formulation. Establish the gradient driver framework that all later phases extend.

**Exit Criteria:** Analytic RI-MP2 gradients match numerical gradients (finite difference) to 1e-6 for H2O/cc-pVDZ; match pyscf analytic gradients to 1e-7.

---

## 2. Scope

### 2.1 In Scope
- CPHF (Z-vector) solver
- HF analytic gradients (validation baseline)
- RI-MP2 analytic gradients
- Gradient driver framework
- Validation against numerical and pyscf references

### 2.2 Out of Scope
- DFT gradients (requires XC kernel — Phase 2 delivers this)
- Laplace-MP2 gradients (Phase 7)
- CCSD gradients (Phase 4+)
- Excited-state gradients (Phase 4)

---

## 3. Dependencies

### 3.1 Upstream
- Stage 3.2: RI-MP2 energy (frozen)
- Stage 3.1: `RiIntegralProvider`
- `integrals` module: integral derivatives (must be added)
- `linalg` module: CPHF solver infrastructure

### 3.2 Downstream
- Phase 4: CCSD gradients
- Phase 6: geometry optimization (uses gradients)

---

## 4. Work Breakdown

### 4.1 Task 3.5.1: Integral Derivatives

**Owner:** Integrals developer  
**Estimated time:** 5–7 days  
**Priority:** Blocking  
**Decision:** recorded at kickoff

**Theory:**

For gradients, we need nuclear derivatives of all integral types:

**Overlap:**
```

dS_μν/dR_A = ⟨∂μ/∂R_A|ν⟩ + ⟨μ|∂ν/∂R_A⟩

```
**Kinetic:**
```

dT_μν/dR_A = ⟨∂μ/∂R_A|T|ν⟩ + ⟨μ|T|∂ν/∂R_A⟩

```
**Nuclear attraction:**
```

dV_μν/dR_A = derivative of electron-nuclear attraction

```
**Two-electron (4-index):**
```

d(μν|λσ)/dR_A = derivative of ERI

```
**Three-center RI:**
```

d(μν|P)/dR_A = derivative of RI integral

```
**Implementation approach:**

The McMurchie-Davidson engine already generates integrals via recurrence relations. The derivative integrals are computed by the same recurrence machinery, with differentiated Hermite intermediates.

**Decision (at kickoff):** Implement integral derivatives by extending the existing MD engine with a derivative recurrence path. This is a significant extension but reuses the Hermite machinery. Estimated 500-800 lines of new code in `integrals/`.

**Tests:**
1. Numerical derivative of S matches analytic (1e-8)
2. Numerical derivative of T matches analytic (1e-8)
3. Numerical derivative of V matches analytic (1e-8)
4. Numerical derivative of ERI matches analytic (1e-7)
5. Numerical derivative of RI integrals matches analytic (1e-7)

---

### 4.2 Task 3.5.2: CPHF Solver

**Owner:** Linalg developer  
**Estimated time:** 4–5 days  
**Priority:** Blocking  
**Decision:** recorded at kickoff

**Theory:**

The CPHF (Coupled-Perturbed Hartree-Fock) equation:
```

Σ_bj [δ_ab δ_ij (ε_a - ε_i) + A_ai,bj] Z_bj = -η_ai

```
where:
- A is the orbital Hessian
- η is the right-hand side (density derivative)
- Z is the Z-vector (solution)

**Implementation:**

```cpp
template <typename Backend>
class CphfSolver {
public:
    struct Input {
        const scf::RhfResult& scf_result;
        const Tensor<double, 2, Backend>& rhs;   // η_ai
        double convergence_threshold = 1e-10;
        int max_iterations = 100;
    };
    
    struct Output {
        Tensor<double, 2, Backend> z_vector;     // Z_ai
        int iterations;
        bool converged;
    };
    
    static Result<Output> Solve(const Input& input, ExecutionContext& ctx);
};
```

Algorithm options:

Iterative conjugate gradient (default)

Direct inversion (for small systems)

Preconditioned CG (for larger systems)

Decision (at kickoff): Use iterative CG with diagonal preconditioner as default. Direct inversion available for n < 1000 (small systems). The solver is wrapped behind a seam so the response module can swap in better solvers later.

### 4.3 Task 3.5.3: HF Gradient

**Owner:** Core developer
**Estimated time:** 3–4 days
**Priority:** Blocking (validation baseline)
**Decision:** recorded at kickoff

Theory:

HF gradient:

```
dE/dR_A = Σ_μν P_μν [dH_μν/dR_A] + Σ_μνλσ Γ_μνλσ [d(μν|λσ)/dR_A] + Σ_μν W_μν [dS_μν/dR_A]
```

Implementation:

```
template <typename Backend>
class HfGradient {
public:
    struct Input {
        const scf::RhfResult& scf_result;
        const Molecule& molecule;
        const BasisSet& basis;
    };
    
    struct Output {
        Tensor<double, 2, Backend> gradient;   // (n_atoms, 3)
        double gradient_rms;
        double gradient_max;
    };
    
    static Result<Output> Compute(const Input& input, ExecutionContext& ctx);
};
```

Decision (at kickoff): HF gradient is a prerequisite for MP2 gradient (provides the SCF-level terms). Implement it first as a simpler case.

### 4.4 Task 3.5.4: RI-MP2 Gradient

**Owner:** Core developer
**Estimated time:** 5–7 days
**Priority:** Blocking
**Decision:** recorded at kickoff

Theory:

RI-MP2 Lagrangian:

```
L = E_RI-MP2 + Σ_ai Z_ai F_ai + Σ_pq W_pq (S_pq - δ_pq)
```

The Z-vector satisfies CPHF with η from the MP2 density derivative.

Implementation steps:

Compute MP2 relaxed density (from amplitudes + Z-vector)

Form the one-particle density matrix P

Form the two-particle density matrix Γ (from amplitudes)

Contract with integral derivatives:

```
dE/dR = Σ_μν P_μν dH_μν/dR + Σ_μνλσ Γ_μνλσ d(μν|λσ)/dR + Σ_μν W_μν dS_μν/dR
```

For RI-MP2:

The 4-index derivative is computed from 3-index derivatives:

```
d(ia|jb)/dR = Σ_P [dB_ia^P/dR · B_jb^P + B_ia^P · dB_jb^P/dR]
```

Decision (at kickoff): RI-MP2 gradient uses the RI decomposition for integral derivatives. The 4-index derivative is never materialized; all contractions are done in 3-index space.

### 4.5 Task 3.5.5: Gradient Driver Framework

**Owner:** Integration developer
**Estimated time:** 2–3 days
**Priority:** Important
**Decision:** recorded at kickoff

Design:

```
// include/qcx/gradients/gradient_driver.hpp

template <typename Backend>
class GradientDriver {
public:
    struct Input {
        const scf::RhfResult& scf_result;
        const RiIntegralProvider<Backend>& provider;
        CorrelationAccuracy accuracy;
    };
    
    struct Output {
        Tensor<double, 2, Backend> gradient;   // (n_atoms, 3)
        double energy;                          // consistent with gradient
    };
    
    static Result<Output> ComputeHfGradient(const Input& input, ExecutionContext& ctx);
    static Result<Output> ComputeMp2Gradient(const Input& input, ExecutionContext& ctx);
};
```

Decision (at kickoff): The gradient driver is the single entry point for all gradient computations. Methods are dispatched by enum, not by separate classes.

## 6. Test Summary

## 7. Gate Review Checklist

All 23 tests pass
- [ ]
Kickoff decision recorded: integral derivative approach
- [ ]
Kickoff decision recorded: CPHF solver design
- [ ]
Kickoff decision recorded: HF gradient as baseline
- [ ]
Kickoff decision recorded: RI-MP2 gradient approach
- [ ]
Kickoff decision recorded: gradient driver framework
- [ ]
Analytic gradients match numerical to 1e-6
- [ ]
Match pyscf analytic gradients to 1e-7
- [ ]
Architecture doc §14 updated
- [ ]
## 8. Deliverables Summary

Integral derivative implementation in integrals

CphfSolver class

HfGradient class

RiMp2Gradient class

GradientDriver framework

23+ passing tests

Updated architecture doc §14

Stage 3.5 Completion: When analytic RI-MP2 gradients match numerical and pyscf references.

Next Stage: Stage 3.6 (CCSD) can begin once Stage 3.2 is complete.
