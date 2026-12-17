# Stage 3.7 Plan: CCSD(T) (RI-based, GPU-Accelerated Triples)

**Document Version:** 1.0  
**Date:** 2026-08-29  
**Status:** Planning  
**Parent Document:** `docs/phase3/phase3-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (agent-drafted Phase 3
plans; transformed via `tools/transform_phase3_plans.py` from the saved chat HTML).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers in the source were placeholders; the executing lane claims
the next free D-slot at kickoff.  
**Milestone:** M3.7 — CCSD(T) energies match reference to 1e-7  
**Duration:** 3–4 weeks  
**Decisions Expected:** D-number series claimed at kickoff (source labels were placeholders)
**Depends On:** Stage 3.6 (CCSD)

---

## 1. Stage Objective

Deliver CCSD(T) — the "gold standard" of quantum chemistry — with RI integrals and GPU acceleration for the triples correction.

**Exit Criteria:** CCSD(T)/cc-pVDZ energies match pyscf to 1e-7 for H2O, HF, N2, CO.

---

## 2. Scope

### 2.1 In Scope
- (T) triples correction
- RI-based integral contraction for triples
- GPU acceleration of triples (cuBLAS)
- `[method.ccsd_t]` input schema

### 2.2 Out of Scope
- CCSDT (full triples)
- CCSDT(Q) (quadruples)
- Open-shell CCSD(T) (Phase 5)

---

## 3. Dependencies

### 3.1 Upstream
- Stage 3.6: CCSD amplitudes (T1, T2)
- Stage 3.2: RI-MP2 (infrastructure)
- CUDA backend (D57)

### 3.2 Downstream
- Phase 4: EOM-CCSD(T)
- Phase 5: CASPT2

---

## 4. Work Breakdown

### 4.1 Task 3.7.1: (T) Triples Correction

**Owner:** Core developer  
**Estimated time:** 5–7 days  
**Priority:** Blocking  
**Decision:** recorded at kickoff

**Theory:**

The (T) correction:
```

E_(T) = Σ_ijk Σ_abc [t_ijk^abc · (ia|jb|kc)] / (ε_i + ε_j + ε_k - ε_a - ε_b - ε_c)

```
where t_ijk^abc are the triples amplitudes (approximated from T1 and T2).

**RI formulation:**

The triples amplitudes are formed from RI integrals:
```

t_ijk^abc = [Σ_P (B_ia^P B_jb^P B_kc^P + permutations)] / Δ_ijk^abc

```
**Implementation (corrected 2026-08-30, scaling-audit fixes P-H, D103 — A811 §(a)
finding 4):** the triples correction stays **O(O³V⁴) = O(N⁷) with RI** — RI cheapens
the (ia|jb) source (the 3c tensors are O(N³) to build), changing the prefactor, not the
power. The Σ_P B·B·B sketch above is O(n_aux·O³V³) ≈ N⁷ as written; there is no O(N⁶)
form. GPU acceleration changes the constant: at N=800 (O³V⁴ = 1.04e18 flops), ~29 h at
10 TFLOP/s — the (T) ceiling is wall-clock plus the (ia|jb) routing, not the V³ batch
(see below). **The (T) working set is ~5·V³ per (i,j) batch — 1.7 GB per intermediate at
V=600, ~7–10 GB per batch — and fits the 16 GiB cap at N ≤ 1000 ONLY if the 115 GB
(ia|jb) source (N=800) streams from the D53-derived store or recomputes; the routing:
Stage 3.7 claims the `/derived/mo_integrals/iajb` writer (D103, A811 §(b) finding 2) and
the per-(i,j)-batch stream/recompute fallback is decided at kickoff, never assumed.**

**Decision (at kickoff):** The triples correction uses the standard RI formulation with Laplace-transform optional (defer Laplace to Phase 7).

---

### 4.2 Task 3.7.2: GPU Acceleration

**Owner:** GPU developer  
**Estimated time:** 4–5 days  
**Priority:** Important  
**Decision:** recorded at kickoff

**Implementation:** The triples contraction is a series of batched GEMMs. These are dispatched to cuBLAS via the D23 seam.

**Decision (at kickoff):** GPU acceleration is limited to the triples contraction (the dominant cost). CCSD iterations remain on CPU until Phase 7.

---

## 5. Test Summary

| Test File | Test Count | Coverage |
|-----------|-----------|----------|
| `test_ccsd_t_energy.cpp` | 6 | H2O, HF, N2, CO |
| `test_ccsd_t_gpu.cpp` | 2 | CPU vs GPU (if available) |
| **Total** | **8** | |

---

## 6. Gate Review Checklist

- [ ] All 8 tests pass
- [ ] Kickoff decision recorded: triples formulation
- [ ] Kickoff decision recorded: GPU acceleration scope
- [ ] CCSD(T) matches pyscf to 1e-7
- [ ] Architecture doc §14 updated

---

## 7. Deliverables Summary

1. (T) triples correction
2. GPU acceleration for triples
3. `[method.ccsd_t]` input schema
4. 8+ passing tests
5. Updated architecture doc §14

---

**Stage 3.7 Completion:** When CCSD(T) matches references and GPU acceleration is working.

**Next Stage:** Stage 3.8 (Integration, Hardening, Close-Out).
