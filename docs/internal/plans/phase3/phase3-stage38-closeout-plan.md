# Stage 3.8 Plan: Phase 3 Integration, Hardening, and Close-Out

**Document Version:** 1.0  
**Date:** 2026-08-29  
**Status:** Planning  
**Parent Document:** `docs/phase3/phase3-master-plan.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (agent-drafted Phase 3
plans; transformed via `tools/transform_phase3_plans.py` from the saved chat HTML).
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md
naming rules (D5). D-numbers in the source were placeholders; the executing lane claims
the next free D-slot at kickoff.  
**Milestone:** M3.8 — Phase 3 formally closed; all methods integrated and validated  
**Duration:** 1–2 weeks  
**Decisions Expected:** D-number series claimed at kickoff (source labels were placeholders)
**Depends On:** Stages 3.1–3.7 (all complete)

---

## 1. Stage Objective

Integrate all Phase 3 deliverables into a cohesive whole. Harden the codebase for production use. Formally close Phase 3 and hand off to Phase 4.

**Exit Criteria:** All Phase 3 methods work from a single `qcx run` invocation. All validation suites pass. Phase 3 close-out report written.

---

## 2. Scope

### 2.1 In Scope
- Integration testing (all methods together)
- Performance profiling and optimization
- Documentation updates
- Error handling audit
- Memory leak audit (ASan/Valgrind)
- Phase 3 close-out report

### 2.2 Out of Scope
- Any new features
- Phase 4 work

---

## 3. Work Breakdown

### 4.1 Task 3.8.1: Integration Testing

**Owner:** Integration developer  
**Estimated time:** 3–4 days  
**Priority:** Blocking

**Implementation:** Create integration tests that run all methods sequentially on the same system:

```cpp
TEST(IntegrationTest, AllCorrelationMethods) {
    // Run RHF → RI-MP2 → Laplace-MP2 → SOS-MP2 → CCSD → CCSD(T) on H2O/cc-pVDZ
    // Verify consistent energies
}
```

### 4.2 Task 3.8.2: Performance Profiling

**Owner:** Performance engineer
**Estimated time:** 2–3 days
**Priority:** Important

Implementation: Profile all methods with Intel VTune or similar. Identify hotspots. Optimize where easy wins exist.

### 4.3 Task 3.8.3: Documentation

**Owner:** Technical writer
**Estimated time:** 3–4 days
**Priority:** Important

Implementation: Update all docs:

Architecture doc §14

Doxygen comments

User-facing docs

Method comparison table

### 4.4 Task 3.8.4: Phase 3 Close-Out Report

**Owner:** Architecture reviewer
**Estimated time:** 2 days
**Priority:** Blocking

Implementation: Write docs/phase-3-close-out.md summarizing:

What was delivered

What was deferred

What decisions were made

What the Phase 4 handoff looks like

## 5. Gate Review Checklist

All integration tests pass
- [ ]
Performance targets met
- [ ]
Documentation complete
- [ ]
Error handling audited
- [ ]
Memory leaks fixed
- [ ]
Kickoff decision recorded: Phase 3 close-out
- [ ]
Phase 3 close-out report written
- [ ]
## 6. Deliverables Summary

Integration test suite

Performance profiling report

Updated documentation

Phase 3 close-out report

All Phase 3 decisions recorded in decisions.md

Phase 3 Completion: When all gate review items are checked and the close-out report is accepted.

Next Phase: Phase 4 (Response Theory: TDDFT/TDA, EOM-CC, CPHF/CPKS).
