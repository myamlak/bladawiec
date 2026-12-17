# Phase 7 Master Plan — Hardening & Ecosystem

**Status:** planned.
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/phase5-7.txt`, transformed into repo form).
**Repo note:** D-numbers in the source were placeholders — the executing lane claims the next free D-slot at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5). Code blocks in the raw conversation were unfenced and appear as plain text preceded by their bare language marker.

Objective
Production hardening: performance optimization, ecosystem integration (Python layer, ASE/QCArchive interop), distributed tensor contractions, and enterprise-quality documentation/training. **Re-homed 2026-09-17: "distributed tensor contractions" is no longer this phase's work** — it is Phase 5 Stage 5.10, plus the block-sparse layout (5.9) and parallel QFMM (5.11) it rests on. The clause is kept as the record of what this phase's objective used to carry; the receiver is named in `docs/phase5/carried-forward-from-phase7.md`.

Dependencies
Phases 1-6 complete and validated

All modules tested and benchmarked

CI/CD pipeline stable

Design Principles
Performance is a feature — identify and eliminate bottlenecks

Python bindings expose all functionality (PyQCCX) for QCEngine/ASE compatibility

Distributed tensor contractions via CTF/TiledArray for large-scale post-HF — **RE-HOMED 2026-09-17 to Phase 5 Stage 5.10.** Kept: this phase designed the principle and shipped none of it; deleting the line would lose the record that the work was ever planned here.

Comprehensive documentation (theory manual + API reference + tutorials)

Ecosystem integration: MolSSI QCArchive, OpenFF, QCEChem, ASE, Psi4/ORCA comparability

Risk Mitigation
Highest risk: Python bindings design (C++ → Python bridge can be fragile) — use pybind11 with clear ownership model

Second risk: Distributed tensor contraction integration (CTF/TiledArray choice affects all post-HF) — commit early in Phase 7. **RE-HOMED 2026-09-17: the risk moved with the work.** The CTF/TiledArray choice is Phase 5 Stage 5.10's Step 2, decided by measurement there; the constraint that displaced "early in Phase 7" is Phase 5's MPI gate (Phase 2 Stage 13). This phase keeps the risk's text and no longer owns it.

Third risk: Performance tuning is open-ended — focus on identified bottlenecks from benchmarks

Fourth risk: Documentation volume (theory manual is large) — parallelize writing with coding

Phase 7: Stage-by-Stage Plan

---

## Detailed stage docs

- Stage 7.1: `docs/phase7/phase7-stage71-performance-optimization-plan.md`
- Stage 7.2: `docs/phase7/phase7-stage72-distributed-tensor-contraction-plan.md` — **RE-HOMED to Phase 5 (Stages 5.9-5.11), 2026-09-17.** The plan file stands unchanged in substance as the record of what was planned; its rows are marked and point at their new owner. See `docs/phase5/carried-forward-from-phase7.md`.
- Stage 7.3: `docs/phase7/phase7-stage73-python-bindings-plan.md`
- Stage 7.4: `docs/phase7/phase7-stage74-ecosystem-integration-plan.md`
- Stage 7.5: `docs/phase7/phase7-stage75-documentation-plan.md`
- Stage 7.6: `docs/phase7/phase7-stage76-release-preparation-plan.md`
- Stage 7.7: `docs/phase7/phase7-stage77-training-onboarding-plan.md`

---
## Consult findings

- `phase7-consult-findings.md` — the review corrections to apply to this phase's plans.
