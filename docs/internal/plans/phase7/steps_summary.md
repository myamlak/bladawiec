# Steps Summary — Phase 7 (Hardening & Ecosystem)

One-line planning status per stage (phase-local; the global `docs/steps_summary.md`
covers Phase-1-era tracks). Status vocabulary: `done` / `partial` / `planned` /
`planning` / `not planned` / `dropped`. Master: `docs/phase7/phase7-master-plan.md`.
D-slot claimed per stage at kickoff; live landings follow the global D-record + row
protocol. Generator-owned: `tools/gen_phase_summaries.py` renders this file and
`tools/check_steps_summary.py` fails any commit where the two disagree - edit the
generator, never this file.


- **planned** — Stage 7.1: performance optimization pass: profiling + hot-path tuning (`docs/phase7/phase7-stage71-performance-optimization-plan.md`); agent: strong
- **planned** — Stage 7.2: distributed tensor contraction integration: **RE-HOMED 2026-09-17, NOT DELETED** — this phase's distributed-tensor item is Phase 5 Stages 5.9-5.11 now (the block-sparse layout, the distributed contraction layer, the parallel QFMM); the plan file stands unchanged in substance as the record that the work was planned here, its rows marked and pointing at their new owner, and the work itself is not withdrawn — Phase 7 keeps this row because a deleted entry would lose the record. The CTF/TiledArray choice (D31 provisional) is Stage 5.10's Step 2, decided by measurement there, and the constraint that displaced it is Phase 5's MPI gate (Phase 2 Stage 13), not a Phase 7 kickoff date; the risk moved with the work and is no longer this phase's. Receiver worklist: `docs/phase5/carried-forward-from-phase7.md` (`docs/phase7/phase7-stage72-distributed-tensor-contraction-plan.md`); agent: strong
- **planned** — Stage 7.3: Python bindings (PyQCCX): pybind11 over the landed io/driver/properties surface (`docs/phase7/phase7-stage73-python-bindings-plan.md`); agent: strong
- **planned** — Stage 7.4: ecosystem integration: QCSchema/ASE interop (`docs/phase7/phase7-stage74-ecosystem-integration-plan.md`); agent: strong
- **planned** — Stage 7.5: documentation: user guide + theory manual (`docs/phase7/phase7-stage75-documentation-plan.md`); agent: weak OK
- **planned** — Stage 7.6: release preparation: tagging + release notes + CI verification (`docs/phase7/phase7-stage76-release-preparation-plan.md`); agent: weak OK
- **planned** — Stage 7.7: training and onboarding: retrospective + onboarding material (`docs/phase7/phase7-stage77-training-onboarding-plan.md`); agent: weak OK
