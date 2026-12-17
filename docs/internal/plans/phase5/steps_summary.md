# Steps Summary — Phase 5 (Multireference + F12)

One-line planning status per stage (phase-local; the global `docs/steps_summary.md`
covers Phase-1-era tracks). Status vocabulary: `done` / `partial` / `planned` /
`planning` / `not planned` / `dropped`. Master: `docs/phase5/phase5-master-plan.md`.
D-slot claimed per stage at kickoff; live landings follow the global D-record + row
protocol. Generator-owned: `tools/gen_phase_summaries.py` renders this file and
`tools/check_steps_summary.py` fails any commit where the two disagree - edit the
generator, never this file.


- **planned** — Stage 5.1: active-space infrastructure: ActiveSpace + determinant/CSF + solver interface (`docs/phase5/phase5-stage51-active-space-infrastructure-plan.md`); agent: strong
- **planned** — Stage 5.2: full CI and selected-CI solvers: FCI/selected-CI behind the solver interface (`docs/phase5/phase5-stage52-full-ci-selected-ci-solvers-plan.md`); agent: strong
- **planned** — Stage 5.3: CASSCF orbital optimization: Newton-Raphson/DIIS orbital optimization (`docs/phase5/phase5-stage53-casscf-orbital-optimization-plan.md`); agent: strong
- **planned** — Stage 5.4: CASPT2 / NEVPT2: internally contracted; level-shifting from day one (`docs/phase5/phase5-stage54-caspt2-nevpt2-plan.md`); agent: strong
- **planned** — Stage 5.5: F12 explicit correlation: F12 decorators + CABS (`docs/phase5/phase5-stage55-f12-explicit-correlation-plan.md`); agent: strong
- **planned** — Stage 5.6: THC/LSDF and reduced-scaling QFMM: THC/LSDF at the integral-transformation level (`docs/phase5/phase5-stage56-thc-lsdf-qfmm-plan.md`); agent: strong
- **planned** — Stage 5.7: DMRG integration: external DMRG hook behind the active-space-solver interface (`docs/phase5/phase5-stage57-dmrg-integration-plan.md`); agent: strong
- **planned** — Stage 5.8: integration and validation: full-phase integration + validation (`docs/phase5/phase5-stage58-integration-validation-plan.md`); agent: weak OK
- **planned** — Stage 5.9: block-sparse tensor infrastructure (added 2026-09-17): `BlockSparsePolicy` beside today's `Dense` on the landed `Tensor` (D22) — the §10.5 prototype `docs/architecture.md`:470-474 records as owed — with a dense × block-sparse `contract(...)` specialization, the consumers (Stage 3.1.4's block-backed storage variant, Stage 5.6's THC factor tensors, the block index Stage 5.10 addresses) and the block-absent ≡ dense conformance test; prerequisite of Stage 5.10 (structural) and Stage 5.6's block-compressed factors, NOT of Stages 5.1-5.3; needs no MPI — it can start at Phase 5 kickoff (`docs/phase5/phase5-stage59-block-sparse-tensor-infrastructure-plan.md`); agent: strong
- **planned** — Stage 5.10: distributed tensor contractions (added 2026-09-17, re-homed from Phase 7 Stage 7.2): The `DistributedTensor`/`DistributedOptions` seam with a serial reference implementation, the CTF-vs-TiledArray choice (D31 provisional) resolved by measurement (its Step 2), the distributed backend and the distributed CCSD/CASPT2/NEVPT2 arms, each accepted by serial-vs-distributed equality; prerequisite of the production arms of Stages 5.4/5.5/5.7 and of Stage 5.6's large-scale arms, NOT of Stages 5.1-5.3; **gated on Phase 2 Stage 13** (the MPI-distributed Fock build, unlanded and deferred) and re-scoped larger on re-homing, because the Phase-7 text it came from took MPI as an existing prerequisite (`docs/phase5/phase5-stage510-distributed-tensor-contractions-plan.md`); agent: strong
- **planned** — Stage 5.11: parallel QFMM (added 2026-09-17): Distribution of QFMM's far-field passes across processes, so the reduced-scaling Coulomb path serves this phase's F12 and reduced-scaling arms at scale — the four-pass serial-share measurement (a timed pass; it may legitimately close the stage early), the `AggregateNodeMoments` restructure it justifies, the distributed far-field passes, the F12 geminal integrals against the serial path, and a bit-identity no-MPI conformance leg; **not a configuration change** — the far-field tree-aggregation pass is serial by a reverse pre-order children-before-parents dependency; prerequisite of Stage 5.5 and Stage 5.6's `QFMMForF12` (boundary: 5.6 owns the geminal kernel, this stage the parallel traversal); **gated on Phase 2 Stage 13** (unlanded and deferred) (`docs/phase5/phase5-stage511-parallel-qfmm-plan.md`); agent: strong
