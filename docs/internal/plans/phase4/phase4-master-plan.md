# Phase 4 Master Plan — Response Theory & Excited States

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Source:** DeepSeek planning conversation, 2026-08-29 (`Downloads/Phase 4 Optimization Plan -
DeepSeek.html` + the pasted conversation head, transformed via
`tools/extract_deepseek_chat.py`).
**Repo note:** D-numbers in the source were placeholders — each stage claims its D-number
series at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming
rules (D5). A discarded first draft of this master (a generic web-app optimization plan) was
explicitly stopped in the source conversation and is not reproduced here.

## Objective

Build the complete response-theory stack: TDDFT/TDA for excited states, CPHF/CPKS for
property response, excited-state gradients, and EOM-CC for correlated excited states. This
phase transforms qcx from ground-state-only to excited-state-capable. It realizes the
response block of `docs/architecture.md` Phase 4 and §5.5 (matrix-free Davidson/Lanczos
engine shared by TDDFT/TDA, Dressed TDDFT, EOM-CC, and CPHF/CPKS; the D29 Spectra/amgcl
seams as the named first consumers).

## Key Performance Indicators (KPIs)

- **Accuracy:** TDDFT/TDA excitation energies match reference implementations (pyscf, ORCA)
  to within 1e-5 Eh for small molecules.
- **Consistency:** CPU/CUDA response calculations agree to tolerance across all supported
  backends.
- **Scaling:** matrix-free Davidson solver handles ≥100 states without O(N³) memory blowup.
- **Integration:** response methods work seamlessly with the existing scf, integrals, and
  properties modules.
- **Completeness:** EOM-CC (EE) matches the CCSD ground state as ω→0; IP/EA variants follow.

## Dependencies

- **Consumes:** scf (converged ground states), integrals (AO/MO integral transforms), linalg
  (Spectra/amgcl seams), properties (transition moments), io (input schema extensions).
  EOM-CC additionally consumes the correlation module's CCSD (T1/T2 amplitudes, H̄) — the
  source sequences this against Phase 3's Stage 3.6, or a minimal CCSD added inside Stage 3.
- **Produces:** the response module (`libqcx-response`), excited-state data structures,
  transition properties. The driver (downstream, last in the DAG) adds new run modes that
  consume the module.
- **Prerequisite, staged 2026-09-17:** symmetry beyond the Abelian reduction (Stage 8). The
  phase consumes the symmetry module's ground-state labelling today (D106, a posteriori);
  whether the excited-state half needs non-Abelian irreps and degenerate manifolds, or is
  declared Abelian-only with a lift gate, is Stage 8's measured decision — and it is taken
  *before* Stage 1's kickoff, not alongside it.

**Module DAG extension (shape sketch):**

```
integrals → scf → response → ... → driver
                        ↓
                    correlation (EOM-CC)
```

The actual DAG position is claimed via `tools/check_dag.py` when the module lands: the
source places response between scf and storage (`scf → response → storage`, Stage 6.4), in
line with the architecture's `response/correlation/ci` block after `scf`/`dft-xc`.

## Phasing strategy

- Stages 1–2 deliver the DFT/TDDFT path (most commonly used, validates infrastructure).
- Stage 3 adds correlated excited states via EOM-CC.
- Stages 4–5 add gradients and advanced methods.
- Stages 6–7 harden, optimize, validate, and close the phase.

| Stage | Doc | Milestone | Duration | Depends on |
|---|---|---|---|---|
| 1 — Response infrastructure & TDA/TDDFT core | `docs/phase4/phase4-stage41-response-infrastructure-tda-tddft-plan.md` | TDA/TDDFT pinned vs pyscf (< 1e-5 Eh) | 3–5 days | Phase 1 landed; scf/integrals/linalg seams |
| 2 — CPHF/CPKS & response properties | `docs/phase4/phase4-stage42-cphf-cpks-plan.md` | polarizabilities vs pyscf (< 1e-4 a.u.) | 3–4 days | Stage 1 |
| 3 — EOM-CC (EE) foundation | `docs/phase4/phase4-stage43-eom-cc-plan.md` | EOM-EE vs pyscf eom_ccsd (< 1e-5 Eh) | 5–7 days | Stages 1–2; CCSD (Phase 3 3.6 or minimal in-stage) |
| 4 — Excited-state gradients | `docs/phase4/phase4-stage44-excited-state-gradients-plan.md` | analytic vs numerical (< 5e-4 Eh/a0) | 4–6 days | Stages 1–2 |
| 5 — Dressed TDDFT & advanced response | `docs/phase4/phase4-stage45-dressed-tddft-plan.md` | double excitations captured; RS hybrids vs references | 3–5 days | Stage 1; Stage 3 (validation) |
| 6 — Performance, parallelization & hardening | `docs/phase4/phase4-stage46-performance-hardening-plan.md` | 100+ states; GPU; checkpoint/restart | 4–5 days | Stages 1–5 |
| 7 — Validation, documentation & phase closure | `docs/phase4/phase4-stage47-validation-closure-plan.md` | full validation suite; formal closure | 3–4 days | Stages 1–6 |
| 8 — Symmetry beyond Abelian (non-Abelian / double-group) | `docs/phase4/phase4-stage48-symmetry-beyond-abelian-plan.md` | the wall measured per fixture; one branch taken and recorded | < 1 day (measure) + 1–2 days (restrict) or 2–4 weeks (upgrade core) | Phase 1 landed; symmetry D26/D27/D64/D106; the owner's C4/D2 decision |

Sequencing (from the stage entry criteria): strictly sequential 1 → 7, with Stage 5's
validation leg optionally in parallel with Stage 3.

**Stage 8 is a prerequisite, and its number is not its order.** The slot is 8 because
stages 41–47 are taken (the doc-series numbering), not because it runs last: Stage 8's
measurement branch closes **before Stage 1's kickoff checklist is read as complete**. It was
staged 2026-09-17 on the C4 finding of `docs/post-phase-1/q084-routing.md` — an external
architecture review's finding that Abelian-only reduction is a mis-drawn prerequisite for
Phases 4 and 5 (degenerate roots, selection rules, symmetry-adapted excited-state manifolds,
and Phase 5's active-space irrep schema). The stage's own plan carries the measured scope, the
named non-Abelian fixtures, and the boundary between the labelling half (what Phase 4 gates
on) and the cost half (what it explicitly defers, per Stage 1 §1.3).

## Cross-cutting policies

- **References:** pyscf 2.14.0 is the reference (ORCA spot-checks where available);
  committed reference data with provenance + `QCX_REFERENCE_REGENERATION_CHECK` (the D53
  pattern). Validation budgets per method class live in Stage 7.
- **Storage:** response checkpoints reuse the D53 fingerprint/checksum contract
  (corruption → kIOError, never silent); restart continues Davidson iterations or loads
  converged results.
- **Device policy:** CPU-first; CUDA limited to the dominant RI/exchange contractions via
  the D38 batched-GEMM seam and Backend dispatch (the D37 variant pattern); GPU tests
  local-only (D20/D32) — consistent with the §9 trigger-gated GPU policy (D88).
- **Memory (ceiling block, added 2026-08-30, scaling-audit fixes P-H, D103 — A811 §(a)
  finding 1):** EOM-EE per-root storage is (OV)² = 0.281·N⁴ B — one dense R2 vector is
  115 GB at N=800, L+R = 230 GB, crossing the 16 GiB cap (D50) at N ≈ 267 with a
  12-vector × L/R Davidson; the V⁴-class H̄ intermediates (W_ia,kl^cd ≈ 300 TB at N=350)
  are on-the-fly-only at scale (Stage 4.3 §3.2). Every response run goes through the
  WorkspaceBudget pre-flight (D86/C3-res); the (OV)² stream/block path is the
  phase-3 master §5.1 routing.
- **Solver seams (reconciled 2026-08-30, scaling-audit fixes P-H, D103 — A811 §(e)4,
  finding 7):** the matrix-free bands are served by the hand-rolled matrix-free engine —
  Stage 4.1's operator-taking `DavidsonEngine` (the phase-4 stages are written against
  it, not against the Phase-0 wrappers); `ComputeLowestEigenpairs` (Spectra, dense-only)
  is the small-dense validation/alternative path; `SolveSparseSystem` (amgcl,
  explicit-CSR-only) covers the medium CPHF/CPKS band (OV ≲ 5000); the large band is
  engine-side matrix-free CG. The operator-valued overload stays the seam's documented
  growth path.

## Kickoff protocol per stage

Same as the Phase 3 master: the executing lane claims the next free D-number series at
kickoff; `docs/steps_summary.md` rows flip with the D-numbers in the same commit; `docs/
architecture.md` §14 (§5.5) updated at each stage gate; gate checklists live in each stage
doc. Plus the D90/D-A5 pre-kickoff step (interactive audit 2026-08-29): the `[response]`
input-block sketches get a schema design pass against the landed io conventions
(`run_input.hpp` block layout, `result_json`'s schema version) before any lane codes
them — the Stage 1 kickoff checklist carries this item.
**Design against the live constant, never against a literal written down here.** This step
named `schema_version = 5` until 2026-09-12, and 5 was already stale the day after the audit
that wrote it: the 5 → 6 bump landed 2026-08-30 (`71932fae`, D92, the Molden increment),
thirteen further bumps followed, and `RunResult::kSchemaVersion` reads **19** today. Read
`io/include/qcx/io/result_json.hpp:669` plus `docs/phase1/qcx-run-schema.md`'s version
history at kickoff — the constant is the authority, and it is the one thing that cannot go
stale between this plan being written and the lane that executes it.

## Risk mitigations (Phase 4 specific)

| Risk | Mitigation |
|---|---|
| Davidson solver instability for near-degenerate states | Robust restart + reorthogonalization; validate against dense diagonalization for small cases |
| Integral transforms become bottleneck | Use RI/DF integrals throughout; efficient batched transforms via the existing linalg seam |
| EOM-CC contraction complexity | Reuse symbolic equation generation from the correlation module; validate against pyscf eom_ccsd |
| GPU acceleration delayed | Response methods functional on CPU first; GPU as performance enhancement, not a correctness requirement |
| Memory blowup for many roots | Matrix-free avoids the N⁸ H̄ matrix; per-root storage is method-dependent: O(N²)/root for TDDFT (correct as written), but **O((OV)²) = O(N⁴)/root for EOM-EE** (corrected 2026-08-30, D103, A811 §(a) finding 3) — dense in-memory EOM-EE is N ≲ 250–350 (crossing N ≈ 267 at 12 vectors × L/R); beyond it, the (OV)² stream/block path (phase-3 master §5.1) applies |
| XC kernel integration issues | Wrap Libxc's kernel interface carefully; validate against known functionals (LDA, PBE) |

## Deliverables summary

| Stage | Deliverable | Validation |
|---|---|---|
| 1 | response module + TDA/TDDFT core | Pinned against pyscf |
| 2 | CPHF/CPKS + response properties | Polarizabilities match reference |
| 3 | EOM-CC (EE) + IP/EA | Excitation energies match pyscf |
| 4 | Excited-state gradients | Analytic vs numerical agreement |
| 5 | Dressed TDDFT + range-separated | Double excitations captured |
| 6 | Performance + GPU + hardening | Cross-backend consistency |
| 7 | Validation + documentation + closure | All acceptance criteria met |

## Deferred beyond Phase 4

- Analytic 2e integral derivatives and solvent effects: the Stage 7 retrospective
  technical-debt inventory (prioritized for Phase 5 or later).
- GIAO magnetic-field response, real-frequency dynamic polarizability, two-photon
  cross-sections: listed as later/stretch items in the stage plans.
- Phase 5 (multireference + F12) is the handoff target: CASSCF, CASPT2/NEVPT2, R12/F12.

---

## Consult findings

- `phase4-consult-findings.md` — the review corrections to apply to this phase's plans.
