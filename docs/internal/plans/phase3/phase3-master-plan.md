# Phase 3 Master Plan — Correlation I: RI/Laplace Default

**Document Version:** 1.0
**Date:** 2026-08-29
**Status:** Planning
**Owner:** qcx-core team
**Review Cadence:** Updated at each stage gate; decisions recorded in `docs/decisions.md`
**Source:** DeepSeek planning conversation, 2026-08-29 (agent-drafted; transformed into the
repo via `tools/transform_phase3_plans.py` + the pasted master/Stage 3.1 text).
**Repo note:** D-numbers in the source were placeholders — each stage claims its D-number
series at kickoff. Code sketches are shape sketches; real code follows the CLAUDE.md naming
rules (D5). Per-stage execution detail lives in `docs/phase3/phase3-stage3X-*-plan.md` (one per stage).

## 1. Executive Summary

Phase 3 delivers the first wave of electron correlation methods with reduced-scaling
infrastructure as the default path. The central thesis is: **RI/DF is not an optimization — it
is the representation.** Laplace-transform denominator decoupling is not an afterthought — it is
the mechanism that makes locality exploitable from day one. Every method in this phase consumes
integrals through the same RI infrastructure, the same sparsity patterns, and the same
accuracy-control framework established in Phase 1.

Scope: RI-MP2 (default), Laplace-MP2, SOS-MP2 variants, local-correlation infrastructure
(localization + domain/pair lists), analytic gradients for HF/DFT/MP2, CCSD and CCSD(T)
consuming RI integrals, and the solidified symmetry+sparsity-blocked tensor infrastructure.
**Amended 2026-09-17 (§4.1):** the gradients' *infrastructure* — integral derivatives and the
CPHF/CPKS orbital-response solver — is Phase 2's (added Stages 16/17/18); this phase's
gradients are consumers of it. The scope of *this phase* is therefore correlation, and what
remains of the gradient work here is the RI-MP2 gradient and the driver framework.

Explicitly out of scope: CASSCF/CASPT2/NEVPT2 (Phase 5), F12 methods (Phase 5), EOM-CC
(Phase 4), THC/LS-THC/LSDF (Phase 5), QFMM for reduced-scaling correlation (Phase 5
integration), distributed-memory parallelism (Phase 7 hardening).

## 2. Design Principles Specific to Phase 3

These augment §1 of the architecture document; where conflict arises, these are more specific
and take precedence within Phase 3.

1. **RI-first, conventional-second.** Every correlation method is developed against RI
   integrals first. Conventional 4-index integrals exist only as a validation fallback and a
   cross-check path. No production code path may default to conventional integrals for any
   method delivered in Phase 3.
2. **Locality is a first-class infrastructure investment, not a method-specific hack.** The
   localization, domain-selection, and pair-list machinery built for Laplace-MP2 must be
   general enough to serve local CCSD, PNO-based methods, and (in Phase 5) local CASPT2. This
   is §10.6 of the architecture document made concrete.
3. **Gradients are not an afterthought.** The Lagrangian formulation is designed before the
   energy code is frozen. Every energy method that ships in Phase 3 ships with its gradient
   (analytic where feasible, validated numerical fallback where not). Retrofitting gradients is
   a known project-killer.
4. **Unified accuracy control extends to correlation.** The single kLoose/kNormal/kTight
   preset from D31 must map to correlation-specific thresholds (RI auxiliary quality, Laplace
   quadrature order, domain sizes, pair-list cutoffs, convergence criteria). No correlation
   method may introduce a private accuracy knob.
5. **The tensor infrastructure is validated with real physics before it is trusted.** The
   SymmetryPolicy × SparsityPolicy mechanism from D22 is exercised by RI-MP2 and Laplace-MP2
   amplitude equations before being relied upon for CCSD. Failure here triggers a redesign
   decision, not a workaround.

## 3. Prerequisites and Entry Criteria

Before Phase 3 work begins, the following must be verified as complete and stable.

**3.1 From Phase 1** (all landed — D40/D41/D44/D47/D51/D60/D61)
- ☑ RI-J Fock builder (`RiJkFockBuilder`, D41) with floored metric (D47)
- ☑ RI tensor construction (`BuildRiTensor`, D41)
- ☑ Direct J/K Fock builders (`DirectJkFockBuilder`, D40)
- ☑ `FockBuilderFn` seam (D40)
- ☑ io/driver v1 (`qcx run`, D51)
- ☑ `SparsityPattern` with Contract (D31, D60)
- ☑ Auxiliary basis family auto-selection (D61)
- ☑ Certified fp32 lane (D44) — must be extended to RI integrals in Phase 3

**3.2 From Phase 2** (must be complete before Phase 3's dependent stages)
- ☐ **Derivative integral infrastructure (Phase 2 Stage 16, ADDED 2026-09-17)** — the
  nuclear-coordinate integral derivatives this phase's Stage 3.5 §3.1 had listed as
  "`integrals` module: integral derivatives (**must be added**)" with no owner. **Stage 3.5
  cannot start before Stage 16 lands.**
- ☐ **CPHF/CPKS orbital response (Phase 2 Stage 18, ADDED 2026-09-17)** — the coupled-perturbed
  solver, likewise previously unowned. **Stage 3.5 cannot start before Stage 18 lands.**
- ☐ **DFT derivative layer (Phase 2 Stage 17, ADDED 2026-09-17)** — the XC/grid derivative
  kernel §7 below already assigned to Phase 2; gates Stage 3.5's DFT half only.
- ☐ XC functional layer available (`excgrid`, the standalone grid + codegen-functionals + D3
  repo, outside the module DAG per D128; Libxc verification-only, never vendored)
- ☐ RKS/UKS SCF (builds on RHF/UHF from Phase 1)
- ☐ GPU integral classes for general angular momentum (extends D57's per-class kernels)
- ☐ QFMM skeleton with CPU-only path (full linear scaling deferred to Phase 2's later half;
  skeleton must exist)

*Note on the three rows above added 2026-09-17: the rows that follow them are unchanged and
predate the 2026-09-08 D128 re-shape — Stage 9 is the standalone `excgrid/` repo
(grid + XC + D3), pinned at `external/excgrid` since `b574f247` (2026-09-17) — not a
`dft-xc` module, and Stage 12's QFMM work is measurement, the skeleton
having landed. The `dft-xc` row is REWRITTEN 2026-09-17 to D128 wording; the QFMM row is
still named rather than rewritten — it is a prerequisite-list entry whose correction is
owed separately.*

**3.3 Infrastructure gates**
- ☐ Tensor supports rank-4 with SparsityPolicy (currently rank-2/3 exercised; rank-4
  symmetry-unique blocks must be validated — Stage 3.1)
- ☐ storage module extended for RI-3c tensors (partially done — SaveRiTensor/LoadRiTensor,
  D50/D53; must be production-hardened — Stage 3.4)
- ☐ HDF5 checkpoint/restart for SCF extended to correlated densities (design in Stage 3.4)
- ☐ Accuracy preset mapping extended to correlation thresholds (design in Stage 3.1)

## 4. Stage Breakdown

Phase 3 is decomposed into eight stages. Each stage has a milestone, deliverables, tests, and a
gate review. Stages are dependency-ordered; some parallelism is possible (noted inline).

| Stage | Doc | Milestone | Duration | Depends on |
|---|---|---|---|---|
| 3.1 Correlation Infrastructure & Accuracy Framework | `docs/phase3/phase3-stage31-infrastructure-plan.md` | M3.1 — module skeleton, accuracy mapping, RI plumbing, validation harness | 2–3 weeks | Phase 1 landed |
| 3.2 RI-MP2 Energy (Canonical) | `docs/phase3/phase3-stage32-ri-mp2-plan.md` | M3.2 — 1e-8 vs reference, canonical test set | 2 weeks | 3.1 |
| 3.3 Laplace-MP2 + Local Correlation Infrastructure | `docs/phase3/phase3-stage33-laplace-mp2-plan.md` | M3.3 — Laplace-MP2 matches canonical to preset accuracy | 4–5 weeks (largest) | 3.2 (energy ref), 3.1 (tensors) |
| 3.4 SOS-MP2 Variants + Validation Suite | `docs/phase3/phase3-stage34-sos-mp2-plan.md` | M3.4 — SOS/SCS validated; validation suite complete | 2 weeks | 3.3 |
| 3.5 Analytic Gradients (HF/DFT/MP2) — **RE-HOMED, see §4.1** | `docs/phase3/phase3-stage35-gradients-plan.md` | M3.5 — analytic gradients match numerical to 1e-6 | 3–4 weeks (now the MP2-gradient + driver remainder; its two infrastructure tasks moved out) | 3.2 (frozen); parallel with 3.3–3.4; **+ Phase 2 Stages 16/18 (Stage 17 for the DFT half) — a hard gate, added 2026-09-17** |
| 3.6 CCSD (RI-based, spin-adapted) | `docs/phase3/phase3-stage36-ccsd-plan.md` | M3.6 — CCSD matches reference to 1e-7 | 4–5 weeks | 3.2, 3.1 |
| 3.7 CCSD(T) (RI-based, GPU-accelerated triples) | `docs/phase3/phase3-stage37-ccsdt-plan.md` | M3.7 — CCSD(T) matches reference to 1e-7 | 3–4 weeks | 3.6 |
| 3.8 Integration, Hardening, Close-Out | `docs/phase3/phase3-stage38-closeout-plan.md` | M3.8 — Phase 3 formally closed | 1–2 weeks | 3.1–3.7 |

**Parallelism note:** Stages 3.2 and 3.3 share infrastructure but are algorithmically
independent. Stage 3.4 depends on 3.3. Stage 3.5 can begin once 3.2's energy is frozen. Stages
3.6 and 3.7 are sequential (CCSD before CCSD(T)). Stage 3.8 is integration-only.

```
3.1 ──┬─→ 3.2 ──┬─→ 3.3 ──→ 3.4 ──→ 3.8
      │         ├─→ 3.6 ──→ 3.7 ──→ 3.8
      │         └─→ 3.5 ───────────→ 3.8
      └─→ (3.3 may begin in parallel once 3.1 lands)
```

Critical path: 3.1 → 3.2 → 3.6 → 3.7 → 3.8.

### 4.1 Re-homed out of Phase 3 (2026-09-17, owner-ruled)

An external architecture review found this phase carrying gradients for HF/DFT/MP2 in the same
phase as RI-MP2/Laplace/SOS, local-correlation infrastructure, coupled cluster and the
symmetry/sparsity-blocked tensor work. Its verdict — *"That is not a small add-on to an RI-MP2
phase. It is a phase of its own"* — was answered by the owner's ruling: **the derivative and
orbital-response infrastructure goes into Phase 2 as stages** (Stages 16/17/18), because Phase
2 is open, consumes nothing this phase produces, and its DFT core is already landed. **Phase 3
is now *correlation*, not correlation-plus-derivatives.**

Two tasks that Stage 3.5 *owns today* are re-homed; **the donor text is retained, not
deleted**, so the record that they were planned here survives:

| Re-homed | Was | Now |
|---|---|---|
| `phase3-stage35-gradients-plan.md` §4.1 "Task 3.5.1: Integral Derivatives" | 5–7 days, "Priority: Blocking", "must be added" (its own §3.1) | **Phase 2 Stage 16** |
| `phase3-stage35-gradients-plan.md` §4.2 "Task 3.5.2: CPHF Solver" | 4–5 days, "Priority: Blocking" | **Phase 2 Stage 18** |
| `phase3-stage35-gradients-plan.md` §2.2 "DFT gradients (requires XC kernel — Phase 2 delivers this)" | pointed at Phase 2 with no stage named | **Phase 2 Stage 17** |

**What stays here:** the RI-MP2 gradient itself (§4.4), the HF-gradient validation baseline
(§4.3, a consumer), the gradient-driver framework (§4.5), and the whole of Stages 3.1–3.4 and
3.6–3.8. Stage 3.1's §"Downstream" line "Stage 3.5: Gradients — uses CPHF solver foundations"
now points at Phase 2 Stage 18.

**Sequencing (must be read before scheduling Stage 3.5):** Phase 2 Stages **16 and 18 land
first** — Stage 3.5 must not start before them — and Stage 17 first for its DFT half. That is
this phase's entry criterion §3.2 above. The dependency this *removes* is the one that made
derivative work wait on RI-MP2: M3.5's remaining entry criterion ("Stage 3.2 frozen") now sits
*after* the infrastructure, not before it.

## 5. Cross-cutting policies

- **References:** pyscf 2.14.0 is the correlation reference (niedoida where available), generated
  by committed scripts, TOML-stored with commit hashes, regeneration gated by
  `QCX_REFERENCE_REGENERATION_CHECK` (the D53/D62 pattern). The D65 CCCBDB retirement and the
  D76 psi4-verification track are separate; correlation pins stay pyscf.
- **Storage:** the D53 `EriStore` checksum/fingerprint contract extends to RI-3c tensors and
  MO-transformed integrals in Stage 3.4 (opt-in cache; corruption → `kIOError`, never silent
  recompute).
- **Device policy:** CPU is the default; CUDA dispatch is limited to BLAS-3 seams (D23/D38)
  until Stage 3.7's triples bring cuBLAS batched GEMMs — consistent with the §9 trigger-gated
  GPU policy (D88); no new backend work.
- **Accuracy:** every method consumes `CorrelationAccuracy` (Stage 3.1) — the D31
  unified-accuracy pattern extended to correlation thresholds. No method-specific knobs in the
  input schema.

### 5.1 Memory ceilings and the 16 GiB cap (added 2026-08-30, scaling-audit fixes P-H, D103)

Every method below is (OV)²-class or worse; the 16 GiB cap (D50 amendment, enforced in
`tools/bench/memory_gate.py`) and the user's ladder — direct screened → batched/blocked →
recompute → disk LAST — govern all of them. The ceilings are from the scaling-audit A811
(`.claude/lane-status/archive/scaling-audit-8-11-posthf.md` §(a), finding 1), one (OV)² tensor =
0.281·N⁴ bytes (O = N/4):

| Method / tensor | Size formula | 16 GiB crossing | Ceiling at scale |
|---|---|---|---|
| RI-MP2 dense amplitudes, one (OV)² tensor | 0.281·N⁴ B | N ≈ 500 | 1200 basis: 583 GB; 1500: 1.42 TB; 2000: 4.5 TB |
| RI-MP2 direct-GEMM working set (G, K, t) | ~3×(OV)² | N ≈ 380 | N=500: ~50–70 GB (inside the plan's own <500 "optimal" window — re-stated in Stage 3.2) |
| CCSD T2 (spin-free dense rank-2) | (OV)² | N ≈ 500 | 800 basis: 115 GB; 1000: 281 GB per tensor |
| CCSD intermediates W_abef (V⁴) / W_mnij (O⁴) | V⁴ / O⁴ | V⁴ at V ≈ 758 | N=800: V⁴ = 1.04 TB (must be ij-blocked); O⁴ = 12.8 GB |
| CCSD(T) per-(i,j)-batch triples | ~5·V³ per batch | fits at V=600 (~7–10 GB/batch) | N=800: fits 16 GiB ONLY if the 115 GB (ia|jb) source streams from the D53 store or recomputes — routing claimed in Stage 3.7 |
| EOM-EE-CCSD per-root R2 (dense) | (OV)² | N ≈ 267 (12-vector × L/R); N ≈ 350 (2 roots) | N=800: one R2 = 115 GB, L+R = 230 GB (Phase 4 master) |
| CASSCF/CASPT2 single CI vector (Phase 5) | binomial | CAS(18,18) = 18.9 GB — exceeds the cap with ONE vector | Phase 5 master carries its own memory contract |

Wiring: every method's admission path runs the WorkspaceBudget pre-flight refusal (D86,
C3-res) plus the engine's own Create-time estimate, under the 16 GiB job-object cap; a
ceiling that breaks the cap fires the four-rung refusal ladder naming the recompute and D53
disk-store options — never exclusion-only (user rule, 2026-08-29; P-C precedent). No stage
may assume a tensor fits in memory without this check, at any team size.

**Routing ownership (D53 derived-dataset writers, A811 §(b) finding 2):**
`/derived/mo_integrals/iajb` (the (OV)² (ia|jb) source — the (T)'s 115 GB at N=800, and
the direct-GEMM fallback source) → **Stage 3.7**; `/derived/mo_integrals/abcd` (V⁴
W_abef blocking, future EOM-CC) → **Stage 3.6**; `/derived/mo_integrals/kpqrs` (the RI
MO-transformed 3c-block storage) → **Stage 3.4** (the storage-hardening stage). Disk is
LAST on the ladder — the writers exist so the recompute/stream options have a home, not
so the methods default to disk.

## 6. Kickoff protocol per stage

1. Executing lane claims the next free D-number series (first-executor-wins).
2. `docs/steps_summary.md` rows flip to `partial`/`done` with the D-numbers in the same commit
   as each landing (the pre-commit checker enforces the pairing).
3. `docs/architecture.md` §14 updated at each stage's gate review (the stage docs' checklists
   carry this item).
4. Gate review checklists live in each stage doc; every D-number and every exit criterion is
   checked before the stage is declared complete.
5. **Pre-kickoff schema design pass (D90/D-A5, interactive audit 2026-08-29):** the
   `[correlation]`/`[response]` input-block sketches in this plan's stage docs (Stage 3.1
   correlation; Phase 4 Stage 1 response) get a schema design pass against the landed io
   conventions (`run_input.hpp` block layout, `result_json`'s schema version) BEFORE any
   executing lane codes them — the stage docs' kickoff checklists carry this item.
   **Design against the live constant, never against a literal written down here.** This
   item named `schema_version = 5` until 2026-09-12, and 5 was already stale the day after
   the audit that wrote it: the 5 → 6 bump landed 2026-08-30 (`71932fae`, D92, the Molden
   increment), thirteen further bumps followed, and `RunResult::kSchemaVersion` reads **19**
   today. Read `io/include/qcx/io/result_json.hpp:669` plus `docs/phase1/qcx-run-schema.md`'s
   version history at kickoff. A lane that designs against a frozen number designs against a
   version that no longer exists — and the divergence stays invisible until something is
   built on it, which for a pre-kickoff design pass means the first executing lane.

## 7. Deferred out of Phase 3 (collected from the stage docs)

- Frozen-core MP2, OSV domains, spin-adapted UHF-MP2, local CCSD, Laplace-CCSD(T): Phase 7.
- DFT gradients (XC kernel — **Phase 2, now Stage 17** by name as of 2026-09-17),
  CCSD gradients, excited-state gradients: Phase 4/6.
- **Re-homed, not deferred (2026-09-17, §4.1):** the derivative *infrastructure* — integral
  derivatives and the CPHF/CPKS solver — is Phase 2's Stages 16/18, not a later phase's.
- SOS-CCSD, multipole approximation for weak pairs: Phase 5.
- Open-shell CCSD/CCSD(T): Phase 5.

---
## Consult findings

- `phase3-consult-findings.md` — the review corrections to apply to this phase's plans.
