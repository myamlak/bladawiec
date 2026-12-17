# Stage 5.9 Plan (Phase 5): Block-Sparse Tensor Infrastructure

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** owner ruling 2026-09-17, on the external architecture review of
`.claude/agent-protocol/T2/Q-084.md` — the review's finding that the distributed
tensor infrastructure Phase 5's methods need sat in Phase 7. Re-homed from Phase 7;
see `docs/phase5/carried-forward-from-phase7.md`. Facts read at HEAD `30ac4e05`.
**Repo note:** D-numbers here are not claimed — per this folder's convention the
executing lane claims the next free D-slot at kickoff. Code sketches are shape
sketches; real code follows the CLAUDE.md naming rules (D5).

Objective
Extend the landed `Tensor<T, Rank, Backend, SymmetryPolicy, SparsityPolicy>` (D22) with
a block-sparse `SparsityPolicy` beside today's `Dense`, so a contraction can address
and skip whole blocks instead of materializing dense storage. This is the §10.5
unifying-sparsity prototype `docs/architecture.md:483-487` records as owed.

**Is it a prerequisite of Phase 5's methods?** Of two things, and not of the rest. It
is a **structural prerequisite of Stage 5.10** — a distributed tensor is addressed by
block, so a block layout must exist before a block layout can be distributed. It is a
**prerequisite of Stage 5.6's** THC/LSDF factorized representations, which are
block-compressed by construction. It is **not** a prerequisite of Stages 5.1-5.3:
active-space determinants, FCI and CASSCF run on dense active-space integrals small
enough that a sparse layout buys nothing.

Prerequisites
`memory`'s `Tensor` (D22) and the `SymmetryPolicy × SparsityPolicy` orthogonality the
architecture already asserts (`docs/architecture.md:483`)

Phase 3 Stage 3.1 Task 3.1.4's block-backed storage variant, which
`docs/decisions.md:315` requires for the rank-4 gate — **this stage extends that
deliverable, it does not duplicate it**; if 3.1.4 has landed, 5.9 starts from it

**Not** MPI. This is the one stage of the three that can start at Phase 5 kickoff.

Detailed Work Plan
**Step 1 — the layout, not the apparatus.** A `BlockSparsePolicy` carrying a block
partition and a per-block occupancy mask over the CSR-like index-array-in-`DeviceBuffer`
primitive §10.5 already names; one `contract(...)` specialization for the policy pair
dense × block-sparse; a conformance test pinning that a block-absent contraction is
bit-identical to the dense contraction of the same operands.

**Step 2 — the consumers, in the order they exist.** Stage 3.1.4's rank-4 gate
(if unlanded, this step is where it lands); Stage 5.6's THC factor tensors; Stage
5.10's block index. Each consumer is a test, not a rewrite: the policy's contract is
that block structure changes cost, never values.

**Step 3 — the hostile cases.** A block partition that does not align with the
symmetry partition (the orthogonal-policies case §10.5 asserts, exercised rather than
asserted); a rank-2 and a rank-4 tensor in one contraction; a partition whose blocks
are all occupied (the degeneracy that must reduce to `Dense`).

Deliverables Checklist
□ `BlockSparsePolicy` + block partition/mask on the §10.5 CSR-like primitive
□ One `contract(...)` specialization for the dense × block-sparse pair
□ Consumer 1: the rank-4 gate's block-backed storage (Stage 3.1.4, or its landing here)
□ Consumer 2: Stage 5.6's THC factor tensors
□ Consumer 3: the block index Stage 5.10 addresses
□ Conformance tests: block-absent ≡ dense, by value
□ Orthogonality test: block partition × symmetry partition, non-aligned

Acceptance Criteria
A contraction over a block-sparse operand is bit-identical to the same contraction
over its dense materialization

The block partition and the symmetry partition compose without either assuming the
other's shape

The policy reduces to `Dense` when every block is occupied — the degeneracy pin

**Known-serial facts this stage must confront rather than inherit.** (1) The
disk-backed RI-J three-center path has a **symmetry ceiling of zero by construction**
(D140, `docs/decisions.md:1032#[## D140]`): a column is wholly zero only if *every* orbital
function pair is covered with product -1, and s-type and l >= 1 functions on the same
fixed atoms make both sign classes exist, so **size cannot rescue the zero** — the
positive control has a pure-minus shell and still measures zero columns. This stage's
block layout must therefore not be sold as making that path cheaper: the disk
three-center tensor gains nothing from symmetry or from symmetry-shaped blocks, and a
layout that implies otherwise is wrong. (2) QFMM's far-field tree-aggregation pass
is serial by a **traversal dependency, not a density one**
(`integrals/src/qfmm_fock_build.cpp:556-571`) — a block-sparse moment table does not
make it parallel, and this stage must not be scoped as if it would.

First action and order of magnitude
**First commit:** `BlockSparsePolicy` + the dense × block-sparse `contract(...)`
specialization + the block-absent ≡ dense conformance test. **Order of magnitude:**
about a week to that commit; the whole stage is **2-3 weeks**, most of it the
consumers — and it shrinks if Stage 3.1.4's storage variant has already landed.
