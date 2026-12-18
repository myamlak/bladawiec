# Carried-forward from Phase 7 — the Phase 5 distributed-infrastructure worklist

**What this file is.** The three items **Phase 7** carried for distributed post-HF
infrastructure and **Phase 5** now owns, each named with the stage that carries it.
**The Phase 7 Stage 7.2 plan remains each row's origin home** —
`docs/phase7/phase7-stage72-distributed-tensor-contraction-plan.md` keeps the row and
its shape, marked **re-homed** rather than deleted, because a deleted entry loses the
record that the work was ever planned; this file adds one fact, **where in Phase 5 the
work lands**, and points at the origin rather than restating it. One fact, one home.

**Why these rows moved** (owner ruling 2026-09-17, on the external architecture review
of `.claude/agent-protocol/T2/Q-084.md`). The review's finding: Phase 5 promises
production multireference and explicitly correlated methods — CASSCF, CASPT2/NEVPT2,
R12/F12, reduced-scaling THC/LSDF/QFMM — while **distributed tensor contractions sit in
Phase 7**, which is *too late if Phase 5 is meant to be production-ready*. The review's
words for what is needed: *"you need distributed tensor contractions, block-sparse
tensor infrastructure, and a parallel QFMM."* The owner ruled the review's first of
two options: **the enabling infrastructure moves into Phase 5**, so it exists before
the methods that need it. The three rows below are that move.

**How these rows were routed.** Each lands in a **new stage** of Phase 5 — the phase
had no stage whose plan declared this machinery in scope. The new stages are numbered
**5.9, 5.10, 5.11 by addition order**; **no existing stage was renumbered**, and the
numbering is not the execution order (see the master plan's sequencing section). Row
status vocabulary follows the phase summaries: `planned`.

**The gate every row inherits, stated once here and in each stage.** Phase 2's
**Stage 13 — the MPI-distributed Fock build**
(`docs/phase2/phase2-stage13-mpi-distributed-fock-plan.md`) is the MPI substrate, and
it is **not started** and **deferred** (user ruling 2026-09-08). At HEAD `30ac4e05`
there is no `find_package(MPI)`, no Boost.MPI and no `mpi.h` include anywhere in the
tree. A phase that promises distributed work carries the dependency that makes it
possible; these rows are where the promise meets it.

---

## Stage 5.9 — block-sparse tensor infrastructure

**What it is.** The `SparsityPolicy` prototype the architecture records as owed
(`docs/architecture.md:483-487`): a block-sparse policy beside today's `Dense` on the
landed `Tensor` (D22), with a contraction specialization that addresses blocks rather
than elements.

**What closes it.** A `BlockSparsePolicy` on §10.5's CSR-like index-array primitive, a
dense × block-sparse `contract(...)` specialization, and the consumer tests — Stage
3.1.4's block-backed storage variant (`docs/decisions.md:315`), Stage 5.6's THC factor
tensors, and the block index Stage 5.10 addresses.

**Origin home.** Phase 7's Stage 7.2 plan, the `use_sparsity`/`use_block_sparse`/
`block_size` fields of its `DistributedOptions` sketch
(`docs/phase7/phase7-stage72-distributed-tensor-contraction-plan.md:70-92`) — options
with no layout under them until this row closes.

**Why Phase 5, and this stage.** It is a **structural prerequisite of Stage 5.10** (a
distributed tensor is addressed by block) and of **Stage 5.6's** block-compressed
factorized representations, and it is the one row of the three that **needs no MPI** —
it can start at Phase 5 kickoff.

---

## Stage 5.10 — distributed tensor contractions

**What it is.** The CTF/TiledArray-backed distributed contraction layer the Phase 5
master plan already listed as a **dependency** while the work sat in Phase 7
(`docs/phase5/phase5-master-plan.md:17`) — the phase depended on it and did not own it.
That is the review's finding in its sharpest form.

**What closes it.** The `DistributedTensor`/`DistributedOptions` seam with a serial
reference implementation, the CTF-vs-TiledArray decision measured rather than assumed
(D31 provisional), the distributed backend, and the distributed CCSD/CASPT2/NEVPT2
arms — each accepted by serial-vs-distributed equality at a pinned tolerance.

**Origin home.** `docs/phase7/phase7-stage72-distributed-tensor-contraction-plan.md`,
in full: its Week 1-3 work plan, its deliverables checklist and its acceptance
criteria survive as the record of what was planned; the stage is larger than that text
implies, because that text took MPI as an existing prerequisite and it is not one.

**Why Phase 5, and this stage.** It is the prerequisite of **Stages 5.4, 5.5 and 5.7's
production arms** and of **Stage 5.6's** large-scale arms — the review's point exactly:
these methods are not production when their tensors do not fit one node.

---

## Stage 5.11 — parallel QFMM

**What it is.** Distribution of QFMM's far-field passes so the reduced-scaling Coulomb
path serves Phase 5's F12 and reduced-scaling arms at scale. **Not a configuration
change** — see the serial fact below.

**What closes it.** The four-pass serial-share measurement, the `AggregateNodeMoments`
restructure it justifies, the distributed far-field passes over Stage 13's
communicator, and the F12 geminal integral check against the serial path — with a
bit-identity no-MPI conformance leg.

**Origin home.** Phase 7's Stage 7.2 plan, whose CTF/TiledArray scope was written as
"for large-scale post-HF" without naming QFMM's far field
(`docs/phase7/phase7-stage72-distributed-tensor-contraction-plan.md`). Its second
home, named rather than absorbed, is **Phase 2's own orphan**:
`docs/phase2/phase2-master-plan.md:191` defers *"MPI distribution of QFMM work (Stage
13)"* to Stage 13, while Stage 13's own plan scopes itself to the Fock build — so the
item had no executor. **The Phase 2 documents are another lane's surface and are left
untouched here;** the reconciliation is recorded as an open item, not resolved
silently.

**Why Phase 5, and this stage.** It is a prerequisite of **Stage 5.5 (F12)** — whose
geminal integrals route through QFMM at scale — and of **Stage 5.6's** `QFMMForF12`
and reduced-scaling arms. Boundary against Stage 5.6: 5.6 owns the geminal **kernel**,
this stage owns the **parallel traversal**.

---

**What is NOT here.** Nothing in Phase 7 was deleted. Stage 7.2's plan file stands,
marked re-homed, with its deliverables checklist intact as the record of what was
planned and its rows pointing here. The other six Phase 7 stages are untouched.
