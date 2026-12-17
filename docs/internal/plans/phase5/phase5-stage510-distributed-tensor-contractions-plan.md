# Stage 5.10 Plan (Phase 5): Distributed Tensor Contractions

**Parent Document:** `docs/phase5/phase5-master-plan.md`
**Source:** owner ruling 2026-09-17, on the external architecture review of
`.claude/agent-protocol/T2/Q-084.md`. **Re-homed from Phase 7 Stage 7.2**
(`docs/phase7/phase7-stage72-distributed-tensor-contraction-plan.md`, which keeps the
row and its shape, marked re-homed); see `docs/phase5/carried-forward-from-phase7.md`.
Facts read at HEAD `30ac4e05`.
**Repo note:** D-numbers here are not claimed — per this folder's convention the
executing lane claims the next free D-slot at kickoff. The Phase-7 plan's code
sketches are shape sketches; real code follows the CLAUDE.md naming rules (D5).

Objective
A distributed tensor contraction layer for the post-HF and multireference methods, and
the distributed driver arms over it: the CTF-vs-TiledArray choice (provisional since
D31) resolved by measurement, the wrapper that carries it, and distributed CCSD,
CASPT2 and NEVPT2. **Re-scoped on re-homing:** the Phase-7 plan's three-week shape
took MPI as an existing prerequisite. It is not one, so this stage is larger than its
Phase-7 text implies, and it cannot start at all until the gate below opens.

**Is it a prerequisite of Phase 5's methods?** Of their **production arms
specifically** — Stage 5.4 (CASPT2/NEVPT2), Stage 5.5 (F12), Stage 5.7 (DMRG), and
Stage 5.6's large-scale arms. It is **not** a prerequisite of Stages 5.1-5.3, which
are single-node by design. The distinction is the review's own: distributed
contractions are what make the phase *production-ready*, not what make it *work*.

THE GATE: this stage waits on Phase 2 Stage 13
**`docs/phase2/phase2-stage13-mpi-distributed-fock-plan.md` — the MPI-distributed
Fock build.** Phase 5 now promises distributed work, so the phase carries the
dependency that makes it possible:

- **Stage 13 is not started.** At HEAD `30ac4e05` there is **no `find_package(MPI)`,
  no Boost.MPI and no `mpi.h` include anywhere in the tree**; every textual `mpi` hit
  is a forward-looking comment, not a reference. The stage's own plan states this
  (`:69-70`) and its §1.1 found the `ExecutionContext` seam it assumed the master
  plan had already built **does not exist** — the stage was re-shaped from "extend an
  abstraction with a communicator" into "design that abstraction from scratch".
- **Stage 13 is deferred** by user ruling 2026-09-08: it waits until the DFT core
  (Stages 9-10) and the Q-056 measurement set land. D29's deferral trigger for MPI is
  "when `ExecutionContext` gains a communicator" — the communicator is Stage 13's.
- **Therefore:** either Stage 13 lifts before Phase 5's distributed work is scheduled,
  or the two are sequenced deliberately. A Phase 5 that reaches its distributed arms
  with Stage 13 still deferred has an unbacked promise, and this stage is where that
  is discovered.

Prerequisites
**Phase 2 Stage 13 (MPI substrate)** — hard, and unlanded; see above

Stage 5.9's block-sparse layout (a distributed tensor is addressed by block)

Stage 5.4's CASPT2/NEVPT2 and Phase 3's CCSD — the serial forms this distributes;
distributing an unsettled method settles nothing

D31's provisional CTF/TiledArray choice, resolved **in this stage** rather than before
Phase 5 kickoff (the Phase-7 master plan's "commit early in Phase 7" risk line moves
here with the work)

Detailed Work Plan
**Step 1 — the seam, executable with no MPI.** `DistributedOptions` and the
`DistributedTensor` contract land as a header plus a **serial reference
implementation** behind the same interface, with a conformance test that the serial
path reproduces the local `Tensor` result. This is the one part of the stage that is
not blocked by the gate, and it is deliberately first: it makes the seam reviewable
and makes the distributed backend a substitution rather than a design.

**Step 2 — the library decision, by measurement.** CTF and TiledArray assessed on the
landed seams: a contraction of a rank-4 integral tensor and a rank-4 amplitude tensor
at a size this project actually runs, measuring wall time, memory and integration
cost. The decision is recorded as a D-record with the measurement, not as a
preference.

**Step 3 — the distributed backend.** The chosen library behind Step 1's interface;
`Redistribute`/`Gather`/`Scatter`; symmetry handling composed with Stage 5.9's block
policy; the failure paths (a partition the library cannot express is a refusal, not a
silent replication).

**Step 4 — the method arms, one at a time.** Distributed CCSD first (Phase 3's serial
CCSD is the reference), then CASPT2, then NEVPT2. Each arm's acceptance is
**serial-vs-distributed equality at a pinned tolerance**, never a scaling curve alone.

Deliverables Checklist
□ `DistributedOptions` + the `DistributedTensor` contract with a serial reference implementation
□ The CTF-vs-TiledArray decision recorded with its measurement
□ The distributed backend behind the interface (contraction, redistribute, gather/scatter)
□ Distributed CCSD
□ Distributed CASPT2
□ Distributed NEVPT2
□ Distributed driver arm
□ Serial-vs-distributed equality tests, per method
□ Scaling and memory-scaling measurements

Acceptance Criteria
Distributed CCSD matches serial CCSD for H2O to 1e-8

Distributed CASPT2 matches serial CASPT2 for H2O to 1e-8

The serial reference path of Step 1 passes with MPI absent entirely — the no-MPI
conformance leg, which is what makes the seam testable before the gate opens

Memory scales with the process count on at least one fixture large enough for the
partition to matter

**Known-serial facts this stage must confront rather than inherit.** (1) The
**disk-backed RI-J three-center path has a symmetry ceiling of zero by
construction** (D140, `docs/decisions.md:1032#[## D140]`), and it is an **algorithmic property,
not a fixture artifact**: the zero-column criterion needs a shell fixed
function-for-function with a constant sign, and any basis carrying s-type and
l >= 1 functions on the same fixed atoms presents both sign classes — the positive
control has a pure-minus shell and still measures zero. **Consequence for the
distribution design:** a partition scheme justified by symmetry blocks gains nothing
on that path, so the partition must be over a different index (the auxiliary index of
the density-fitted blocks), and no symmetry-shaped partition may be what makes the
distributed layout look viable. No symmetry field was added to `DiskRiFockOptions` for
this reason, and the chunked three-center build refuses a reduction field by name
rather than dropping it silently (`e1147115`). (2) QFMM's far-field tree-aggregation
pass is **known-serial by a traversal dependency**, not by a density one — see Stage
5.11. Nothing in this stage may assume QFMM's far field distributes for free.

First action and order of magnitude
**First commit:** Step 1's `DistributedOptions` header, the `DistributedTensor`
contract and its **serial** reference implementation — the MPI-free leg, executable
on this stage's first day. **Order of magnitude:** about **2 weeks** to that commit;
**6-8 weeks** for the stage to its acceptance criteria, and only after Phase 2 Stage
13 lands — the distributed backend and the method arms are the bulk of it.
