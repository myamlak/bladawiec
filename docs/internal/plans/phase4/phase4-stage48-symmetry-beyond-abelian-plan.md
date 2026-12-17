# Stage 8 Plan (Phase 4): Symmetry Beyond Abelian — Non-Abelian and Double-Group Support

**Document Version:** 1.0
**Date:** 2026-09-17
**Status:** SETTLED — the order below is fixed by owner rulings (2026-09-18, D142). The
"reporting versus blocking" framing this plan was written under is SUPERSEDED: the consult SPLIT
it, and §8.0 carries the settled order and the state of each item.
**Parent Document:** `docs/phase4/phase4-master-plan.md`
**Doc-series slot:** `stage48` (stages 41–47 are taken; the q084 routing calls this slot
"Stage 48").
**Duration Estimate:** items 2–3 under a day each (landed); item 4 2–3 days; item 1 (gate
semantics) a separate, energy-moving change; item 5 multi-week and gated on a named consumer.
Sizes below are the honest order of magnitude, not a schedule.
**Source:** the C4 finding of `docs/post-phase-1/q084-routing.md` (§C4, and §D2's re-cut),
which carries an external architecture review's finding that Abelian-only reduction is a
**mis-drawn prerequisite** for Phases 4 and 5. Owner-ruled 2026-09-17: stage and scope this
ahead of the other Phase 4 work; this stage is **scoping and routing, not implementation**.
**Evidence revision:** every "today" claim below is measured at HEAD `3a107a53`; the three
files carrying the landed Abelian path were read from that revision, and the "what the
module has" section re-read `symmetry/`, `scf/include/qcx/scf/symmetry_labels.hpp` and
`integrals/include/qcx/integrals/symmetry_reduction.hpp` at it rather than inheriting the
routing's summary.
**Repo note:** code sketches are shape sketches only — real code follows the CLAUDE.md naming
rules (D5). The D-number series is claimed at kickoff.

**Goal:** Give the labelling half of full-group symmetry the properties the owner ruled it must
have — the group is applied on EVERY SCF iteration with a measured commutator gate that disengages
AND SAYS SO, the Abelian-only reduction is a restriction the USER selects rather than the only
path, a full-group label that cannot be determined is REPORTED UNKNOWN rather than guessed, and an
arbitrary caller-supplied vector can be labelled off the SCF path — and keep the two halves the
pre-consult framing fused (the labelling, and the non-Abelian COST exploitation) priced and
sequenced separately. §8.0 is the order; the sections below it are the items.

**Sequencing (read this before the master plan's table):** this stage is numbered 8 because
that is the free slot, **not** because it runs last. It is a **prerequisite stage**: it
executes *before* Stage 1, and items 2–4 of §8.0 must close before Stage 1's kickoff
checklist is read as complete. A reader who runs the master plan's table top-to-bottom will
run it in the wrong order.

**Entry Criteria:**
- The routing's C4/D2 decision is taken — **DONE 2026-09-18: ruled as a SPLIT (D142), not as a
  branch; see §8.2.**
- The landed symmetry stack is the baseline: D26 (detection), D27 (SALC), D64 (the Abelian
  reduction contract), D106 (the a-posteriori full-group labelling stage), D142 (the settled
  order of §8.0 and the three owner rulings this plan is re-framed to).
- A built `qcx.exe` and the named fixtures' geometries (the measurement reads existing
  output; see 8.1).

**Exit Criteria:**
- The wall is **tabulated**, not asserted: for every named Phase 4 and Phase 5 fixture, the
  detected full group, the irrep dimensions, and the degenerate irreps crossing the
  occupied/virtual frontier (8.1).
- One branch is taken and recorded as a D-number: (i) the non-Abelian/double-group
  infrastructure, or (ii) a **declared restriction** to Abelian point groups for
  excited-state work, with the a-posteriori labelling where it is exact and an explicit,
  named lift gate (8.2) — **SUPERSEDED by D142, which does not declare a restriction: the
  Abelian-only path becomes a user-selectable restriction and the full group stays the default.**
- Every Phase 4 stage that the measurement finds blocked has a named resolution: either the
  clause is discharged by the branch, or the clause is amended in that stage's own doc with
  the reason recorded. A clause that is neither discharged nor amended is an open item, not
  a silent pass.
- The Abelian path is unchanged and proven so on the pinned fixtures (8.6).

---

## Stage 8 Detailed Plan

### 8.0 The Settled Order (owner rulings 2026-09-18, D142)

**Read this before any section below it.** The pre-consult framing of this plan — one branch
decision, "reporting versus blocking" — is SUPERSEDED. The consult SPLIT that in two, and the
settled order is:

| # | item | state | what it is |
|---|---|---|---|
| 1 | **gate semantics** | RULED, DEFERRED | The full-group symmetrization runs EVERY SCF iteration (RHF/UHF/RKS/UKS); it is gated on a MEASURED COMMUTATOR and on failure it DISENGAGES AND SAYS SO; the Abelian-only path becomes a USER-SELECTABLE restriction. **Deferred deliberately, and it is the one item that moves every pinned energy in the tree** (D142 §7). |
| 2 | **UNKNOWN + the manifold key** | RULED, landing | UNKNOWN becomes a first-class labelling outcome (a guess, a failed run and a silently omitted field are each worse); the degenerate-partner record clusters by ENERGY within a tolerance FIRST and by irrep label second, because the label-string key collapsed two separate manifolds into one record (D142 §4, §5). |
| 3 | **the labelling API** | RULED, landing | A public entry point labels a CALLER-SUPPLIED vector off the SCF path — a natural orbital, a CI vector, a response vector (D142 §6). An API and contract change, not mathematics. |
| 4 | **NH3/CH4 end-to-end tests** | pending 2–3 | Force each ruled path on a SMALL fixture and prove the chain holds from a real run: the ammonia E manifold key, the CH4 T2 degenerate block, and the UNKNOWN outcome. |
| 5 | **(later performance phase) full-group blocking, per-irrep matrices** | DEFERRED, needs a named consumer | The representation-matrix action on shell spans, in every consumer (§8.4). **The per-irrep D^Gamma matrices are NOT built until a consumer is NAMED** — nothing in Phases 4 or 5 asks for them, and the labelling path needs only the chi-only real-form projectors. |
| 6 | **(separate project) double groups and spinors** | SEPARATE, priced elsewhere | §8.3's last task. The tree contains no double-group and no spinor support; it is the same dimensioned-irrep work plus a spin-double-valued label set, and no current Phase 4 clause asks for it. |

**Why the order is this and not another.** Items 2 and 3 are properties of a labelling that
already exists, so they land without touching a converged number; item 1 is a change to what the
loop COMPUTES and therefore cannot ride on them. Item 4 exists because items 2 and 3 are proved on
constructed states in unit tests and nothing yet proves them on a run — and a small system proves
correctness where a large one only proves performance. Items 5 and 6 are gated on a consumer and on
a project boundary respectively, so neither can be dragged forward by finishing 1–4 early.

### 8.1 The Measurement — Quantify the Wall

**Objective:** Replace the review's general claim with the project's specific fixtures. This
is the routing's own first action ("Measure the wall instead of arguing about it") and it is
cheap: the driver already emits the a-posteriori full-group record (D106) for every run.

**Tasks:**
- **Read existing output, do not build a harness.** `[symmetry] full_group` is on by
  default; a run on a named fixture reports the detected full group, the per-MO full-group
  labels, and the `canonicalized`/`straddled` subspaces. Run it on the fixtures below and
  tabulate. No new code.
- **The table's columns are the ones the branches turn on:** fixture | formula | basis |
  detected full group | Abelian reduction | irrep dimensions present (`kFull*Table.dimensions`)
  | how many degenerate irreps cross the occupied/virtual frontier | which planned assertion
  needs the manifold rather than the energy.
- **Fixtures — Phase 4, named in the stage plans:** NH3 (C3v; Stage 47 §7.3), benzene (D6h;
  Stages 41 §1.8, 42, 43, 47 §7.3), N2 and H2 (D∞h; Stage 41 exit criteria, Stages 42/43
  pins), HF and CO (C∞v; Stage 41 exit criteria), H2O (C2v), CH2O (C2v), N-phenylpyrrole or
  DMABN (C1/Cs; Stage 45).
- **Fixtures — Phase 5, named in its stage plans:** benzene CAS(6,6) (D6h; Stage 53 line 260
  and the master plan line 147), SA-CASSCF(6,6) benzene 3 states (Stage 53 line 270),
  Fe-porphyrin (D4h; master plan line 350), the generic "transition metal complexes"
  (master plan line 348).
- **Separate the two questions the words "non-Abelian" hide.** A fixture being non-Abelian
  does **not** make it blocked: energies on the Abelian reduction are correct and are the
  code's deliberate design. The blocked class is the one that asserts something *about a
  manifold or a label*. The table must carry that column, or the measurement reproduces the
  review's own conflation.

**Outcome:** A table in this plan (or a dated companion record) naming which of the ~9 Phase 4
acceptance clauses and ~4 Phase 5 assertions are genuinely unreachable today.
**Validation:** The table's group column is cross-checked against the detector's own
`full_group` output on at least two fixtures per group, and against the `kFull*Table`
dimension data — not read off a chemistry textbook.
**Size:** under one day.

### 8.2 The Branch Decision (Owner) — RESOLVED AS A SPLIT

**Objective:** SUPERSEDED by §8.0. The two pre-committed branches below are kept because the
correction is measured against what the plan used to say, and because the reason they are the
WRONG shape is the finding that re-framed this stage.

**The split, which is the ruling (2026-09-18, D142).** The consult refused the choice as posed.
Branch (ii) as written **fuses two things with very different prices**: the *labelling* (what a
reader is told about a converged state) and the *cost* (whether a non-Abelian group can make the
ERI machinery cheaper). The labelling half is **taken now** — full-group labels are a MUST, run on
the full group, with UNKNOWN reportable. The cost half is **not declared away and not built**: it
is item 5 of §8.0, deferred until a consumer is NAMED. Branch (i) is therefore neither taken nor
refused as a whole; it is DISASSEMBLED.

**Tasks, re-read under the split:**
- **Branch (ii)'s labelling half — TAKEN.** Full-group labelling is a MUST (§8.0 items 2–3).
  The refusal-by-name it proposed is replaced by the stronger contract: **an undeterminable label
  is REPORTED UNKNOWN**, which is neither a refusal nor a guess (D142 §1(b), §5).
- **Branch (ii)'s "a-posteriori labelling where it is exact" — SUPERSEDED.** That clause is what
  bounded the labelling to the ground-state MO set. D142 rules the group is applied **every SCF
  iteration** and the a-posteriori stage is REPLACED, so the bound the clause assumes no longer
  exists. Its energy cost is why item 1 is deferred rather than done here.
- **Branch (i)'s cost half — DEFERRED ON A NAMED CONSUMER**, not on a lift gate. §8.4's
  representation-matrix action is what non-Abelian blocking costs, and item 5 of §8.0 is where it
  waits. **The per-irrep D^Gamma matrices are NOT built until a consumer is named.**
- **The lift gate is no longer needed in the form written.** A gate exists to re-open a declared
  restriction; D142 does not declare one, it makes the Abelian-only path a **user-selectable
  restriction** and keeps the full group as the default path.

**Outcome:** The branch decision, recorded as D142, with the split as its finding.
**Validation:** §8.0's order is reproducible from D142 §1–§3 alone.
**Size:** the decision is an owner ruling; the recording is under a day.

### 8.3 The Upgrade's LABELLING Core — Dimensioned Irreps, Degenerate Blocks, Manifolds

**Objective:** Give the symmetry module the three things an Abelian-only design structurally
cannot hold. Read with 8.4: this is the *labelling* half, not the *cost* half.

**Tasks:**
- **A dimensioned irrep.** Today `PointGroup` is 8 labels with no dimension, and
  `FullGroupTable::dimensions` exists but is consumed only by the a-posteriori stage. The
  module needs an irrep value that carries its dimension, so "this root belongs to E" is
  expressible as a d-dimensional object rather than as one string.
- **Degenerate-irrep SALCs.** `SalcSet` is atom-space-only, one string per row, and its own
  Doxygen states the Abelian assumption outright: "Because the computational groups are
  Abelian, every orbit carries each occurring irrep at most once ... so the projections are
  automatically orthogonal - no Gram-Schmidt step." That argument **fails exactly for
  non-Abelian irreps**, so the generator needs a Gram-Schmidt step and a deterministic
  partner convention.
- **A manifold record.** Nothing in the tree represents "these d roots are one degenerate
  state". `DegenerateSubspaceRecord` is the nearest thing and it is a *ground-state MO
  subspace* record. The excited-state analogue is what Stages 6–7 and Phase 5 Stage 53 need.
- **Labelling an arbitrary vector.** D106's labelling is post-SCF over a converged MO
  coefficient matrix. An excited-state root is a vector in the (ia) space, not an MO column,
  and no mechanism labels it. This is the gap behind Stage 47 §7.3's label clause.
- **Double group / spinor naming.** Measured at `3a107a53`: the tree contains **no** double
  group and **no** spinor support (`git grep -i "double.?group"` matches one identifier,
  `groupOrderInv`, a `double`; "spinor" matches only an aux-basis comment). The review's
  "or at least double-group symmetry" is an alternative this stage must price separately:
  it is the same dimensioned-irrep work plus a spin-double-valued label set, and it is the
  half that no current Phase 4 clause asks for.

**Outcome:** The labelling half of non-Abelian support, with degenerate manifolds
representable and deterministic.
**Validation:** Unit tests on NH3 (C3v, E) and benzene (D6h, E1u/E2g) — the two groups where
an Abelian label set cannot express the answer — plus a degenerate-manifold canonicalization
determinism test.
**Size:** 2–4 weeks of focused work.

### 8.4 The Upgrade's COST Extension — the AO Action Type (Blocking / Cost) [item 5]

**Objective:** Name the expensive half **separately**, and state plainly that no Phase 4
acceptance clause gates on it.

**Tasks:**
- **The structural finding, stated once.** The ERI-class reduction is defined as a **signed
  permutation over function indices** (`SymmetryReduction::permutation` and `::sign`). That
  holds for the Abelian computational groups because every non-identity element has order
  ≤ 2, so a C2 rotation or a mirror maps each Cartesian component to ±another one. An
  order-3 rotation does not: a C3 rotation in C3v carries a p shell to a linear combination
  with coefficients ±1/2, ±√3/2. So the barrier is **not a missing label** — it is the *type
  of the group action the whole class-aware Fock pipeline consumes*. Non-Abelian cost
  exploitation needs a representation-matrix action on shell spans, in every consumer.
- **Separate it from the gate.** Phase 4 Stage 1 §1.3 already rules this an optimization:
  "initially skip symmetry — validate correctness first, then add SymmetryPolicy as an
  optimization." The review's "not enough to block tensors, exploit degeneracy" describes
  this half; the review's excited-state/manifold point is 8.3's half. The two have very
  different prices and this plan refuses to fuse them.

**Outcome:** A written scope boundary: 8.4 is required before non-Abelian groups can be used
for *cost*, and it is gated by Phase 6-class requirements, not by Phase 4 acceptance.
**Validation:** A named consumer list, taken from the tree (the three engaged files and the
three refusal sites), each marked as needing or not needing the representation-matrix action.
**Size:** multi-week, and explicitly **out of this stage's first increment**.

### 8.5 The Consumption Contracts

**Objective:** Fix the seams the upgrade touches, before any of them move.

**Tasks:**
- **`PointGroup` is widened additively, never reindexed.** `FullGroupTable::correlation` is
  documented to index "the existing 8 Abelian tables' rows **in their order**", and the
  constexpr tables index `PointGroup` directly. New capability goes in a type **beside**
  `PointGroup`, with `LargestAbelianSubgroup` still total over `PointGroupName`.
- **The `target_symmetry` input key.** `ResponseOptions` carries `target_symmetry` today and
  Stage 41 §1.7 sketches its values as `"A1"`, `"B2"` — Abelian labels. Under D142 the key
  gains full-group labels (`"E"`, `"T2g"`) with **UNKNOWN as a reportable outcome** rather than a
  refusal for the case no single irrep covers, and the Abelian-only reading becomes an explicit
  user-selectable restriction that **says so in the schema**.
  Either way the key's meaning is written down once, in the schema, not implied.
- **Phase 5 Stage 51's `ActiveSpace` schema is the first downstream consumer.** It takes
  `orbital_irreps` and `active_irreps` as an int per orbital with `SplitByIrrep()` and an
  `irrep()` "direct product of occupied orbital irreps" (stage 51 lines 33–35, 43, 79, 125).
  An integer label set cannot represent a 2D irrep or its partner relation, so a Phase 4
  decision either extends this schema or records that benzene CAS(6,6)'s "D6h symmetry
  preservation" (Stage 53 line 260) and SA-CASSCF(6,6) over a degenerate manifold are out of
  reach. **This is the finding that makes the item a prerequisite rather than a preference**,
  and it sits in Phase 5, not Phase 4.
- **Class and partner conventions are recomputed, not stored.** The full-group tables'
  `OperationClass` descriptors exist because the runtime recomputes classes from the
  molecule-frame elements. A degenerate-partner convention must follow that rule.

**Outcome:** A seam list with one owner each and no ambiguity left in the `[response]` /
`[symmetry]` schema.
**Validation:** schema doc updated in the same commit as any key's meaning change
(`docs/phase1/qcx-run-schema.md`); `check_steps_summary.py` green.
**Size:** 2–4 days, and it is the part that lands under D142 **either way** — which is why
the split left it untouched.

### 8.6 Non-Regression — What the Upgrade Must Not Break

**Objective:** The Abelian path is landed, measured and pinned. A layer that changes its
results is a different and worse change than no layer.

**Tasks:**
- **Bit-identical off-state, with the D106 precedent as the contract.** `[symmetry]
  full_group = false` restores the pre-stage behaviour bit-identically (the output loses the
  `symmetry` block and nothing else changes). Any new layer lands behind the same kind of
  switch, with the same proof: pinned fixtures, on/off, byte-comparable results.
- **The three engaged consumers keep their semantics:** `integrals/src/fock_build.cpp` (the
  options-carried reduction), `integrals/src/lean_fock_build.cpp` (the wave-width factor and
  the `isTrivial` reading — "the reduction is trivial when ... the group's action on the
  CANONICAL SHELL PAIRS" is the identity), `integrals/src/ri_engine.cpp` (the orbit
  expansion, "DEFINED by the two reductions it expands over").
- **The three refusal sites keep refusing by name:** `integrals/src/qfmm_fock_build.cpp`,
  `integrals/src/ri_engine_chunk.cpp`, `integrals/src/ri_full_fock.cpp` refuse the reduction
  by name under the D131 contract. A new reduction flavour is refused the same way, never
  silently ignored.
- **The honest-output rule survives.** The straddle skip (a degenerate subspace crossing the
  aufbau boundary is recorded, not rotated) and the linear-dependence DEMOTION
  (`qcx-run-schema.md` §3.7: blocking requested and demoted, with the reason and evidence in
  the record) are both arbitrariness made explicit. A non-Abelian layer must record a
  manifold it cannot canonicalize rather than average it silently.
- **Determinism is a contract, not an accident.** Detection is deterministic because
  degenerate inertia eigenvectors are never used. A manifold basis is arbitrary up to a
  unitary; the existing answer is "diagonalize the Fock restricted to the subspace", which
  is deterministic. The new layer must choose an equally deterministic convention and test it.

**Outcome:** An on/off proof on the pinned fixtures plus the refusal-by-name surface intact.
**Validation:** The Abelian pins of `integrals/tests/` and the full-group label tests of
`scf/tests/` green and unchanged; the off-state byte-comparable.
**Size:** folded into 8.3; the proof is 1–2 days.

### 8.7 Documentation and D-Record

**Tasks:**
- **Architecture:** `docs/architecture.md`'s symmetry section and §7's labelling sentence
  carry the contract; they are updated by whoever owns that file (not by this stage's lane —
  see the lane note).
- **D-record at kickoff:** the branch decision, the 8.1 table, and any seam change.
- **Doxygen:** any new public header carries `///` per `docs/doxygen-conventions.md`; the
  `qcx-docs` target is the gate (zero warnings, `EXTRACT_ALL` stays NO).

**Outcome:** Docs current, decision recorded.
**Validation:** docs CI job and the `qcx-docs` target pass.

---

## Stage 8 Exit Criteria Checklist

- [ ] 8.1 table produced from existing driver output on the named fixtures (no new code).
- [ ] Each Phase 4 stage in 8.1's blocked column named individually, with its clause.
- [ ] Each Phase 5 item in 8.1's blocked column named individually, with its clause.
- [ ] The branch decision recorded as a D-number, reproducible from the table — **DONE as a
      SPLIT (D142, 2026-09-18); the branch framing itself is superseded by §8.0**.
- [ ] The labelling half landed: UNKNOWN reportable + the manifold key (item 2), the labelling API
      (item 3), and the NH3/CH4 end-to-end tests (item 4).
- [ ] The cost half scoped **not** landed, with its boundary written (item 5, §8.4).
- [ ] 8.5's seams fixed: `target_symmetry` and the Phase 5 `ActiveSpace` irrep schema say
      what they mean.
- [ ] 8.6's on/off proof green on the pinned fixtures; the three refusal sites unchanged.
- [ ] No stage in Phases 4–5 still asserts something the branch does not deliver.
- [ ] Architecture, decisions and the schema updated; Doxygen gate green.

**Stage 8 Deliverable:** A measured answer to the review's finding — the wall tabulated per
fixture, one branch taken and recorded, the seams named, and the Abelian path proven
untouched.

**Next Step:** Stage 1 — Response Infrastructure & TDA/TDDFT Core (this stage runs before it;
see the Sequencing note).
