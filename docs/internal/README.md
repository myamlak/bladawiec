# Internal planning documents

This folder is the developer-facing record of how the qcx programme is planned and where it
stands. It is written for collaborators and contributors working on the code; it is not API
documentation (that is in `../api-guide.md`, `../input-guide.md`, `../output-guide.md` and the
Doxygen reference).

It contains:

- [`status.md`](status.md) — the current snapshot: what is done, what is in flight, what is next
  and what blocks what.
- [`protocol.md`](protocol.md) — how work is organised: lanes and ownership, the pull-request and
  tag rules, review and handoff practice.
- `plans/` — the phase plans and design notes: `plans/phase2/` through `plans/phase7/`.

## How to read the plans

The **plan of record** is `plans/phase2/phase2-replan-2026-12-13.md`. It supersedes the ordering
and item definitions of `plans/phase2/phase2-plan-2026-11-29.md` and
`plans/phase2/phase3-8-plan-2026-11-29.md` wherever they differ. The later phase master plans are
the context for what follows Phase 2:

| Phase | Master plan |
| --- | --- |
| 2 | `plans/phase2/phase2-master-plan.md`, `plans/phase2/phase2-replan-2026-12-13.md` |
| 3 | `plans/phase3/phase3-master-plan.md` |
| 4 | `plans/phase4/phase4-master-plan.md` |
| 5 | `plans/phase5/phase5-master-plan.md` |
| 6 | `plans/phase6/phase6-master-plan.md` |
| 7 | `plans/phase7/phase7-master-plan.md` |

Within each phase folder, plans are dated by filename where they were revised; design notes and
consultation findings sit beside the stage plans. The plans are historical records as well as
guides: where a plan and the current code disagree, the code and its tests are the evidence.

## Conventions

- Dates in filenames are the dates the document was written or amended.
- Item identifiers (`0.3`, `1.4`, `2.1`, `G4a`, `S4`, `R-B`, ...) are the identifiers used in the
  plan of record; pull requests and lane records refer to them.
- References to `Q-…` identifiers name questions put to an external design reviewer at a stated
  date. The question and answer records are working records kept outside this repository; the
  plan states the decision that came out of each.
- Paths under `.claude/` and references to working records name material kept outside this
  repository. They are recorded here for provenance and are not available in a clone.
- This folder is limited to engineering planning; submission and journal correspondence are not
  kept in this repository.

## Updating this folder

`status.md` is a snapshot, not a gate: update it when a milestone lands or the queue changes
materially, and date the update. When a plan is superseded, add the new plan beside it and point
the index at the new one rather than deleting the old record.
