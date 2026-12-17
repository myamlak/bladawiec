# How the work is organised

The programme is developed across several repositories and parallel work sessions ("lanes").
This page states the working rules that all lanes follow. The plan itself lives in
[`plans/`](plans/); the current snapshot is [`status.md`](status.md).

## Lanes and ownership

| Lane | Repository | Owns | Asks before touching |
| --- | --- | --- | --- |
| qcx | `myamlak/bladawiec` | the qcx feature queue and maintenance slot, schema, refusal registry, run record, input keys, docs, verification matrix, pins of all libraries; orchestration and review | — |
| excgrid | `myamlak/excgrid` | excgrid features, its records, docs and releases | qcx's pin and consumer surface |
| vibgeo | `myamlak/procrustics` | coordinates, optimiser, finite-difference surface, CI and docs | qcx's schema and refusal ids |
| device | qcx feature session | `backend/` CUDA, `integrals/` CUDA and `gpu_fock_build*`, device AO evaluator under `grid/`, device tests and benchmarks | root/module CMake beyond target sources, `ci.yml`, refusal registry, schema |
| response | qcx feature session | `response/`, Hessian and second-derivative walks, `properties/` Hessian pieces, `grid/` XC kernel action and third derivatives | refusals, schema/input keys, root CMake, `tests/seams/`, `docs/refusals.md` |
| builders | qcx feature session | `integrals/` builders, screening, RI, QFMM sources and tests; driver planner and distribution files | refusals, schema/input keys, root CMake, `tests/seams/`, `docs/refusals.md` |
| boys | `myamlak/boys` | released Boys tags | — |

A feature session may add a row to its module's `refusals.def` and run `gen_refusals.py` locally,
and lists every registry or schema line in its handoff; qcx reconciles the registry, schema and
version bump when the change merges. The qcx lane is serial: one feature PR at a time plus at most
one maintenance PR that moves no number and no public signature.

## Handoff to qcx

A lane that has a change ready sends qcx a handoff containing:

1. the branch name and head commit (pushed);
2. a proposed PR title (a few words) and a description of at most four plain bullets;
3. the build and test evidence: commands, numbers, tolerances, pass/fail counts;
4. the files touched, and any schema, input, record key or refusal row added or proposed;
5. dependencies on other branches or releases, and anything still open.

qcx reviews the branch, opens the PR with the measured evidence, runs the CI matrix and squash
merges; the lane then rebases or recreates its next branch on the new `main`.

## Pull requests, merges and tags

- **Public repositories are PR-only.** Changes to a public repository land through a pull request
  on a branch; direct pushes to `main` are not used (documentation refreshes and urgent metadata
  fixes are the only exceptions and still go through a reviewed commit).
- **One open PR per repository.** PRs are serialised; no stacked branches unless agreed with qcx.
- **Title:** the change in a few words — verb and object, sentence case. No type prefix, ticket
  number, tooling name or internal planning vocabulary.
- **Description:** at most four short plain bullets, one sentence each. No semicolons, headings,
  tables, long clauses, test/CI status, history, future or pending items, or attribution footer.
  Evidence and measurements go in the lane record and the handoff.
- **Review:** every PR is peer-reviewed before merge by a session other than its author, and the
  CI matrix must be green on the PR head. A Linux failure is fixed before Windows minutes are
  spent.
- **Merge:** squash merge, one commit per PR on `main` (the PR title becomes the commit subject).
- **Tags:** annotated, created on the squashed merge commit of `main` after the merge. An
  existing tag is never moved. A release tag's tree declares its own version.
- **Commits:** subject-only messages (no body), no tool attribution, explicit paths staged.
  Hooks are never bypassed (`--no-verify` is forbidden).

## Quality gates

Every qcx change runs, at the level the change reaches:

- the module DAG check (`tools/check_dag.py`), refusal-id checks
  (`tools/check_refusal_ids.py`, `tools/gen_refusals.py --check`), the refusal-migration ratchet
  (`tools/check_refusal_migration.py`), style guards and the docs gate;
- the unit and seam tests for the modules touched, then the full CI matrix;
- for a numerical feature, the finite-difference, exact-limit and symmetry controls stated in
  its plan gate row, with their measured numbers;
- no test or gate is weakened to make a change pass: the change is the suspect.

## Layer and compatibility conventions

- Errors are values (`qcx::Result<T>`, `procrustics::Status`): nothing throws across a library
  boundary.
- Fallible types are constructed through a static `Create(...)`.
- Accuracy is chosen once through the documented ladder, not tuned per subsystem.
- The API reference and frozen boundary contracts live in the module docs and
  `docs/kernel-api.md` (excgird), `docs/api-guide.md` (qcx); a change to a frozen contract is a
  versioned release, not a refactor.
- Generated code is committed and checked against its sources (for example excgrid's
  `xc_defs/*.ey` through `tools/regenerate.py`); it is never edited by hand.

## Working records

Lane records, session handoffs, consultation answers and question logs are working records kept
outside the repository (under `.claude/` in the local checkout). They are not published here;
documents in this folder refer to them by name for provenance. Do not put credentials, personal
data or unpublished research material into these internal planning documents.
