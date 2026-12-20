# Programme status

Snapshot as of **2026-12-17**. For the authoritative item list and gates see
[`plans/phase2/phase2-replan-2026-12-13.md`](plans/phase2/phase2-replan-2026-12-13.md).

## Repositories

| Repository | Current state |
| --- | --- |
| `myamlak/bladawiec` (qcx) | `main` at `e213908a` (version 0.21.0); one feature PR open: #31 |
| `myamlak/excgrid` | annotated tag `v0.26.5` (PR #40, deposit commit `bbd12751`); `main` also carries the README refresh `d41c3248`; v0.27.0 range-separated hybrids in progress |
| `myamlak/boys` | annotated tag `v5.4.0`; qcx pin port queued |
| `myamlak/procrustics` | `main` v0.8.0 (README refresh `13650191`); PR #10 open (L-BFGS and the v1 step control) |

## Done recently

- **PR #29 / v0.20.0** — `Calculation` seam and the refusal-id registry (`qcx::Error::id`,
  named refusals, `docs/refusals.md`, the seams test).
- **PR #30 / v0.21.0** — out-of-core tensor store (`tensorstore` module) and the dense-view seam.
- **Refusal migration (item 0.3)** — modules converted in the branch
  `myamlak/qcx-refusal-migration`: six modules, `scf`, and `integrals` (49 sites, 29 new refusal
  rows). Checks clean; Debug `qcx-integrals-tests` and the seams test pass. The `driver` module
  and a small ratchet cleanup are in progress; the branch is not pushed yet.
- **excgrid v0.26.3, v0.26.4, v0.26.5** — the D4 reference-data conventions, the analytic D4
  Hessian with charge response, and the deposit under
  `docs/records/d4-dispersion-specification-2026-12-14/`; `v0.26.5` refreshes the deposited
  measurement-side scripts.
- **README and citation metadata refresh** across the public repositories.

## In flight

| Item | Lane / owner | Where it stands |
| --- | --- | --- |
| 1.5 CUDA compile-only CI leg | device | PR #31 (`myamlak/qcx-cuda-ci-1.5`, head `50f4cc0a`): a `linux-cuda` job compiles and device-links the CUDA targets with no GPU and runs a planted host-only-call control. CI largely green; `linux-cuda` passed on its second run after pinning CMake 4.4.2 in the image. Waiting for the remaining jobs before merge. |
| 2.1 public second-derivative walks (one- and two-electron) | response | Branch `myamlak/qcx-response` at `a5a5f7a5` reviewed and ready; PR queued behind #31 (one open PR per repository). |
| 1.4 MPI driver half, extended to `BuildJkMany` | builders | Branch `myamlak/qcx-builders` at `437a72e8` committed, MPI OpenMPI 2/4-rank rows pass in WSL, MSVC driver tests pending; waits for #31 to merge, then rebase onto new `main`. |
| 4.3 device XC and device AO evaluator | device | Starts on a fresh branch from `main` once #31 merges. |
| Refusal migration finish (0.3) | qcx | `driver` sites (46) and the ratchet cleanup; then peer review, push, PR after the queue. |
| Procrustics PR #10 (L-BFGS and v1 step control) | vibgeo | macOS x64 failed one redundant-internal LJ7 gate (pre-existing endgame trust-floor collapse). A rule change is being implemented: only trust-bound rejections count towards `kTrustCollapse`. |
| excgrid v0.27.0 (range-separated hybrids) | excgrid | In progress after v0.26.5. |
| Excgrid pin port (Q-713) | qcx | Prepared in a worktree; rebases after the refusal migration lands; regenerate `docs/refusals.md` and check the pin target (plan named v0.26.2; v0.26.3–0.26.5 change only deposit/version text). |
| Boys pin port (Q-714, target v5.4.0) | qcx | Ready after the excgrid pin. |

## Next after these

The ordered queue is §4 of the plan of record. In summary: finish the refusal migration, land
the queued feature PRs in order (#31, 2.1, 1.4), then the library pins, then the Block 1 items
(1.6 LinK, 1.7 QFMM crossover, 1.8 planner, 1.13 sn-K), the 2.x response/Hessian items
(0.5 CPU device buffer, 2.2 Hessian and frequencies, 2.3, 2.4 RI-J Hessian, 2.5), and the
device/MPI block.

## Gates and housekeeping

- Every qcx PR: one feature PR plus at most one maintenance PR per repository; peer-reviewed by
  a session other than its author; squash-merged; annotated tags only after merge, never moved.
- Checks: `tools/check_dag.py`, `tools/check_refusal_ids.py`, `tools/check_refusal_migration.py`,
  `tools/gen_refusals.py --check`, `tools/check_style_guards.py`, the docs gate, and the CI
  matrix; a feature PR carries the measurements that verify its gate row.
- Open documentation debt: `docs/maintainer-guide.md` still states CMake 3.27 as the minimum
  while the build sets policy CMP0167 (CMake 3.30); the public READMEs were refreshed
  2026-12-17 and repository descriptions need a token with admin scope to update.
