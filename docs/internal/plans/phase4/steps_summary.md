# Steps Summary — Phase 4 (Response Theory)

One-line planning status per stage (phase-local; the global `docs/steps_summary.md`
covers Phase-1-era tracks). Status vocabulary: `done` / `partial` / `planned` /
`planning` / `not planned` / `dropped`. Master: `docs/phase4/phase4-master-plan.md`.
D-slot claimed per stage at kickoff; live landings follow the global D-record + row
protocol. Generator-owned: `tools/gen_phase_summaries.py` renders this file and
`tools/check_steps_summary.py` fails any commit where the two disagree - edit the
generator, never this file.


- **planned** — Stage 1: response infrastructure & TDA/TDDFT core: module + Davidson engine + TDA/Casida + pins vs pyscf (`docs/phase4/phase4-stage41-response-infrastructure-tda-tddft-plan.md`); agent: strong
- **planned** — Stage 2: CPHF/CPKS & response properties: polarizabilities (static/dynamic) + ResponseState (`docs/phase4/phase4-stage42-cphf-cpks-plan.md`); agent: strong
- **planned** — Stage 3: EOM-CC (EE) foundation: H-bar matvecs + non-Hermitian Davidson; CCSD from Phase 3 (`docs/phase4/phase4-stage43-eom-cc-plan.md`); agent: strong
- **planned** — Stage 4: excited-state gradients: integral derivatives + Z-vector; overlaps Phase 3 Stage 3.5 (`docs/phase4/phase4-stage44-excited-state-gradients-plan.md`); agent: strong
- **planned** — Stage 5: dressed TDDFT & advanced response: dressing decorator + range-separated hybrids (`docs/phase4/phase4-stage45-dressed-tddft-plan.md`); agent: strong
- **planned** — Stage 6: performance, parallelization & hardening: GPU contractions + checkpoint/restart + diagnostics (`docs/phase4/phase4-stage46-performance-hardening-plan.md`); agent: weak OK
- **planned** — Stage 7: validation, documentation & phase closure: pyscf/ORCA suites + theory docs + closure report (`docs/phase4/phase4-stage47-validation-closure-plan.md`); agent: weak OK
