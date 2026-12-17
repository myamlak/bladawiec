# Steps Summary — Phase 6 (Geometry / TS / Vibrations)

One-line planning status per stage (phase-local; the global `docs/steps_summary.md`
covers Phase-1-era tracks). Status vocabulary: `done` / `partial` / `planned` /
`planning` / `not planned` / `dropped`. Master: `docs/phase6/phase6-master-plan.md`.
D-slot claimed per stage at kickoff; live landings follow the global D-record + row
protocol. Generator-owned: `tools/gen_phase_summaries.py` renders this file and
`tools/check_steps_summary.py` fails any commit where the two disagree - edit the
generator, never this file.


- **planned** — Stage 6.1: function evaluation framework: FunctionEvaluator over energies/gradients (`docs/phase6/phase6-stage61-function-evaluation-framework-plan.md`); agent: strong
- **planned** — Stage 6.2: gradient implementations for all methods: per-method gradients through the Lagrangian driver (`docs/phase6/phase6-stage62-gradient-implementations-plan.md`); agent: strong
- **planned** — Stage 6.3: internal coordinates: redundant internals over Boost.Graph connectivity (`docs/phase6/phase6-stage63-internal-coordinates-plan.md`); agent: strong
- **planned** — Stage 6.4: optimization framework: RFO/P-RFO, GDIIS, quasi-Newton (`docs/phase6/phase6-stage64-optimization-framework-plan.md`); agent: strong
- **planned** — Stage 6.5: Hessian management: analytic + numerical Hessians (`docs/phase6/phase6-stage65-hessian-management-plan.md`); agent: strong
- **planned** — Stage 6.6: vibrational analysis: normal modes + thermochemistry (`docs/phase6/phase6-stage66-vibrational-analysis-plan.md`); agent: strong
- **planned** — Stage 6.7: reaction path following: IRC, growing-string/NEB (`docs/phase6/phase6-stage67-reaction-path-following-plan.md`); agent: strong
- **planned** — Stage 6.8: constrained optimization: B-matrix projection (`docs/phase6/phase6-stage68-constrained-optimization-plan.md`); agent: strong
- **planned** — Stage 6.9: phase 6 integration: full-phase integration (`docs/phase6/phase6-stage69-integration-plan.md`); agent: weak OK
