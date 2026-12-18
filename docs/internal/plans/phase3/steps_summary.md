# Steps Summary — Phase 3 (Correlation I: RI/Laplace default)

One-line planning status per stage (phase-local; the global `docs/steps_summary.md`
covers Phase-1-era tracks). Status vocabulary: `done` / `partial` / `planned` /
`planning` / `not planned` / `dropped`. Master: `docs/phase3/phase3-master-plan.md`.
D-slot claimed per stage at kickoff; live landings follow the global D-record + row
protocol. Generator-owned: `tools/gen_phase_summaries.py` renders this file and
`tools/check_steps_summary.py` fails any commit where the two disagree - edit the
generator, never this file.


- **planned** — Stage 3.1: correlation infrastructure & accuracy framework: module + CorrelationAccuracy + RiIntegralProvider + rank-4 Tensor validation (`docs/phase3/phase3-stage31-infrastructure-plan.md`); agent: strong
- **planned** — Stage 3.2: RI-MP2 energy (canonical): RiMp2Energy/URiMp2Energy, pyscf pins 1e-8 (`docs/phase3/phase3-stage32-ri-mp2-plan.md`); agent: strong
- **planned** — Stage 3.3: Laplace-MP2 + local infrastructure: quadrature, Localizer, DomainBuilder, PairListSparse (`docs/phase3/phase3-stage33-laplace-mp2-plan.md`); agent: strong
- **planned** — Stage 3.4: SOS/SCS-MP2 + validation suite: variants + RiTensorCache hardening (D53) (`docs/phase3/phase3-stage34-sos-mp2-plan.md`); agent: strong
- **planned** — Stage 3.5: analytic gradients (HF/DFT/MP2): derivative recurrences + CphfSolver; parallel with 3.3-3.4 (`docs/phase3/phase3-stage35-gradients-plan.md`); agent: strong
- **planned** — Stage 3.6: CCSD (RI, spin-adapted): amplitude equations + DIIS + D1 diagnostic (`docs/phase3/phase3-stage36-ccsd-plan.md`); agent: strong
- **planned** — Stage 3.7: CCSD(T) (RI, GPU triples): (T) correction + cuBLAS batched GEMM (`docs/phase3/phase3-stage37-ccsdt-plan.md`); agent: strong
- **planned** — Stage 3.8: integration, hardening, close-out: integration suite + close-out report (`docs/phase3/phase3-stage38-closeout-plan.md`); agent: weak OK
