# Phase 2 funded programme after the three-axis gap audit, 2026-11-01

> **Amended 2026-11-29.** `phase2-plan-2026-11-29.md` is the plan of record for the remainder.
> It supersedes this programme's ordering and these item definitions: B1 (no four-block operator
> in a gradient; ROHF/ROKS included), D4 (charge-relaxed required; ATM in), G4 (order-2 tier
> already exists), E1 (RI-J orbit expansion exists; RI-K aux-orbit to Phase 3), C1 (the linux-mpi
> leg exists; extend and require it), H1 (closed except NOCV on ROHF/ROKS), B2 acceptance (DFT
> rotational sum rule replaced by a measured grid bound), Stage 20 (level 1 in, wedge measured),
> and the added items N5–N11 and R6. The amendments are tabulated in that document's §6; the
> debt register with a phase for every entry is its §5.

Status: this is the executable programme created by the owner's decisions of 2026-11-01 and the
three gap audits (`gap-audit-methods.md`, `gap-audit-platforms.md`,
`gap-audit-symmetry-algorithms.md`). It supersedes the per-item sketches in the Q-352 answer where
the adopted designs differ. The design detail is in `q353-q354-q355-adjudication.md` and the three
answers; this file fixes the scope, the order and the acceptance.

## The end state and the bar

After Phase 2 the package is a fully capable HF/DFT package: no cheap excuse may leave out
something important and useful. The operative minimum is full support for HF and DFT, every
variant, on CPU or GPU, with symmetry, properties, algorithms, good performance, parallelism,
memory scaling, and the three execution targets (CPU-only, CPU+GPU, clusters) each as one complete
path. Inclusion is decided on fundamental grounds, never on what the tree refuses today.

## Owner decisions, 2026-11-01

| # | Decision |
| --- | --- |
| 1 | Open-shell derivatives (UHF/UKS) funded: first-order now, second-order with the Hessian arc. |
| 2 | ROHF and ROKS ruled in; Stage 10 amended. |
| 3 | Range-separated hybrids funded, including the attenuated-ERI kernel. |
| 4 | A production meta-GGA set funded; the set is enumerated and its generator reach measured. |
| 5 | Stage 13 un-deferred; bare MPI per the 2026-09-20 ruling; distribute-device-dispatch at kickoff. |
| 6 | The complete GPU path funded: Stage 11 after the gradient arc, then device derivative/response; compile-only CUDA CI and a Linux preset first. |
| 7 | The matrix-free response operator funded. |
| 8 | All designed strong forms funded (LightPath, RI-J, RI-K, UHF/UKS J-half), then the irrep question. |
| 9 | The total analytic Hessian assembly is a Phase 2 stage on the coupled-perturbed route. |
| 10 | Stage 20 starts after the sigma/tau Hessian PR merges: block 0 plus the full-group wedge. |
| 11 | The runtime-effectiveness instrument is built: a shared-link mode and a wall-time gate. |
| 12 | Property coverage: wavefunction view and declarations, plus closing Fukui-on-KS and NOCV on UHF and functional methods; the Z caps stay documented limits. |

## Workstream D — the derivative chain (first, because everything downstream uses it)

**D1. Matrix-free response operator (decision 7).** Replace the dense AO `n^4` and MO
`orbitals^4` tensors in the response reference/operator. Route chosen by measurement between
on-the-fly screened MO integrals, a density-fitted operator over the existing RI-J derivative, and
a combination. Files: `response/include/qcx/response/matrix_free_eri_derivative.hpp` (new),
`response/src/`, `properties/src/gradient.cpp`, `integrals/include/qcx/integrals/ri_gradient.hpp`.
Acceptance: a gradient run at n≈120 and n≈200 with the default cap allocates no dense tensor;
agreement with the dense route at 1e-10 where both fit; per-matvec time within factor 3 of dense.
This is first because it removes the small-molecule ceiling the Hessian would otherwise inherit.

**D2. Unrestricted derivative arc (decision 1).** `UhfGradientReference` from `UhfResult`; the
four-block (αα, αβ, βα, ββ) `UnrestrictedOrbitalHessian` with matrix-free action; the unrestricted
response solve; spin-resolved derivative Fock blocks; the UKS kernel per spin; the stationarity
gate; driver admission of `total_gradient` on `uhf`/`uks`. The αβ/βα blocks carry Coulomb coupling
without exchange, so the cost gate is block-aware, not a flat 4×. Files:
`scf/include/qcx/scf/uhf_gradient_reference.hpp` (new),
`response/include/qcx/response/unrestricted_orbital_hessian.hpp` (new), `properties/src/`, the
existing closed-shell operator/state/kernel. Acceptance: central finite differences of the energy
at 1e-7 on at least two UHF and two UKS fixtures; response contribution checked against the
gradient at 1e-10; `ResponseStateReport` carries the matvec count and residual.

**D3. ROHF/ROKS (decision 2).** The seam spike (2026-11-01, `rohf-roks-seam-spike.md`) settles
it: the closed-shell additive seam cannot carry a restricted open-shell Fock (all three callbacks
receive one spin-summed density), but the per-spin seam can, unchanged, with the dictionary
`D_c = 2 D_beta` and `D_o = D_alpha - D_beta`; the driver's split builder already computes
`F_s = H + J[D] - K[D_s]`, and `MakeUksSeam` is the ROKS seam as it stands. The missing piece is
the SCF loop: the Roothaan effective Fock, fixed closed/open occupations, one DIIS channel with
per-column weights `(2 I_c, I_o)`, and the `P_c`/`P_o` projectors. Cost 9–11 days after the
spike, bounded at 12, with effective-Fock oscillation and an open level above a virtual as the
named failure modes. Acceptance: OH/STO-3G doublet at the tree's external reference
−74.36153805173 with `<S^2> = 0.75`; triplet H2 (`nBeta = 0`) equal to UHF; closed-shell ROHF
equal to RHF; closed-shell ROKS equal to RKS and UKS; open-shell ROKS variationally above UKS.

**D4. Total analytic Hessian assembly (decision 9).** Coupled-perturbed route only. Public
second-derivative S/T/V and ERI (the internal MD machinery already accepts order 2; no new
recurrence); RI-K second derivatives (funded); the 2n+1 assembly; the coupling of the fixed-density
XC Hessian with the first-order density response; the driver key `properties.total_hessian`.
Acceptance: central finite differences of the total gradient at 1e-7; symmetry 1e-12; translational
and rotational sum rules 1e-10; no dense `n^4` (D1 default).

**D5. Irrep decomposition (decision 8, second part).** Decompose derivative and response objects
into irreps; the totally symmetric projector is for the ground-state Fock only. Files:
`symmetry/include/qcx/symmetry/irrep_derivative.hpp` (new), `response/`. Acceptance: a derivative
with respect to a non-totally-symmetric displacement transforms as that irrep; the irrep-blocked
solve equals the full solve at 1e-10 and is faster on a symmetric fixture.

## Workstream E — execution targets

**E1. MPI (decision 5).** Reconcile the Stage 13 plan, the bare-MPI ruling and the
distribute-device-dispatch note. First increment: an execution context owning the communicator and
a two-rank all-reduce smoke test on Linux and Windows; then the static dispatcher over the
shell-quartet batches with the last rank padded (refuse only when a rank gets no work); the
distributed Fock reduction; rank-to-device mapping; the distributed eigensolve and parallel I/O
remain later unless the phase funds them. Acceptance: 2- and 4-rank runs agree with the
single-process builder within the certified-bound tolerance; the smoke test is a CI gate.

**E2. GPU completion (decision 6).** First the compile-only CUDA CI leg and a Linux CUDA preset
(so the tree cannot drift), then Stage 11: the device tiered AO evaluator and the device XC
energy/potential kernel, owned by excgrid in a new CUDA grid component composed by the driver, then
the device derivative and response increments. Multi-GPU and stream overlap are measured, not
assumed. Acceptance: CPU and device agree at the certified-bound tolerance; a GPU DFT SCF run from
an input file; the compile-only leg on every push.

## Workstream F — functional families

**F1. Range-separated hybrids (decision 3).** The attenuated-ERI kernel: determine whether the
erfc-attenuated integral reduces to a second Boys-like evaluation or needs a new recurrence; carry
orders 1–2; the RSH route in excgrid; one production RSH. Acceptance: reference energy from an
independent code at 1e-8; the limits ω→0 and ω→∞ reproduce the hybrid and full-exchange forms;
derivative tiers against finite differences at 1e-7.

**F2. Production meta-GGA set (decision 4).** The generator probe (2026-11-01) settles the
reach (`meta-gga-generator-probe.md`): **TPSS is reachable today** with no generator change
(2–3 days); **SCAN (4–6 days) and r2SCAN (6–8 days) need a piecewise meta-GGA skeleton and entry
point**, because the current branch mechanism is five variables wide and silently mis-compiles
when handed seven. The set is six kernels, exchange and correlation being separate names. The
contract suffices (n, sigma, tau; the tau convention already matches Libxc). The meta-GGA path
must also carry the zero-gradient guard the GGA path has (`radicalVars`,
`ExGuardSigmaRadical`); a functional written in `s = sqrt(sigma)` currently emits NaN in the
sigma derivatives at an exactly zero gradient. Sequence: TPSS first, SCAN and r2SCAN after the
skeleton; derivative tiers generated from the same definitions; the exact-condition gates
(uniform gas, scaling, one-electron self-interaction cancellation), each with a deliberate broken
case. Acceptance: reference energies at 1e-8, exact conditions pass, finite differences at 1e-7.

## Workstream G — symmetry, algorithms, planner

**G1. Strong forms (decision 8).** Implement the LightPath local mixed rule, the RI-J and RI-K
strong forms on the auxiliary-function orbit, and the UHF/UKS J-half; then the irrep route for the
non-totally-symmetric objects. Acceptance per builder: strong = plain = weak at 1e-12 with a
reduced contraction count; a non-totally-symmetric density refuses by name; the LightPath fixture
reads the contraction and wall counters.

**G2. Fock-build planner.** The smallest useful version: the provider interface over the existing
half adapters, two halves spellable in the input, the refusal when a constraint is unsatisfied, and
the owner's acceptance example (direct J with a linked density-fitted K). The decision is recorded
in the run record.

**G3. Stage 20 (decision 10).** Block 0 (surface `XcScreeningCounts::points` per iteration) and
the reservation already adjudicated (a named wedge enum in `XcGridSettings` plus the per-point
multiplicity seam), then the labelling audit, the Daul rules for non-octahedral groups, and the
full-group wedge. Acceptance: the NH3 equivalent-atom spread drops to machine noise; energy and
potential agree with the full grid at 1e-10; the wedge factor shows in wall time.

## Workstream H — properties, physics, instrument, portability

**H1. Property coverage (decision 12).** The wavefunction view and per-property capability
declarations, the generated coverage matrix, and the closure of Fukui-on-KS and NOCV on UHF and
functional methods; the Z caps stay documented. Acceptance: the matrix shows every property ×
method × refusal, and each hole has a test that names the missing capability.

**H2. ECPs.** The radial term in the one-electron Hamiltonian and the electron count; a named
refusal until it lands. Acceptance: a reference ECP energy for the same ECP and basis at 1e-8, and
the correct electron count.

**H3. Dispersion.** The D4 coordinate gradient (frozen-charge, finite differences at 1e-6, zero net
force) and any dispersion Hessian, or a named refusal with the funded path recorded.

**H4. Runtime-effectiveness instrument (decision 11).** A shared-library configuration
(`BUILD_SHARED_LIBS` in the first-party CMake) and a base-versus-head hot-call comparison with the
canary, wired as a gate. Acceptance: both link modes measured and reported per change.

**H5. Portability.** Record the owner's decision on a baseline x86-64 build and an ARM64 NEON
tier against the 2026-10-17 AVX2 ruling; price each option with the two measurements named in the
platform audit. This is an owner decision, not a lane decision.

## Sequence

Wave 0 (foundation and measurement): H4 instrument, H1 property view, G2 planner interface, D3
seam spike, F1 kernel spike, F2 generator probe, H2 ECP refusal and maths, H3 D4 gradient, H5
pricing. These are small and independent.

Wave 1 (derivative core): D1 matrix-free operator, D2 unrestricted arc, G1 strong forms, G3 block 0
and reservation. D1 and D2 share the response structures; the ownership map puts
`response/include/qcx/response/response_operator.hpp` under D1 first, D2 extending it.

Wave 2 (Hessian and symmetry): D4 total Hessian assembly, D5 irrep decomposition, G3 wedge.

Wave 3 (execution targets): E1 MPI first increment in parallel with Wave 1 (the smoke test does not
depend on the GPU), then E2 GPU as the owner's hold lifts after the gradient arc merges.

Cross-cutting: F1 and F2 can run from Wave 0 because they are excgrid-side; they do not gate the
derivative chain.

## What is measured before a promise is made

- The meta-GGA set's reach through the tau generator (F2 probe).
- The attenuated-ERI route (F1 spike).
- The matrix-free route (D1 measurement at n≈120/200).
- The unrestricted operator's block cost (D2 block-aware gate).
- The MPI first increment (E1 two-rank smoke).
- The GPU paying regime (E2 host/device split).
- The portability options (H5 pricing).
- The D4 frozen-charge validity (H3 finite differences).

## Open owner decisions

- H5: baseline x86-64 and/or NEON; the pricing is produced first.
- F2: the final production set, after the generator probe.
- E1: the distribute-device-dispatch note conflicts with Stage 13's host-loop plan; the kickoff
  settles it, and the smoke test decides the library and the Windows build.

## Record corrections still to make

- The master plan's "D4 appears nowhere" is stale: the dispersion module landed, and at 2026-11-06
  its D4 frozen-charge gradient and its frozen-charge coordinate Hessian are both in main (the
  Hessian merged as `3f8bdeeb`; the D3 Hessian and the D4 charge-relaxed derivative refuse by
  name). The driver key `properties.total_hessian` is still absent — that is D4's own scope, not
  the dispersion module's.
- Stage 17's "sigma/tau Hessian in implementation" is landed at `9eecbc5e`.
- PR4 records the double-hybrid seam as joined to the excgrid umbrella; only the status enum landed.
- Stage 9's maximal-coverage ruling names a set the plan never enumerated.
