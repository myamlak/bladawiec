# Stage 17 — the excgrid corner set and the third-derivative seam

Status: PLANNED 2026-11-01 from the first Q-235-plan answer, checked against `external/excgrid`
at `7e5bcce`. The second answer may revise the open items; no code has been changed.

## 1. Version and tag

`external/excgrid` `CMakeLists.txt` states version 0.4.0 while the newest tag is `v0.1.2` and the
pinned commit is `v0.1.2-3-g7e5bcce`. The two consult answers disagreed (0.2.0, 0.1.3, or no tag).
The owner ruled on 2026-11-01 for Option A: the next excgrid change amends the version to 0.1.3 in
the same change that closes the corner set, and the owner tags `v0.1.3` on the merge. Tags and
releases are the owner's act; the plan prepares the commit, not the tag.

## 2. The corner set

The second-derivative tier is complete for all 24 functionals (excgrid #3, `7e5bcce`). Four of
the answer's five corner items were closed in that change and are recorded here as such so no
lane re-opens them:

1. **pbe_c and pw91_c zero-gradient guards — closed.** Both `.ey` sources use `TierRational`,
   which squares the gradient only through its radicand; the radicand guard the answer describes
   is gone.
2. **pbesol sum-level cancellation — closed.** `pbesol_exchange.ey` uses `TierCancelSum`, which
   cancels the shared `Sqrt(sigma)` quotient inside the numerator sum before differentiation.
3. **mpw91/p86/b3p86 divergence — closed as a proof, not a patch.** The test pins the four names
   in `kTierHolesAtZeroGradient` and derives p86's `-3a/(4 sqrt(gamma))` curvature; b3p86
   inherits it. No generator change is made for them.
4. **p86's guard — measured 2026-11-01, and the finding is different from both answers.** Full
   evidence in `.claude/lane-status/p86-guard-measurement.md`:
   - the order-1 guard changes no value beyond double rounding (within 2 ulp of the 60-digit
     unguarded limit; its contribution is below 1e-152). The "guard changes an order-1 value"
     premise is refuted for p86;
   - the tier is NOT guarded, contrary to the source comment: `SigmaGuard` is declared in the
     generated file and never used, because the tier's guard repair calls `ExGuardSigmaRadical`
     without the CSE list, so a tag-hidden radicand is never shifted. Entries 2,3,4,6,7,8
     therefore emit `NaN` at zero gradient while their limits are finite
     (dA/drhoA = -0.0258088565317446525903, dA/drhoB = -0.0223824730836860736508, u = 1,2,1);
   - entries 9-14 genuinely diverge as `-3 A a/(4 sqrt(gamma))` (A = 0.0097579837967541187,
     a = 0.40414477225216413) and stay refused by name;
   - b3p86 inherits the hole positions exactly (0.08 Slater + 0.72 B88 + 0.19 VWN5 + 0.81 P86).
   Work item: fix the generator's tier guard to pass the CSE list (or supply the all-gamma closed
   form validated in the note), correct the source comment, and make the zero-gradient test
   require finiteness for entries 2,3,4,6,7,8 while pinning divergence only for 9-14. The first
   measurement above is now done; what remains is the fix and its acceptance.
5. **becke88/pw91 asinh closed forms — open verification.** `AsinhOverX` and `AsinhOverXDerivX2`
   exist in `include/excgrid/internal/asinh_over_x.hpp` and no test references them. Add an
   independent exact-condition test evaluating both at zero against the analytic limits, to
   double precision. The second answer fixes the acceptance values: 0.0229209731018569 and
   0.0903626801447989 for the two channels at rhoA = 0.31, rhoB = 0.22, the becke88 hand-derived
   sigma-sigma entries at zero gradient. An independent 80-digit recomputation found that the beta
   constant is the 15-digit rounding of the guard-free limit, while the emitted expression carries
   a `rho + Tiny` guard that shifts it by about 2.4e-15 relative (in its last digit). The test
   therefore pins the emitted value through an in-test derivation and uses the given constants as
   guard-free limits, with that shift stated as the tolerance's reason.

## 3. The third-derivative seam

Adopt the seam both answers share, in the second answer's lighter shape:

- add `XcFunctional::EvaluatePointWithThirdDerivatives` to `include/excgrid/kernel.hpp`, with a
  default implementation returning `kRefusedThirdDerivativeCoverage`;
- reserve `kThirdDerivativeContraction` in the request surface and
  `kRefusedThirdDerivativeCoverage` in `KernelStatus`;
- no reserved field in `PointResult` and no unused tensor struct. The first answer proposed
  dedicated `PointThirdDerivative` structs; the second defers them to the funded order-3 arc. The
  entry point and the status are the seam, and the contract tensors arrive with the tier that uses
  them;
- document the refused entry in `docs/kernel-api.md` (which already states that nothing above the
  second tier is built) and pin the default refusal with a test. No hot-path growth: the second
  tier's layout and `kSecondDerivativeCapacity` are untouched.

## 4. Order-3 arc (planned, not built)

- Generator caching: store the first and second symbolic expansions on disk so the third
  derivative does not re-evaluate them (cost of a full order-3 expansion is several times the
  second tier's).
- Exact-condition families: uniform-gas limit, coordinate scaling, and the TDDFT kernel-derivative
  finite-difference gate.
- Scope stays the funded Phase 2 scope; the seam above is carried now because it makes the arc
  mechanical later.

## 5. Order of work

1. The p86 measurement and, if the guard moves an order-1 value, its rewrite.
2. The asinh exact-condition test.
3. The version amendment to 0.2.0 in the same change.
4. The third-derivative seam (header, default refusal, docs, test).
5. Owner tags `v0.2.0` on the merge.
