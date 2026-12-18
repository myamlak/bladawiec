# The order-3 derivative tier — design record (2026-11-16)

Status: PLANNED, not funded. Inputs: T1 Q-445 answer and its adjudication
(`.claude/lane-status/Q-445-adjudication-2026-11-16.md`), the seam carried by
`Q-444` (`EvaluatePointWithThirdDerivatives`, default
`kRefusedUnsupportedCapability`), and the stage17 plan section 4.

## Scope

The order-3 XC kernel tier: third derivatives of the XC energy density with
respect to the density components, for the electronic (fixed-density) channel.
The grid-motion third channel is a nuclear third-derivative item, not part of
this tier. The TDDFT XC kernel derivative is the first consumer.

## Generator cache (accepted)

Cache the expanded and optimised symbolic lists for the energy, first and
second derivatives per functional branch in a build directory, never
committed. Key the cache on the SHA-256 of the functional `.ey`, the
definitions and generator `.ys`, and the vendored Yacas version. On a hit,
deserialize and skip the expansion; on a miss or stale key, run the full
expansion and write the cache. A full regeneration is already about fifteen
minutes (TPSS alone 785 s); the cache is what makes an order-3 trial affordable.

## Contract (partly settled)

The seam is fixed: `EvaluatePointWithThirdDerivatives(const PointInputs&,
std::span<const double> rightHandSide, PointResult&, std::span<double>
contracted)`. The default refuses with `kRefusedUnsupportedCapability`;
`kRefusedThirdDerivativeCoverage` (value 7) is reserved for a future tier that
exists but does not span the request. The output layout and a new
`kThirdDerivativeCapacity` are settled with the bladawiec consumer (Q-446) and
the first implementation; do not reuse the second tier's capacity 16 and do not
add an unused tensor struct before the tier exists.

## The first tier (accepted)

LDA first: Slater exchange and VWN5 correlation, two density components,
`SlaterExchangeThirdDerivatives` and `Vwn5CorrelationThirdDerivatives`. No
sigma/tau expression swell, no zero-gradient singular structure. The LDA tier
validates the cache, the contract and the acceptance suite before any GGA.

## Acceptance

1. **Uniform-gas limit.** The third derivatives of a GGA or meta-GGA reduce to
   the analytic LDA third derivatives as the gradient and kinetic-density
   inhomogeneity vanish. For the LDA first tier this is exact by construction;
   it becomes a real test for the GGA/meta-GGA prototypes.
2. **Coordinate scaling.** The exchange homogeneity relation gives an exact
   residual (zero) for the contracted third-derivative components; the density
   and gradient powers must differentiate correctly.
3. **TDDFT finite-difference gate.** The third derivative contracted with a
   direction is the directional derivative of the second-derivative matrix.
   The stencil, step and reference precision are chosen from the second tier's
   measured behaviour; the gate compares against the already-verified second
   tier and a high-precision reference.

The tolerances are derived with the test, not copied from the consult's
placeholders (1e-5/1e-9).

## Order of work

1. Cache and invalidation (regeneration script), with cache-hit/miss tests.
2. Generator extension on the canonical path (after the Q-447 Legacy
   consolidation), dry-run on the LDA kernels.
3. Contract wiring: the concrete capacity/layout agreed with the consumer; the
   registry stubs; the default refusal.
4. LDA tier: Slater and VWN5; the three acceptance tests.
5. Prototype one GGA and `tpss_x` before funding the wider tier; measure
   expansion time, generated size and corner behaviour.

## Risks

Expression swell and compile memory for GGA/meta-GGA; non-removable corner
singularities in the third derivative of enhancement factors; the FD-on-second-
tier alternative if the generated tier's maintenance cost outweighs its use.
The Legacy consolidation must land before this arc so there is one generator
path to extend.
