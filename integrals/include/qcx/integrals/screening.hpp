#pragma once

/// \file
/// Schwarz screening: the
/// per-shell-pair bounds Q_ab = sqrt of the largest diagonal element of the
/// (ab|ab) block. |(ab|cd)| <= Q_ab * Q_cd for every function quadruple.
///
/// The engine performs no screening internally - the caller (the dense
/// driver today, the direct Fock builders) supplies screened
/// quartet lists built from these bounds.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/molecule/molecule.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace qcx::integrals {

/// The Schwarz sweep's pair-data chunk cap: the byte mass of contracted pair
/// data (the E tables, the transforms and the weights BuildContractedPairTransform
/// commits) the sweep materializes per chunk, 24 B x the Hermite tables'
/// shape per primitive pair. The sweep needs the diagonal (ab|ab) block of
/// each canonical pair and nothing else, and a diagonal block's bra and ket
/// pair are the SAME pair, so the sweep is chunkable by pair at no
/// algorithmic cost: the pair store is built and dropped one chunk at a
/// time instead of whole (the 4,974-function C42H86/def2-QZVP point's whole
/// store is 9.95 GiB, which no path can afford as a screening pre-pass).
/// 512 MiB is the repo's standard batch cap
/// (EriBatchOptions::maxBatchBytes), so the sweep chunks at the same
/// granularity every other batched allocation uses.
/// \ingroup qcx-integrals
inline constexpr std::size_t kSchwarzChunkBytes = 512 * 1024 * 1024;

/// Computes the Schwarz bound of every canonical pair, in
/// ShellPairList::pairs order.
///
/// The diagonal (ab|ab) quartets are evaluated through the fp64 batch
/// pipeline, chunked over the pair list: the bra and ket pair of a diagonal
/// quartet are the same pair, so each chunk keeps only its own pairs'
/// contracted data resident (the geometry-only skeleton, sizeof(MdPairData)
/// per canonical pair, plus the chunk's pair data). A pair list whose whole
/// payload fits \p chunkBytes runs in ONE chunk and produces byte-for-byte
/// the values of the pre-chunking single-pass form.
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \param chunkBytes The pair-data chunk cap (kSchwarzChunkBytes by
/// default); 0 disables chunking - one chunk covering the whole pair list,
/// the pre-chunking form (the bit-identity reference of the chunked path).
/// \returns Q_ab per canonical pair, or an Error (a chunk's diagonal
/// quartets are evaluated through the fp64 batch pipeline).
/// \ingroup qcx-integrals
qcx::Result<std::vector<double>> ComputeSchwarzBounds(const qcx::molecule::Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basisSet,
                                                      std::size_t chunkBytes = kSchwarzChunkBytes);

/// Computes the majorant kernel Schwarz diagonal bound Q_ab^K of every
/// canonical pair, in ShellPairList::pairs order: the product Q_ab^K Q_cd^K
/// bounds |(mu nu | sigma lam)_K| for every quartet. The bound is evaluated
/// through the majorant M/r, not the combined operator itself. The kernel is
/// admitted by the value-engine contract (single Coulomb and/or single erf
/// term inside the cone A >= 0, A + B >= 0; any other kernel refuses with
/// [integrals.kernel-kind-unserved]). A pure Coulomb kernel gives the same
/// bounds as the kernel-free overload. A combined kernel
/// K = A/r + B erf(w r)/r is bounded through the majorant M/r with
/// M = max(A, A + B): the Fourier multiplier of K is at most M times that
/// of 1/r, so (f|K|f) <= M (f|1/r|f) for every real density f (a pointwise
/// kernel inequality is not sufficient when f changes sign). The diagonal
/// bounds are inflated by 1 + 1e-10, a practical rounding cover rather than
/// a derived ulp count; the kernel-free bounds are unchanged.
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \param kernel The two-electron kernel whose diagonal defines the bound.
/// \param chunkBytes The pair-data chunk cap (kSchwarzChunkBytes by
/// default); 0 disables chunking.
/// \returns Q_ab^K per canonical pair, or an Error.
/// \ingroup qcx-integrals
qcx::Result<std::vector<double>> ComputeSchwarzBounds(const qcx::molecule::Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basisSet,
                                                      const TwoElectronKernel& kernel,
                                                      std::size_t chunkBytes = kSchwarzChunkBytes);

/// One block element's derivative-aware screening data, for the one-electron
/// blocks: the largest magnitude the element carries across the pair's
/// overlap, kinetic and nuclear-attraction blocks, and the largest magnitude
/// its derivative carries with respect to the pair's OWN centre coordinates
/// (the bra atom's three axes, then the ket atom's three - three only when
/// both shells sit on one atom).
///
/// Both are maxima, so neither is under the quantity it bounds. That is the
/// point of the element granularity: a rule that drops on the value alone
/// silently drops an element whose value vanishes at a symmetry or nodal
/// geometry while its gradient does not - absent from the energy, fully
/// present in the gradient, and invisible to every screen written for the
/// energy.
/// \ingroup qcx-integrals
struct DerivativeAwareBound {
    double value = 0.0; ///< Largest |S|, |T| or |V| the element carries.
    double derivative = 0.0; ///< Largest |dS/dX|, |dT/dX| or |dV/dX| it carries.
};

/// One canonical pair's bound, one entry per element of its (nFuncsA x nFuncsB)
/// block in block order - the order the one-electron builders write.
/// \ingroup qcx-integrals
struct PairDerivativeBounds {
    std::size_t nFuncs = 0; ///< Elements of the pair's block.
    std::vector<DerivativeAwareBound> elements; ///< nFuncs entries, block order.
};

/// One retained contribution: a block element of a canonical pair.
/// \ingroup qcx-integrals
struct ScreenedElement {
    std::size_t pair = 0; ///< Index into ShellPairList::pairs.
    std::size_t element = 0; ///< Index into the pair's block.
};

/// Computes the derivative-aware bound of every canonical pair, in
/// ShellPairList::pairs order.
///
/// The pass is chunked over the pair list exactly as the Schwarz sweep is
/// (the same kSchwarzChunkBytes cap and the same single-chunk byte-identity
/// when the payload fits): each chunk's contracted pair data is built, used
/// for that chunk's pairs and released, so the sweep never materializes the
/// whole store. Each pair costs one block build and one derivative build per
/// operator - the pair-level pass, whose cost is O(nPairs); it is the
/// companion of a quartet-level product bound, which is what screens the
/// O(n^2) pair blocks' O(n^2) quartets.
/// \param molecule Molecule providing the atom coordinates (Bohr) and the
/// nuclear charges.
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \param chunkBytes The pair-data chunk cap (kSchwarzChunkBytes by default);
/// 0 disables chunking.
/// \returns The bound per canonical pair, or an Error (kUnimplemented for a
/// shell beyond kMaxEngineL; the block builders' errors otherwise).
/// \ingroup qcx-integrals
qcx::Result<std::vector<PairDerivativeBounds>> ComputeDerivativeAwareBounds(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t chunkBytes = kSchwarzChunkBytes);

/// The derivative-aware retention rule: an element survives when EITHER bound
/// is above the threshold. The threshold is the caller's - the gradient path
/// reuses the energy path's Schwarz threshold rather than deriving its own.
/// \param bound The element's bound (ComputeDerivativeAwareBounds).
/// \param threshold The caller's threshold.
/// \returns True when the element contributes to the gradient.
/// \ingroup qcx-integrals
inline bool SurvivesDerivativeScreen(const DerivativeAwareBound& bound, double threshold) noexcept {
    return bound.value > threshold || bound.derivative > threshold;
}

/// The screened set: the contributions SurvivesDerivativeScreen retains, in
/// pair then element order - the list a gradient caller iterates instead of
/// the whole pair list.
/// \param bounds The bounds (ComputeDerivativeAwareBounds).
/// \param threshold The caller's threshold.
/// \returns The retained contributions.
/// \ingroup qcx-integrals
inline std::vector<ScreenedElement> RetainedElements(std::span<const PairDerivativeBounds> bounds,
                                                     double threshold) {
    std::vector<ScreenedElement> retained;

    for (std::size_t pair = 0; pair < bounds.size(); ++pair)
    {
        for (std::size_t element = 0; element < bounds[pair].elements.size(); ++element)
        {
            if (SurvivesDerivativeScreen(bounds[pair].elements[element], threshold))
            {
                retained.push_back(ScreenedElement{pair, element});
            }
        }
    }

    return retained;
}

/// One canonical pair's bound for the two-electron screen: the largest
/// magnitude the pair's own blocks carry, and the largest magnitude the
/// bound's own derivative carries with respect to the pair's own centre
/// coordinates.
///
/// The pair pass that produces these is the two-electron companion of
/// ComputeDerivativeAwareBounds, and the quantities are the two-electron
/// ones - the one-electron pair bounds are a different pair of numbers and
/// do not bound a quartet's blocks.
/// \ingroup qcx-integrals
struct TwoElectronPairBound {
    /// The pair's Schwarz bound: the square root of its largest diagonal
    /// element.
    double value = 0.0;
    double derivative = 0.0; ///< Largest |d(value)/dX| over the pair's centre coordinates.
    /// Largest |d2(value)/dX dY| over the pair's centre-coordinate pairs -
    /// the bound's own curvature. Zero for a pair whose bound does not move
    /// with its own centre (both shells on one atom). A bound lifted from a
    /// warm start carries infinity here: the carried structure holds no
    /// curvature column.
    double curvature = 0.0;

    /// All fields are infinite for a pair with no evaluable diagonal block
    /// (ComputeTwoElectronPairBounds), which is a pair the screen keeps.
    /// \returns True when the pair carries a bound.
    bool hasBound() const noexcept {
        return std::isfinite(value) && std::isfinite(derivative);
    }

    /// \returns True when the pair carries all three finite columns.
    bool hasCurvature() const noexcept {
        return hasBound() && std::isfinite(curvature);
    }
};

/// One canonical pair's Coulomb-norm envelopes of its density and its
/// nuclear-coordinate derivatives, the per-pair data of the rigorous
/// range-separated derivative screen.
///
/// These are norms of the differentiated pair densities themselves, not
/// derivatives of the pair's self-Schwarz bound:
/// `valueNorm = max sqrt(<f_p, C f_p>)`,
/// `firstNorm = max_X sqrt(<f_{p,X}, C f_{p,X}>)` and
/// `secondNorm = max_{X,Y} sqrt(<f_{p,XY}, C f_{p,XY}>)`, with `C = 1/r`.
/// A column whose Hermite extent exceeds the generated table is infinity, the
/// conservative keep. The pair-density norms are kernel-independent; the
/// operator majorant enters the quartet bound (KernelQuartetDerivativeProduct).
/// \ingroup qcx-integrals
struct PairDensityNormBounds {
    double valueNorm = 0.0; ///< V_p, max sqrt(<f_p, C f_p>).
    double firstNorm = 0.0; ///< D_p, max_X sqrt(<f_{p,X}, C f_{p,X}>).
    double secondNorm = 0.0; ///< H_p, max_XY sqrt(<f_{p,XY}, C f_{p,XY}>).

    /// \returns True when the value norm is finite.
    bool hasValue() const noexcept {
        return std::isfinite(valueNorm);
    }

    /// \returns True when value and first norms are finite.
    bool hasFirst() const noexcept {
        return hasValue() && std::isfinite(firstNorm);
    }

    /// \returns True when all three columns are finite.
    bool hasSecond() const noexcept {
        return hasFirst() && std::isfinite(secondNorm);
    }
};

/// Computes the pair-density Coulomb-norm envelopes of every canonical pair,
/// in ShellPairList::pairs order, with the value and first-derivative columns.
/// The second-derivative column is left at infinity; call
/// ComputePairDensityNormBoundsWithSecondDerivative to evaluate it.
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL.
/// \returns One envelope per canonical pair, or an Error.
/// \ingroup qcx-integrals
qcx::Result<std::vector<PairDensityNormBounds>> ComputePairDensityNormBounds(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet);

/// Computes the pair-density Coulomb-norm envelopes including the
/// second-derivative column (the Hessian screen's H_p).
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL.
/// \returns One envelope per canonical pair, or an Error.
/// \ingroup qcx-integrals
qcx::Result<std::vector<PairDensityNormBounds>> ComputePairDensityNormBoundsWithSecondDerivative(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet);

/// One quartet's rigorous derivative bounds for a served Coulomb-plus-erf
/// kernel with positive-operator majorant `M = max(A, A + B)`.
/// \ingroup qcx-integrals
struct KernelQuartetDerivativeBounds {
    double value = 0.0; ///< Largest |(ab|K|cd)| magnitude bound.
    double first = 0.0; ///< Largest |d(ab|K|cd)/dX| magnitude bound.
    double second = 0.0; ///< Largest |d2(ab|K|cd)/dX dY| magnitude bound.
};

/// The quartet-level Cauchy-Schwarz product of two pair-density norm
/// envelopes for the kernel majorant `M = max(A, A + B)`:
/// `value = M V_p V_q`,
/// `first = M (D_p V_q + V_p D_q)`,
/// `second = M (H_p V_q + 2 D_p D_q + V_p H_q)`.
/// A column missing from either pair makes that column infinity; a missing
/// value column makes all three infinity. The majorant is applied once.
/// \param bra The bra pair's envelope.
/// \param ket The ket pair's envelope.
/// \param majorant The kernel positive-operator majorant coefficient M.
/// \returns The quartet's kernel-weighted derivative bound.
/// \ingroup qcx-integrals
inline KernelQuartetDerivativeBounds KernelQuartetDerivativeProduct(
    const PairDensityNormBounds& bra, const PairDensityNormBounds& ket, double majorant) noexcept {
    const auto infinity = std::numeric_limits<double>::infinity();

    if (!bra.hasValue() || !ket.hasValue() || !std::isfinite(majorant))
    {
        return KernelQuartetDerivativeBounds{infinity, infinity, infinity};
    }

    const KernelQuartetDerivativeBounds bound{
        majorant * bra.valueNorm * ket.valueNorm,
        bra.hasFirst() && ket.hasFirst()
            ? majorant * (bra.firstNorm * ket.valueNorm + bra.valueNorm * ket.firstNorm)
            : infinity,
        bra.hasSecond() && ket.hasSecond()
            ? majorant * (bra.secondNorm * ket.valueNorm + 2.0 * bra.firstNorm * ket.firstNorm +
                          bra.valueNorm * ket.secondNorm)
            : infinity};
    return bound;
}

/// One scalar threshold per physical dimension for the range-separated
/// derivative screen. The legacy pure-Coulomb screen keeps its scalar
/// threshold unchanged.
/// \ingroup qcx-integrals
struct DerivativeScreenThresholds {
    double valueHartree = 0.0; ///< Value bound threshold, Hartree.
    double gradientHartreePerBohr = 0.0; ///< First-derivative threshold, Hartree/Bohr.
    double hessianHartreePerBohr2 = 0.0; ///< Second-derivative threshold, Hartree/Bohr^2.
};

/// The default per-order threshold schedule mapped from an accuracy preset:
/// the energy Schwarz threshold with the neighbour-list slack margin in all
/// three fields, the initial schedule calibrated against the unscreened
/// derivative result and the 1e-7 acceptance gate.
/// \param accuracy The accuracy preset.
/// \returns The three per-order thresholds.
/// \ingroup qcx-integrals
DerivativeScreenThresholds DerivativeScreenThresholdsForPreset(AccuracyPreset accuracy) noexcept;

/// First-order retention of the rigorous kernel derivative screen: a quartet
/// survives when its value bound or its first-derivative bound exceeds the
/// respective threshold.
/// \param bound The quartet's kernel-weighted bounds.
/// \param thresholds The per-order thresholds.
/// \returns True when the quartet is retained.
/// \ingroup qcx-integrals
inline bool SurvivesKernelQuartetDerivativeScreen(
    const KernelQuartetDerivativeBounds& bound,
    const DerivativeScreenThresholds& thresholds) noexcept {
    return bound.value > thresholds.valueHartree || bound.first > thresholds.gradientHartreePerBohr;
}

/// Second-order retention of the rigorous kernel derivative screen: a
/// quartet survives when any of its value, first or second bounds exceeds the
/// respective threshold.
/// \param bound The quartet's kernel-weighted bounds.
/// \param thresholds The per-order thresholds.
/// \returns True when the quartet is retained.
/// \ingroup qcx-integrals
inline bool SurvivesKernelQuartetSecondDerivativeScreen(
    const KernelQuartetDerivativeBounds& bound,
    const DerivativeScreenThresholds& thresholds) noexcept {
    return bound.value > thresholds.valueHartree ||
           bound.first > thresholds.gradientHartreePerBohr ||
           bound.second > thresholds.hessianHartreePerBohr2;
}

/// Computes the two-electron pair bound of every canonical pair, in
/// ShellPairList::pairs order - the pair numbers QuartetDerivativeProduct
/// multiplies.
///
/// One diagonal (ab|ab) quartet per pair, whose diagonal elements give the
/// value: the same numbers the Schwarz sweep reads, so the two agree by
/// construction. The derivative is the bound's OWN derivative with respect to
/// the pair's centre coordinates (the bra atom's three axes, then the ket
/// atom's - three only when both shells sit on one atom), and it is read off
/// the same diagonal elements: Q_ab = sqrt(m) with m the largest diagonal
/// element, so |dQ_ab/dX| is |dm/dX| / (2 sqrt(m)) and |dm/dX| is at most the
/// largest |dq/dX| over the elements m maximizes. The curvature is the bound's
/// own second derivative over the same coordinates, by the quotient rule on
/// Q_ab = sqrt(m): |d2Q_ab/dX dY| is at most |d2m/dX dY| / (2 sqrt(m)) plus
/// (dQ_ab/dX)(dQ_ab/dY) / Q_ab, with |d2m/dX dY| the largest |d2q/dX dY| over
/// the diagonal elements.
///
/// The distinction is the whole point of the pair. Bounding the derivative by
/// the value instead gives zero derivative wherever the value vanishes - and a
/// pair whose bound passes through zero at a symmetric geometry is exactly the
/// one whose quartet contributions do not.
///
/// The tier holds no pair store - it builds one quartet's tables per pair and
/// releases them - so this pass is not chunked the way the Schwarz and
/// one-electron sweeps are, and takes no chunk cap.
///
/// The analytic derivative needs the kernel table to reach Hermite order
/// 2 (l_i + l_j) + 2, and the table covers 2 kMaxShellL; past that the
/// derivative is measured instead: one central difference of the bound along
/// the pair's separation, which bounds every centre-axis derivative of the
/// bound because the bound depends on the pair's geometry through that
/// separation alone. The analytic curvature needs Hermite order
/// 2 (l_i + l_j) + 4; past that it is measured by the second central
/// difference of the same bound along the same separation, and the derivative
/// arm's measured difference is read on the same two displaced evaluations.
///
/// A pair whose shells add past kMaxShellL has a diagonal block reaching
/// Hermite order 2 (l_i + l_j), past the table, so this build produces none of
/// the three columns: all are infinite for such a pair, and every quartet that
/// touches it survives the screen. Fitting bases are where such pairs appear -
/// an f and a g shell on one centre is one pair of an unusable block apiece -
/// and a quartet that is kept costs work, while one that is dropped on a
/// number nothing derives costs the gradient.
/// The first-order entry computes the value and derivative columns only; the
/// curvature column is left at infinity (hasCurvature() false), so first-order
/// callers pay the value-and-derivative cost alone. Call
/// ComputeTwoElectronPairBoundsWithCurvature for the curvature column.
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \returns The bound per canonical pair (curvature infinite), or an Error
/// (kUnimplemented for a shell beyond kMaxEngineL; the tier's errors
/// otherwise).
/// \ingroup qcx-integrals
qcx::Result<std::vector<TwoElectronPairBound>> ComputeTwoElectronPairBounds(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet);

/// Computes the pair bounds including the curvature column.
///
/// The same walk as ComputeTwoElectronPairBounds with the second-derivative
/// column added: a caller that screens at second order (the second-derivative
/// quartet screen) needs all three columns, and only it pays for the curvature
/// build. The curvature of a pair whose shells sit on one atom is zero
/// exactly; past the Hermite tier it is measured with the same two displaced
/// evaluations the measured derivative arm already makes.
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \returns The bound per canonical pair with its curvature column, or an
/// Error as ComputeTwoElectronPairBounds returns it.
/// \ingroup qcx-integrals
qcx::Result<std::vector<TwoElectronPairBound>> ComputeTwoElectronPairBoundsWithCurvature(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet);

/// One quartet's bound for the two-electron screen - the product companion of
/// TwoElectronPairBound one level up.
/// \ingroup qcx-integrals
struct QuartetDerivativeBound {
    double value = 0.0; ///< Largest |(ab|cd)| magnitude the quartet carries.
    double derivative = 0.0; ///< Largest |d(ab|cd)/dX| magnitude it carries.
    double curvature = 0.0; ///< Largest |d2(ab|cd)/dX dY| magnitude it carries.
};

/// The quartet-level product bound of two pair bounds.
///
/// A quartet's derivative splits into a bra-pair-differentiated term and a
/// ket-pair-differentiated term, each a bilinear form in its own pair's
/// differentiated data against the other pair's plain data, so the product
/// rule below reads one derivative from each pair. The same product rule one
/// order higher gives the curvature: the second derivative of the product of
/// the two bounds carries each pair's own curvature and the cross term of
/// their first derivatives.
///
/// The value half is the trivially conservative Schwarz product - two maxima,
/// so never under the quartet's value. The derivative half is the product of
/// the two bounds' own derivatives, which is the derivative of the bound; it
/// is an estimate and not a ceiling (a pair whose bound is stationary, as one
/// whose shells sit on a single atom is, contributes nothing to it while the
/// quartet's own derivative need not vanish). The curvature half is the second
/// derivative of the bound and carries the same caveat. The columns are read
/// against the same threshold and a quartet survives on the largest, so each
/// arm only ever keeps quartets a value-only Schwarz screen would drop, and
/// the screen keeps every quartet a value-only Schwarz screen keeps.
///
/// A pair with no bound (TwoElectronPairBound::hasBound) makes the product
/// unbounded at all three columns, which keeps every quartet that touches it;
/// a pair whose curvature is unbounded does the same for the curvature column
/// alone.
/// \param bra The bra pair's bound.
/// \param ket The ket pair's bound.
/// \returns The quartet's bound.
/// \ingroup qcx-integrals
inline QuartetDerivativeBound QuartetDerivativeProduct(const TwoElectronPairBound& bra,
                                                       const TwoElectronPairBound& ket) noexcept {
    const auto infinity = std::numeric_limits<double>::infinity();

    // A pair with no bound keeps every quartet it touches, at every order: the
    // product of an unbounded term with a zero would be a NaN, which reads as
    // neither above nor below the threshold.
    if (!bra.hasBound() || !ket.hasBound())
    {
        return QuartetDerivativeBound{infinity, infinity, infinity};
    }

    const double curvature = bra.hasCurvature() && ket.hasCurvature()
                                 ? bra.curvature * ket.value +
                                       2.0 * bra.derivative * ket.derivative +
                                       bra.value * ket.curvature
                                 : infinity;
    return QuartetDerivativeBound{
        bra.value * ket.value, bra.derivative * ket.value + bra.value * ket.derivative, curvature};
}

/// The two-electron derivative screen's retention rule: a quartet survives
/// when either bound is above the threshold. The threshold is the caller's -
/// the gradient path reuses the energy path's Schwarz threshold rather than
/// deriving its own.
/// \param bound The quartet's bound (QuartetDerivativeProduct).
/// \param threshold The caller's threshold.
/// \returns True when the quartet contributes to the gradient.
/// \ingroup qcx-integrals
inline bool SurvivesQuartetDerivativeScreen(const QuartetDerivativeBound& bound,
                                            double threshold) noexcept {
    return bound.value > threshold || bound.derivative > threshold;
}

/// The two-electron second-derivative screen's retention rule: a quartet
/// survives when any of the three columns is above the threshold. The
/// threshold is the caller's, as in SurvivesQuartetDerivativeScreen.
/// \param bound The quartet's bound (QuartetDerivativeProduct).
/// \param threshold The caller's threshold.
/// \returns True when the quartet contributes to the second derivative.
/// \ingroup qcx-integrals
inline bool SurvivesQuartetSecondDerivativeScreen(const QuartetDerivativeBound& bound,
                                                  double threshold) noexcept {
    return bound.value > threshold || bound.derivative > threshold || bound.curvature > threshold;
}

/// One candidate quartet: two canonical pair indices, the bra pair first.
/// \ingroup qcx-integrals
struct ScreenedQuartet {
    std::size_t braPair = 0; ///< Index into the caller's pair bounds and pair list.
    std::size_t ketPair = 0; ///< Index into the caller's pair bounds and pair list.
};

/// The two-electron screen over a caller's candidate list: the quartets
/// SurvivesQuartetDerivativeScreen retains, in candidate order. The candidates
/// are the caller's - the screen is a filter and never enumerates the
/// O(n^4) quartet space itself, which is what keeps it affordable.
/// \param bounds The pair bounds (one per canonical pair).
/// \param candidates The quartets to test.
/// \param threshold The caller's threshold.
/// \returns The retained quartets.
/// \ingroup qcx-integrals
inline std::vector<ScreenedQuartet> RetainedQuartets(std::span<const TwoElectronPairBound> bounds,
                                                     std::span<const ScreenedQuartet> candidates,
                                                     double threshold) {
    std::vector<ScreenedQuartet> retained;
    retained.reserve(candidates.size());

    for (const ScreenedQuartet& candidate : candidates)
    {
        if (candidate.braPair >= bounds.size() || candidate.ketPair >= bounds.size())
        {
            continue;
        }

        const QuartetDerivativeBound bound =
            QuartetDerivativeProduct(bounds[candidate.braPair], bounds[candidate.ketPair]);

        if (SurvivesQuartetDerivativeScreen(bound, threshold))
        {
            retained.push_back(candidate);
        }
    }

    return retained;
}

/// A screening structure carried from one geometry to the next: one pair
/// value bound and one pair derivative bound per canonical pair, the largest
/// atom motion the caller will allow between the two geometries, and the
/// threshold the retainer reads (zero keeps the caller's preset threshold).
///
/// The two vectors are the BuildFockDerivativeWarmStart product - the raw
/// columns of ComputeTwoElectronPairBounds - so a caller that already holds a
/// screening structure holds exactly these numbers. The motion is the
/// caller's contract: LiftFockDerivativeWarmStart widens each value bound by
/// the motion it promises, and a motion the actual displacement exceeds makes
/// the lifted bound no bound at all.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct FockDerivativeWarmStart {
    std::vector<double> pairValues; ///< The pair value bounds, canonical pair order.
    std::vector<double> pairDerivatives; ///< The pair derivative bounds, same order.
    /// The largest displacement, in Bohr, the caller will move any atom
    /// between the geometry these bounds were built at and the one they are
    /// lifted to. Zero lifts exactly.
    double maxAtomMotionBohr = 0.0;
    /// The screen threshold the retainer reads. Zero (the default) keeps the
    /// caller's preset threshold; a positive value overrides it.
    double threshold = 0.0;
};

/// Builds a screening structure for a geometry: the pair bounds in canonical
/// pair order plus a threshold override (zero by default).
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \param threshold The screen threshold to carry; zero keeps the consumer's
/// preset threshold.
/// \returns The screening structure, or the pair-bound builder's error.
/// \ingroup qcx-integrals
inline qcx::Result<FockDerivativeWarmStart> BuildFockDerivativeWarmStart(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    double threshold = 0.0) {
    auto bounds = ComputeTwoElectronPairBounds(molecule, basisSet);

    if (!bounds.has_value())
    {
        return std::unexpected(bounds.error());
    }

    FockDerivativeWarmStart warmStart;
    warmStart.pairValues.reserve(bounds->size());
    warmStart.pairDerivatives.reserve(bounds->size());

    for (const TwoElectronPairBound& bound : *bounds)
    {
        warmStart.pairValues.push_back(bound.value);
        warmStart.pairDerivatives.push_back(bound.derivative);
    }

    warmStart.threshold = threshold;
    return warmStart;
}

/// Lifts a carried screening structure to a displaced geometry: each pair's
/// value bound grows by the motion the pair's own centre coordinates allow,
/// six axes times the pair's derivative bound, while the derivative bound is
/// carried unchanged.
///
/// The lift is first order in the motion: it is a bound only for a motion the
/// caller's maxAtomMotionBohr actually covers, and a pair whose carried
/// bounds are infinite (no evaluable diagonal block) stays unbounded. The
/// derivative arm is not widened - the structure holds no second-derivative
/// estimate to widen it with - so a caller relying on the derivative arm
/// alone accepts the same first-order contract. The curvature column is
/// infinite on every lifted bound: the carried structure holds no curvature,
/// and an unbounded curvature keeps the quartet rather than dropping it.
/// \param warmStart The carried screening structure.
/// \param pairCount The canonical pair count of the target geometry.
/// \returns One bound per canonical pair, or an Error (kInvalidArgument) when
/// the carried vectors do not carry one entry per pair or the motion and
/// threshold are not finite and non-negative.
/// \ingroup qcx-integrals
inline qcx::Result<std::vector<TwoElectronPairBound>> LiftFockDerivativeWarmStart(
    const FockDerivativeWarmStart& warmStart, std::size_t pairCount) {
    if (warmStart.pairValues.size() != pairCount || warmStart.pairDerivatives.size() != pairCount)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "the Fock derivative warm start holds " + std::to_string(warmStart.pairValues.size()) +
                " pair values and " + std::to_string(warmStart.pairDerivatives.size()) +
                " pair derivatives, not the " + std::to_string(pairCount) +
                " canonical pairs of this basis set"});
    }

    if (!std::isfinite(warmStart.maxAtomMotionBohr) || warmStart.maxAtomMotionBohr < 0.0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the Fock derivative warm start's atom motion is not a finite "
                       "non-negative displacement in Bohr"});
    }

    if (!std::isfinite(warmStart.threshold) || warmStart.threshold < 0.0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the Fock derivative warm start's threshold is not "
                                          "finite and non-negative"});
    }

    std::vector<TwoElectronPairBound> lifted(pairCount);

    for (std::size_t pair = 0; pair < pairCount; ++pair)
    {
        const double value = warmStart.pairValues[pair];
        const double derivative = warmStart.pairDerivatives[pair];

        if (!std::isfinite(value) || !std::isfinite(derivative))
        {
            lifted[pair] = TwoElectronPairBound{std::numeric_limits<double>::infinity(),
                                                std::numeric_limits<double>::infinity(),
                                                std::numeric_limits<double>::infinity()};
            continue;
        }

        lifted[pair].value = value + 6.0 * warmStart.maxAtomMotionBohr * std::abs(derivative);
        lifted[pair].derivative = std::abs(derivative);
        lifted[pair].curvature = std::numeric_limits<double>::infinity();
    }

    return lifted;
}

} // namespace qcx::integrals
