#pragma once

/// \file
/// Properties-internal support for the F1 exchange-correlation certificate:
/// the S-metric projector-path radii, the per-point excgrid interval
/// accumulation, and the pointwise derivative/potential evaluation envelopes
/// used by the Hessian construction bound.
///
/// Nothing here includes scf/src/internal or copies excgrid's private
/// remainder implementation: the per-point calls are the public excgrid
/// interval API linked through qcx-grid.

#include "qcx/error.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <excgrid/kernel.hpp>
#include <excgrid/xc_remainder.hpp>
#include <limits>
#include <string_view>

namespace qcx::properties::internal {

/// The runtime excgrid interval tier this certificate binds to.
inline constexpr std::string_view kF1IntervalTierVersion = "excgrid-interval-tier-3";

/// The binary64 unit roundoff, 2^-53.
inline constexpr double kF1UnitRoundoff = 1.0 / 9007199254740992.0;

/// The standard Higham rounding constant gamma_k = k u / (1 - k u).
/// \param terms Number of rounding terms.
/// \returns gamma_k, or +infinity when k u >= 1/2.
/// \ingroup qcx-properties
[[nodiscard]] inline double F1GammaRounding(std::size_t terms) noexcept {
    if (terms == 0)
    {
        return 0.0;
    }

    const double k = static_cast<double>(terms);

    if (!std::isfinite(k))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double product = k * kF1UnitRoundoff;

    if (!std::isfinite(product))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double x =
        std::nextafter(product == 0.0 ? 0.0 : product, std::numeric_limits<double>::infinity());

    if (!(x < 0.5))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double denominator = std::nextafter(1.0 - x, -std::numeric_limits<double>::infinity());

    if (!(denominator > 0.0))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double quotient = x / denominator;

    if (!std::isfinite(quotient))
    {
        return std::numeric_limits<double>::infinity();
    }

    return std::nextafter(quotient, std::numeric_limits<double>::infinity());
}

/// Outward rounding of a finite nonnegative scalar: nextafter toward +inf.
/// \param value The value to round upward.
/// \returns The upward-rounded value; non-finite and negative inputs are returned unchanged.
[[nodiscard]] double F1Up(double value) noexcept;

/// Outward nonnegative addition.
/// \param left First nonnegative operand.
/// \param right Second nonnegative operand.
/// \returns An upper bound on left + right.
[[nodiscard]] double F1UpAdd(double left, double right) noexcept;

/// Outward nonnegative product.
/// \param left First nonnegative operand.
/// \param right Second nonnegative operand.
/// \returns An upper bound on left * right.
[[nodiscard]] double F1UpMul(double left, double right) noexcept;

/// Outward square root.
/// \param value Nonnegative operand.
/// \returns An upper bound on sqrt(value).
[[nodiscard]] double F1UpSqrt(double value) noexcept;

/// The outward chord-to-geodesic scale for one projector-path radius.
/// Public aggregate: internal helper.
struct F1GeodesicScale {
    double sChordUpper = 0.0; ///< Chord radius s_ch upper bound, strictly below 1.
    double geodesicLengthUpper = 0.0; ///< L <= asin(sChordUpper), outward upper bound.
};

/// Builds the outward geodesic scale L <= asin(sChordUpper) for a chord
/// radius upper bound. The representation requires sChordUpper < 1.
/// \param sChordUpper Chord radius s_ch = ||P - P_0||_F / sqrt(2) upper bound.
/// \returns The scale, or the named refusal properties.f1-xc-curvature-radius-unverified
/// when sChordUpper is negative, non-finite or at least one.
[[nodiscard]] qcx::Result<F1GeodesicScale> MakeF1GeodesicScale(double sChordUpper);

/// Whether a functional name belongs to the first closed-shell F1 slice:
/// "hf" plus the nine excgrid interval-supported LDA/PBE-family names.
/// \param functional The requested functional name.
/// \returns True for a served name.
/// \ingroup qcx-properties
[[nodiscard]] bool IsSupportedF1Functional(std::string_view functional) noexcept;

/// The per-point density, gradient and projector-path radius data for one
/// grid point. All radii are in the S-metric (S^-1/2 transformed) norm and
/// use the geodesic length L <= asin(sChordUpper) consistently.
/// Public aggregate: internal helper.
struct F1PointRadii {
    double rho = 0.0; ///< Total electron density, spin summed.
    double sigma = 0.0; ///< |grad rho|^2, spin summed.
    double a = 0.0; ///< |delta rho| bound, 2 sqrt(2) L ||S^-1/2 phi||^2.
    double b = 0.0; ///< ||delta grad rho|| bound, 4 sqrt(2) L ||psi|| ||grad psi||_F.
    double gradNorm = 0.0; ///< |grad rho| = sqrt(sigma).
    double y1Rho = 0.0; ///< First-order density radius y1 (equals a).
    double y1Grad = 0.0; ///< First-order gradient radius y1 (equals b).
    double y2Rho = 0.0; ///< Second-order density radius, 2 sqrt(2) L^2 ||psi||^2.
    double y2Grad = 0.0; ///< Second-order gradient radius, 4 sqrt(2) L^2 ||psi|| ||grad psi||_F.
    double sourcePsiNormUpper =
        -1.0; ///< Outward ||psi||_2 from MakeF1PointRadii; negative if absent.
    double sourceGradPsiNormUpper = -1.0; ///< Outward ||grad psi||_F from MakeF1PointRadii.
};

/// The AO-basis point quantities from which the radius envelope and the
/// derivative/potential error envelopes are formed.
/// Public aggregate: internal helper.
struct F1PointErrorTerms {
    double aoValueNorm2 = 0.0; ///< ||phi||_2^2 in the AO basis.
    double aoGradientNormF = 0.0; ///< ||grad phi||_F in the AO basis.
    double occupiedValueNorm = 0.0; ///< sqrt(sum_occ phi_k^2), orthonormal orbitals.
    double virtualValueNorm = 0.0; ///< sqrt(sum_virt phi_k^2), orthonormal orbitals.
    double orbitalDerivativeNormF2 = 0.0; ///< sum_{ia} ||grad(phi_i phi_a)||_2^2.
};

/// The per-point accumulators of one XC interval pass.
/// Public aggregate: internal helper.
struct F1XcSums {
    double c3Numerator = 0.0; ///< sum |w| max(-lower, upper).
    double c2Numerator = 0.0; ///< sum |w| c2.
    double pointEnergyEvaluationUpper = 0.0; ///< sum |w| point energy-density error.
    double derivativeErrorUpper = 0.0; ///< Pointwise XC Hessian derivative-interval envelope.
    double derivativeMagnitudeUpper = 0.0; ///< Sum of absolute pointwise Hessian term norms.
    double potentialErrorAoUpper = 0.0; ///< Pointwise XC potential AO Frobenius envelope.
    double potentialMagnitudeAoUpper = 0.0; ///< Sum of absolute pointwise potential norms.
    double energyMagnitudeSum = 0.0; ///< sum |w| max(|e_lo|, |e_hi|), for summation rounding.
    double absoluteWeightSum = 0.0; ///< sum |w|.
    std::size_t pathJetPoints = 0; ///< Route 3 points.
    std::size_t fallbackPoints = 0; ///< Certified route 1 points.
    std::size_t refusedPoints = 0; ///< Route 2 points.
    std::size_t livePoints = 0; ///< Pattern points seen (weight != 0).
    std::size_t negativeWeightPoints = 0; ///< Points with weight < 0.
};

/// Builds the per-point total density, gradient and S-metric radii.
///
/// \p spinSummedDensity is the AO spin-summed density D = 2 C_occ C_occ^T.
/// The total density is phi^T D phi; the total gradient is
/// 2 (grad phi)^T D phi. \p inverseSqrtOverlap is the full X = S^-1/2.
/// \param phi AO values at the point, length n.
/// \param gradPhi AO gradients, 3 x n, row = Cartesian axis.
/// \param inverseSqrtOverlap X = S^-1/2, n x n.
/// \param spinSummedDensity AO spin-summed density D, n x n.
/// \param scale The geodesic scale L <= asin(sChordUpper).
/// \returns The point data and geodesic radii.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] F1PointRadii MakeF1PointRadii(const Eigen::VectorXd& phi,
                                            const Eigen::Matrix<double, 3, Eigen::Dynamic>& gradPhi,
                                            const Eigen::MatrixXd& inverseSqrtOverlap,
                                            const Eigen::MatrixXd& spinSummedDensity,
                                            const F1GeodesicScale& scale);

/// Builds the orthonormal-orbital and AO norms used by the derivative and
/// potential error envelopes at one point.
/// \param phi AO values at the point, length n.
/// \param gradPhi AO gradients, 3 x n.
/// \param inverseSqrtOverlap X = S^-1/2, n x n.
/// \param fullBasisOrth The full orthonormal orbital coefficient matrix.
/// \param occupied Number of occupied orbitals (leading columns).
/// \returns The point error terms.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] F1PointErrorTerms MakeF1PointErrorTerms(
    const Eigen::VectorXd& phi,
    const Eigen::Matrix<double, 3, Eigen::Dynamic>& gradPhi,
    const Eigen::MatrixXd& inverseSqrtOverlap,
    const Eigen::MatrixXd& fullBasisOrth,
    std::size_t occupied);

/// Whether the point's S-metric radius envelope is finite, non-negative and
/// internally consistent with the geodesic scale it was built for.
/// \param point The point radii.
/// \param scale The geodesic scale.
/// \returns True when every radius is finite and non-negative and the
/// first-order radii are the ones the S-metric formula defines.
[[nodiscard]] bool F1RadiusEnvelopeCertified(const F1PointRadii& point,
                                             const F1GeodesicScale& scale) noexcept;

/// Accumulates one grid point through the public excgrid interval API.
///
/// The point is checked for a finite positive density, its point-evaluation
/// interval is required to be finite, the raw point evaluation is compared
/// with the energy-density interval, and the remainder bound is required to
/// take path-jet route 3 or certified fallback route 1 under the path-jet
/// method. Route 2 and any other route, a non-finite enclosure, or a malformed
/// direction are named refusals. When \p errorTerms is non-null, the
/// derivative and potential evaluation envelopes are accumulated from the
/// point-evaluation derivative intervals as well.
/// \param functionalName The excgrid functional name.
/// \param functional The resolved functional kernel.
/// \param weight The grid point weight.
/// \param point The point density/gradient/radii.
/// \param scale The chord/geodesic scale (RemainderDirection::radius is L).
/// \param remainderOptions The excgrid remainder options (path-jet, topOrder 6).
/// \param errorTerms Null, or the point norms for the build-error envelopes.
/// \param sums The accumulators, updated in place.
/// \returns Success, or a named refusal carrying the F1 refusal id.
qcx::Result<void> AccumulateF1XcPoint(std::string_view functionalName,
                                      const excgrid::XcFunctional& functional,
                                      double weight,
                                      const F1PointRadii& point,
                                      const F1GeodesicScale& scale,
                                      const excgrid::RemainderBoundOptions& remainderOptions,
                                      const F1PointErrorTerms* errorTerms,
                                      F1XcSums& sums);

/// Accumulates the pointwise derivative and potential evaluation envelopes
/// for the Hessian construction bound without running the remainder bound.
/// \param functionalName The excgrid functional name.
/// \param weight The grid point weight.
/// \param point The point density/gradient/radii (the radius fields are not
///        used by this envelope, only the density and gradient norm).
/// \param errorTerms The point norms.
/// \param sums The accumulators, updated in place.
/// \returns Success, or a named refusal for a non-finite or zero-density point.
qcx::Result<void> AccumulateF1XcBuildEnvelopePoint(std::string_view functionalName,
                                                   double weight,
                                                   const F1PointRadii& point,
                                                   const F1PointErrorTerms& errorTerms,
                                                   F1XcSums& sums);

} // namespace qcx::properties::internal
