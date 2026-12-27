#include "internal/f1_xc_interval.hpp"

#include "qcx/properties/refusals.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

namespace qcx::properties::internal {

double F1Up(double value) noexcept {
    if (!std::isfinite(value))
    {
        return value;
    }

    if (value == 0.0)
    {
        return 0.0;
    }

    return std::nextafter(value, std::numeric_limits<double>::infinity());
}

double F1UpAdd(double left, double right) noexcept {
    return F1Up(left + right);
}

double F1UpMul(double left, double right) noexcept {
    const double product = left * right;

    if (product == 0.0 && left > 0.0 && right > 0.0)
    {
        return std::nextafter(0.0, std::numeric_limits<double>::infinity());
    }

    return F1Up(product);
}

double F1UpSqrt(double value) noexcept {
    return F1Up(std::sqrt(value));
}

qcx::Result<F1GeodesicScale> MakeF1GeodesicScale(double sChordUpper) {
    if (!std::isfinite(sChordUpper) || sChordUpper < 0.0 || !(sChordUpper < 1.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcCurvatureRadiusUnverified,
            "F1 XC interval: the chord radius sChordUpper must be finite and strictly below 1 "
            "to admit the geodesic bound L <= asin(sChordUpper)"));
    }

    F1GeodesicScale scale;
    scale.sChordUpper = F1Up(sChordUpper);

    if (!(scale.sChordUpper < 1.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcCurvatureRadiusUnverified,
            "F1 XC interval: the outward chord radius reached 1; the geodesic mapping is "
            "undefined"));
    }

    double length = scale.sChordUpper == 0.0 ? 0.0 : std::asin(scale.sChordUpper);

    if (scale.sChordUpper != 0.0)
    {
        for (int extra = 0; extra < 8; ++extra)
        {
            length = std::nextafter(length, std::numeric_limits<double>::infinity());
        }
    }

    scale.geodesicLengthUpper = length;

    if (!std::isfinite(scale.geodesicLengthUpper) || scale.geodesicLengthUpper < 0.0)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcCurvatureRadiusUnverified,
                        "F1 XC interval: the geodesic length upper bound is non-finite"));
    }

    return scale;
}

namespace {

constexpr double kSqrtTwo = 1.4142135623730950488016887242096980785696718753769;
constexpr double kFour = 4.0;

bool FiniteAndNonNegative(double value) noexcept {
    return std::isfinite(value) && value >= 0.0;
}

// The interval width is the only certified functional-derivative uncertainty
// available from the public point-evaluation API. The raw-double evaluation
// error, AO/input-point enclosure and action-propagation terms are missing and
// make the XC Hessian envelope fail closed (allTermsCertified = false).
double IntervalSlotError(const excgrid::numeric::Interval& interval) noexcept {
    return F1Up(interval.hi - interval.lo);
}

bool AllIntervalsFinite(const excgrid::XcEvaluationBounds& bounds) noexcept {
    return bounds.energyDensity.IsFinite() && bounds.vRho.IsFinite() && bounds.vSigma.IsFinite() &&
           bounds.fRhoRho.IsFinite() && bounds.fRhoSigma.IsFinite() &&
           bounds.fSigmaSigma.IsFinite();
}

qcx::Result<void> AccumulateErrorEnvelopes(double weight,
                                           const F1PointRadii& point,
                                           const F1PointErrorTerms& errorTerms,
                                           const excgrid::XcEvaluationBounds& bounds,
                                           F1XcSums& sums) {
    const double errRho = IntervalSlotError(bounds.vRho);
    const double errSigma = IntervalSlotError(bounds.vSigma);
    const double errRhoRho = IntervalSlotError(bounds.fRhoRho);
    const double errRhoSigma = IntervalSlotError(bounds.fRhoSigma);
    const double errSigmaSigma = IntervalSlotError(bounds.fSigmaSigma);

    if (!FiniteAndNonNegative(errRho) || !FiniteAndNonNegative(errSigma) ||
        !FiniteAndNonNegative(errRhoRho) || !FiniteAndNonNegative(errRhoSigma) ||
        !FiniteAndNonNegative(errSigmaSigma))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalBoxNonfinite,
                        "F1 XC interval: a derivative evaluation envelope is non-finite"));
    }

    // Partial derivative-interval block of the XC Hessian envelope. The
    // full chain-rule Hessian needs the certified kernel action (including
    // the sigma-curvature term) and the non-canonical potential/Fock blocks;
    // those terms and the AO/input-point enclosures are still missing, so
    // this block is recorded as an audit component and allTermsCertified
    // remains false. Only the density/gradient-derivative block is carried
    // here, with a_r = 4 u_r and b_r = 16 grad(rho_s) . g_r.
    const double aNorm = kFour * errorTerms.occupiedValueNorm * errorTerms.virtualValueNorm;
    const double gradientNormF = std::sqrt(std::max(0.0, errorTerms.orbitalDerivativeNormF2));
    const double bNorm = 8.0 * point.gradNorm * gradientNormF;
    const double derivativeError = errRhoRho * aNorm * aNorm + 2.0 * errRhoSigma * aNorm * bNorm +
                                   errSigmaSigma * bNorm * bNorm;
    const double derivativeMagnitude = bounds.fRhoRho.Magnitude() * aNorm * aNorm +
                                       2.0 * bounds.fRhoSigma.Magnitude() * aNorm * bNorm +
                                       bounds.fSigmaSigma.Magnitude() * bNorm * bNorm;

    if (!FiniteAndNonNegative(derivativeError) || !FiniteAndNonNegative(derivativeMagnitude))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalBoxNonfinite,
                        "F1 XC interval: the derivative-to-Hessian envelope is non-finite"));
    }

    const double absWeight = std::abs(weight);
    sums.derivativeErrorUpper += absWeight * derivativeError;
    sums.derivativeMagnitudeUpper += absWeight * derivativeMagnitude;

    // The restricted XC potential at the point is
    //   w [ f_r phi phi^T + 2 f_s ((grad rho . grad phi) phi^T + ...) ].
    const double phiNorm = std::sqrt(std::max(0.0, errorTerms.aoValueNorm2));
    const double potentialError = errRho * errorTerms.aoValueNorm2 + 4.0 * errSigma *
                                                                         point.gradNorm * phiNorm *
                                                                         errorTerms.aoGradientNormF;
    const double potentialMagnitude =
        bounds.vRho.Magnitude() * errorTerms.aoValueNorm2 +
        4.0 * bounds.vSigma.Magnitude() * point.gradNorm * phiNorm * errorTerms.aoGradientNormF;

    if (!FiniteAndNonNegative(potentialError) || !FiniteAndNonNegative(potentialMagnitude))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalBoxNonfinite,
                        "F1 XC interval: the potential evaluation envelope is non-finite"));
    }

    sums.potentialErrorAoUpper += absWeight * potentialError;
    sums.potentialMagnitudeAoUpper += absWeight * potentialMagnitude;
    return {};
}

} // namespace

bool IsSupportedF1Functional(std::string_view functional) noexcept {
    static constexpr std::array<std::string_view, 9> kSupported{
        "hf", "slater", "vwn5", "vwn3", "pw92", "svwn", "spw92", "pbe", "pbe_c"};

    return std::find(kSupported.begin(), kSupported.end(), functional) != kSupported.end();
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
F1PointRadii MakeF1PointRadii(const Eigen::VectorXd& phi,
                              const Eigen::Matrix<double, 3, Eigen::Dynamic>& gradPhi,
                              const Eigen::MatrixXd& inverseSqrtOverlap,
                              const Eigen::MatrixXd& spinSummedDensity,
                              const F1GeodesicScale& scale) {
    F1PointRadii out;

    // psi = S^-1/2 phi and grad psi = grad phi * (S^-1/2)^T. The full
    // S^-1/2 is used; no symmetry-reduced block is admissible.
    const Eigen::VectorXd psi = inverseSqrtOverlap * phi;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> gradPsi =
        gradPhi * inverseSqrtOverlap.transpose();

    // Total spin-summed density rho = phi^T D phi and its gradient
    // grad rho = 2 (grad phi)^T D phi.
    const Eigen::VectorXd dphi = spinSummedDensity * phi;
    out.rho = phi.dot(dphi);
    const Eigen::Vector3d gradRho = 2.0 * (gradPhi * dphi);
    out.sigma = gradRho.squaredNorm();
    out.gradNorm = std::sqrt(out.sigma);

    const double psiNorm = F1UpSqrt(psi.squaredNorm());
    const double gradPsiNorm = F1UpSqrt(gradPsi.squaredNorm());
    const double psiNorm2 = F1Up(psi.squaredNorm());

    // The S-metric projector-path bounds use the geodesic length
    // L <= asin(sChordUpper), not the chord radius:
    //   a = 2 sqrt(2) L ||psi||^2,
    //   b = 4 sqrt(2) L ||psi|| ||grad psi||_F,
    //   y2rho = 2 sqrt(2) L^2 ||psi||^2,
    //   y2grad = 4 sqrt(2) L^2 ||psi|| ||grad psi||_F.
    // ||D''||_F <= 4 sqrt(2) gives the second-order Taylor constants.
    const double L = scale.geodesicLengthUpper;
    const double twoSqrtTwo = F1Up(2.0 * kSqrtTwo);
    const double fourSqrtTwo = F1Up(kFour * kSqrtTwo);
    out.a = F1UpMul(F1UpMul(twoSqrtTwo, L), psiNorm2);
    out.b = F1UpMul(F1UpMul(fourSqrtTwo, L), F1UpMul(psiNorm, gradPsiNorm));
    out.y1Rho = out.a;
    out.y1Grad = out.b;
    out.y2Rho = F1UpMul(L, out.a);
    out.y2Grad = F1UpMul(L, out.b);
    return out;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
F1PointErrorTerms MakeF1PointErrorTerms(const Eigen::VectorXd& phi,
                                        const Eigen::Matrix<double, 3, Eigen::Dynamic>& gradPhi,
                                        const Eigen::MatrixXd& inverseSqrtOverlap,
                                        const Eigen::MatrixXd& fullBasisOrth,
                                        std::size_t occupied) {
    F1PointErrorTerms out;
    out.aoValueNorm2 = phi.squaredNorm();
    out.aoGradientNormF = gradPhi.norm();

    const Eigen::VectorXd psi = inverseSqrtOverlap * phi;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> gradPsi =
        gradPhi * inverseSqrtOverlap.transpose();

    // Orthonormal orbital values and gradients at the point.
    const Eigen::VectorXd moValue = fullBasisOrth.transpose() * psi;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> moGradient = gradPsi * fullBasisOrth;

    double occValue2 = 0.0;
    double virtValue2 = 0.0;
    double occGrad2 = 0.0;
    double virtGrad2 = 0.0;
    Eigen::Vector3d occValueGradient = Eigen::Vector3d::Zero();
    Eigen::Vector3d virtValueGradient = Eigen::Vector3d::Zero();

    for (std::size_t orbital = 0; orbital < static_cast<std::size_t>(moValue.size()); ++orbital)
    {
        const Eigen::Index index = static_cast<Eigen::Index>(orbital);
        const double value = moValue(index);
        const Eigen::Vector3d gradient = moGradient.col(index);
        const double gradient2 = gradient.squaredNorm();

        if (orbital < occupied)
        {
            occValue2 += value * value;
            occGrad2 += gradient2;
            occValueGradient += value * gradient;
        } else
        {
            virtValue2 += value * value;
            virtGrad2 += gradient2;
            virtValueGradient += value * gradient;
        }
    }

    out.occupiedValueNorm = std::sqrt(std::max(0.0, occValue2));
    out.virtualValueNorm = std::sqrt(std::max(0.0, virtValue2));

    // sum_{ia} |grad(phi_i phi_a)|^2 expanded into the three scalar sums.
    double derivativeNorm2 = virtValue2 * occGrad2 + occValue2 * virtGrad2 +
                             2.0 * occValueGradient.dot(virtValueGradient);

    if (derivativeNorm2 < 0.0 &&
        derivativeNorm2 > -1e-30 * (virtValue2 * occGrad2 + occValue2 * virtGrad2 + 1.0))
    {
        derivativeNorm2 = 0.0;
    }

    out.orbitalDerivativeNormF2 = std::max(0.0, derivativeNorm2);
    return out;
}

bool F1RadiusEnvelopeCertified(const F1PointRadii& point, const F1GeodesicScale& scale) noexcept {
    if (!FiniteAndNonNegative(scale.sChordUpper) || !(scale.sChordUpper < 1.0) ||
        !FiniteAndNonNegative(scale.geodesicLengthUpper) || !FiniteAndNonNegative(point.a) ||
        !FiniteAndNonNegative(point.b) || !FiniteAndNonNegative(point.gradNorm) ||
        !FiniteAndNonNegative(point.sigma) || !FiniteAndNonNegative(point.y1Rho) ||
        !FiniteAndNonNegative(point.y1Grad) || !FiniteAndNonNegative(point.y2Rho) ||
        !FiniteAndNonNegative(point.y2Grad))
    {
        return false;
    }

    const double rootSigma = std::sqrt(point.sigma);
    const double gradTolerance = rootSigma == 0.0 ? 0.0 : 64.0 * kF1UnitRoundoff * rootSigma;

    if (!(std::abs(point.gradNorm - rootSigma) <= gradTolerance))
    {
        return false;
    }

    const double length = scale.geodesicLengthUpper;
    auto expectedScale = MakeF1GeodesicScale(scale.sChordUpper);

    if (!expectedScale.has_value() || length > expectedScale->geodesicLengthUpper)
    {
        return false;
    }

    // The first-order radii are the S-metric envelope a and b themselves, and
    // the second-order radii are L times the first-order radii for the same
    // projector perturbation.
    if (!(point.y1Rho >= point.a) || !(point.y1Grad >= point.b) ||
        !(point.y2Rho <= F1UpMul(length, point.y1Rho)) ||
        !(point.y2Grad <= F1UpMul(length, point.y1Grad)))
    {
        return false;
    }

    return true;
}

qcx::Result<void> AccumulateF1XcPoint(std::string_view functionalName,
                                      const excgrid::XcFunctional& functional,
                                      double weight,
                                      const F1PointRadii& point,
                                      const F1GeodesicScale& scale,
                                      const excgrid::RemainderBoundOptions& remainderOptions,
                                      const F1PointErrorTerms* errorTerms,
                                      F1XcSums& sums) {
    if (!F1RadiusEnvelopeCertified(point, scale))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcCurvatureRadiusUnverified,
            "F1 XC interval: the S-metric projector-path radius envelope is non-finite, "
            "negative or inconsistent with the box radius"));
    }

    if (!std::isfinite(point.rho) || !std::isfinite(point.sigma) || !std::isfinite(weight) ||
        point.rho <= 0.0 || point.sigma < 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcPointNonfinite,
            "F1 XC interval: a grid point has non-finite values or non-positive density"));
    }

    if (weight != 0.0)
    {
        ++sums.livePoints;

        if (weight < 0.0)
        {
            ++sums.negativeWeightPoints;
        }
    }

    const auto evaluationBounds =
        excgrid::XcPointEvaluationBounds(functionalName, point.rho, point.sigma);

    if (!evaluationBounds.has_value() || !AllIntervalsFinite(*evaluationBounds))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalPointNonfinite,
                        "F1 XC interval: excgrid point evaluation returned no finite enclosure"));
    }

    excgrid::PointInputs inputs;
    inputs.Set(excgrid::Component::RhoA, 0.5 * point.rho);
    inputs.Set(excgrid::Component::RhoB, 0.5 * point.rho);
    inputs.Set(excgrid::Component::SigmaAa, 0.25 * point.sigma);
    inputs.Set(excgrid::Component::SigmaAb, 0.25 * point.sigma);
    inputs.Set(excgrid::Component::SigmaBb, 0.25 * point.sigma);

    excgrid::PointResult raw;
    const excgrid::KernelStatus status = functional.EvaluatePoint(inputs, raw);

    if (status != excgrid::KernelStatus::kOk || !std::isfinite(raw.exc))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcPointEvaluationRefused,
                        "F1 XC interval: excgrid refused the raw point evaluation: " +
                            std::string(excgrid::DescribeStatus(status))));
    }

    const double pointError = std::max(std::abs(raw.exc - evaluationBounds->energyDensity.lo),
                                       std::abs(evaluationBounds->energyDensity.hi - raw.exc));

    if (!std::isfinite(pointError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalBoxNonfinite,
                        "F1 XC interval: the point evaluation error envelope is non-finite"));
    }

    // The path-jet method with the fixed top order is the only admitted
    // interval method; the legacy centred method is never certified.
    if (remainderOptions.method != excgrid::kRemainderMethodPathJet ||
        remainderOptions.topOrder != 6)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalRouteNotCertified,
                        "F1 XC interval: only the path-jet method with top order 6 is certified"));
    }

    excgrid::RemainderDirection direction;
    direction.a = point.a;
    direction.b = point.b;
    direction.gradNorm = point.gradNorm;
    direction.y1Density = point.y1Rho;
    direction.y1Gradient = point.y1Grad;
    direction.y2Density = point.y2Rho;
    direction.y2Gradient = point.y2Grad;
    direction.radius = scale.geodesicLengthUpper;

    const auto remainder = excgrid::XcRemainderLowerBound(
        functionalName, point.rho, point.sigma, direction, remainderOptions);

    if (!remainder.has_value())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalTierRefused,
                        "F1 XC interval: XcRemainderLowerBound failed its public contract"));
    }

    if (remainder->route == excgrid::kRemainderRouteRefused)
    {
        ++sums.refusedPoints;
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcIntervalRouteRefused,
            "F1 XC interval: excgrid refused a grid point (density boundary or non-finite jet)"));
    }

    if (remainder->route == excgrid::kRemainderRoutePathJet)
    {
        ++sums.pathJetPoints;
    } else if (remainder->route == excgrid::kRemainderRouteFallback)
    {
        ++sums.fallbackPoints;
    } else
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcIntervalRouteNotCertified,
            "F1 XC interval: only path-jet route 3 and certified fallback route 1 are admitted"));
    }

    const double remainderAbsUpper = std::max(-remainder->lower, remainder->upper);

    if (!FiniteAndNonNegative(remainderAbsUpper) || !FiniteAndNonNegative(remainder->c2))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcIntervalBoxNonfinite,
            "F1 XC interval: excgrid returned a non-finite or sign-invalid remainder enclosure"));
    }

    const double absWeight = std::abs(weight);
    sums.c3Numerator += absWeight * remainderAbsUpper;
    sums.c2Numerator += absWeight * remainder->c2;
    sums.pointEnergyEvaluationUpper += absWeight * pointError;
    sums.energyMagnitudeSum += absWeight * evaluationBounds->energyDensity.Magnitude();
    sums.absoluteWeightSum += absWeight;

    if (errorTerms != nullptr)
    {
        auto envelope =
            AccumulateErrorEnvelopes(weight, point, *errorTerms, *evaluationBounds, sums);

        if (!envelope.has_value())
        {
            return envelope;
        }
    }

    return {};
}

qcx::Result<void> AccumulateF1XcBuildEnvelopePoint(std::string_view functionalName,
                                                   double weight,
                                                   const F1PointRadii& point,
                                                   const F1PointErrorTerms& errorTerms,
                                                   F1XcSums& sums) {
    if (!std::isfinite(point.rho) || !std::isfinite(point.sigma) || !std::isfinite(weight) ||
        point.rho <= 0.0 || point.sigma < 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcPointNonfinite,
            "F1 XC interval: a grid point has non-finite values or non-positive density"));
    }

    if (weight != 0.0)
    {
        ++sums.livePoints;

        if (weight < 0.0)
        {
            ++sums.negativeWeightPoints;
        }
    }

    const auto bounds = excgrid::XcPointEvaluationBounds(functionalName, point.rho, point.sigma);

    if (!bounds.has_value() || !AllIntervalsFinite(*bounds))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalPointNonfinite,
                        "F1 XC interval: excgrid point evaluation returned no finite enclosure"));
    }

    return AccumulateErrorEnvelopes(weight, point, errorTerms, *bounds, sums);
}

} // namespace qcx::properties::internal
