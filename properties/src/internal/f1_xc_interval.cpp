#include "internal/f1_xc_interval.hpp"

#include "internal/f1_hessian_build_error.hpp"
#include "qcx/properties/refusals.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace qcx::properties::internal {

double F1Up(double value) noexcept {
    if (!std::isfinite(value) || value < 0.0)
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

namespace {

struct ScalarEnclosure {
    double lo = 0.0;
    double hi = 0.0;
};

double Upward(double value) noexcept {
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

double Downward(double value) noexcept {
    if (!std::isfinite(value))
    {
        return value;
    }

    if (value == 0.0)
    {
        return 0.0;
    }

    return std::nextafter(value, -std::numeric_limits<double>::infinity());
}

double DownMulNonnegative(double left, double right) noexcept {
    if (!std::isfinite(left) || !std::isfinite(right) || left < 0.0 || right < 0.0)
    {
        return -std::numeric_limits<double>::infinity();
    }

    if (left == 0.0 || right == 0.0)
    {
        return 0.0;
    }

    const double product = left * right;
    return product > 0.0 ? Downward(product) : 0.0;
}

double DownAddNonnegative(double left, double right) noexcept {
    if (!std::isfinite(left) || !std::isfinite(right) || left < 0.0 || right < 0.0)
    {
        return -std::numeric_limits<double>::infinity();
    }

    if (left == 0.0)
    {
        return right;
    }

    if (right == 0.0)
    {
        return left;
    }

    return Downward(left + right);
}

double SqrtLower(double value) noexcept {
    if (!(value > 0.0))
    {
        return 0.0;
    }

    const double root = std::sqrt(value);
    return std::isfinite(root) ? std::max(0.0, Downward(root)) : 0.0;
}

double DivUpperNonnegative(double numerator, double denominator) noexcept {
    if (!std::isfinite(numerator) || !std::isfinite(denominator) || numerator < 0.0 ||
        !(denominator > 0.0))
    {
        return std::numeric_limits<double>::infinity();
    }

    if (numerator == 0.0)
    {
        return 0.0;
    }

    const double quotient = numerator / denominator;

    if (!std::isfinite(quotient))
    {
        return std::numeric_limits<double>::infinity();
    }

    if (quotient == 0.0)
    {
        return std::nextafter(0.0, std::numeric_limits<double>::infinity());
    }

    return Upward(quotient);
}

ScalarEnclosure Add(const ScalarEnclosure& left, const ScalarEnclosure& right) noexcept {
    return {Downward(left.lo + right.lo), Upward(left.hi + right.hi)};
}

ScalarEnclosure Sub(const ScalarEnclosure& left, const ScalarEnclosure& right) noexcept {
    return {Downward(left.lo - right.hi), Upward(left.hi - right.lo)};
}

ScalarEnclosure Mul(const ScalarEnclosure& left, const ScalarEnclosure& right) noexcept {
    const std::array<double, 4> products{
        left.lo * right.lo, left.lo * right.hi, left.hi * right.lo, left.hi * right.hi};

    if (!std::isfinite(products[0]) || !std::isfinite(products[1]) || !std::isfinite(products[2]) ||
        !std::isfinite(products[3]))
    {
        return {-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    }

    double lower = products[0];
    double upper = products[0];

    for (std::size_t index = 1; index < products.size(); ++index)
    {
        lower = std::min(lower, products[index]);
        upper = std::max(upper, products[index]);
    }

    if (upper == 0.0 && ((left.hi > 0.0 && right.hi > 0.0) || (left.lo < 0.0 && right.lo < 0.0)))
    {
        upper = std::nextafter(0.0, std::numeric_limits<double>::infinity());
    }

    if (lower == 0.0 && ((left.lo < 0.0 && right.hi > 0.0) || (left.hi > 0.0 && right.lo < 0.0)))
    {
        lower = std::nextafter(0.0, -std::numeric_limits<double>::infinity());
    }

    return {Downward(lower), Upward(upper)};
}

// Upper bound on f(t) = t / (1 + sqrt(1 + t^2)), the atan half-angle map.
// f is increasing on [0, infinity), so an upper bound on the input gives an
// upper bound on the output; every step is rounded outward.
double HalfAngleUpper(double t) noexcept {
    if (!std::isfinite(t) || t < 0.0)
    {
        return std::numeric_limits<double>::infinity();
    }

    if (t == 0.0)
    {
        return 0.0;
    }

    const double tSquaredLower = DownMulNonnegative(t, t);
    const double onePlus = DownAddNonnegative(1.0, tSquaredLower);
    const double rootLower = SqrtLower(onePlus);
    const double denominatorLower = DownAddNonnegative(1.0, rootLower);
    return DivUpperNonnegative(t, denominatorLower);
}

// Outward upper bound on asin(x) for 0 <= x < 1, using
// asin(x) = 2 atan(x / (1 + sqrt(1 - x^2))), repeated half-angle
// reduction of atan, and the alternating Taylor series with its
// first-omitted-term remainder. Every arithmetic step is enclosed.
double AsinUpper(double x) noexcept {
    if (!(x > 0.0))
    {
        return x == 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN();
    }

    if (!(x < 1.0))
    {
        return std::numeric_limits<double>::infinity();
    }

    // u = x / (1 + sqrt(1 - x^2)); here the denominator decreases as x grows,
    // so lower-bound 1 - x^2 = (1 - x)(1 + x) and sqrt to upper-bound u.
    // The factored form avoids cancellation near x = 1.
    const double oneMinusX = 1.0 - x;
    const double oneMinusXLower = (x >= 0.5 && x <= 1.0) ? oneMinusX : Downward(oneMinusX);
    const double onePlusXLower = Downward(1.0 + x);
    const double oneMinusSquareLower =
        std::max(0.0, DownMulNonnegative(oneMinusXLower, onePlusXLower));
    const double initialRootLower = SqrtLower(oneMinusSquareLower);
    const double initialDenominatorLower = DownAddNonnegative(1.0, initialRootLower);
    double t = DivUpperNonnegative(x, initialDenominatorLower);

    if (!std::isfinite(t))
    {
        return std::numeric_limits<double>::infinity();
    }

    if (t > 1.0)
    {
        t = 1.0;
    }

    constexpr int kHalvings = 4;

    for (int step = 0; step < kHalvings; ++step)
    {
        t = HalfAngleUpper(t);

        if (!std::isfinite(t))
        {
            return std::numeric_limits<double>::infinity();
        }
    }

    const ScalarEnclosure point{t, t};
    const ScalarEnclosure tSquared = Mul(point, point);
    ScalarEnclosure term = point;
    ScalarEnclosure sum = point;
    constexpr int kTaylorTerms = 10;

    for (int k = 1; k <= kTaylorTerms; ++k)
    {
        term = Mul(term, tSquared);
        const double divisor = static_cast<double>(2 * k + 1);
        const ScalarEnclosure scaled{Downward(term.lo / divisor), Upward(term.hi / divisor)};

        if ((k % 2) == 1)
        {
            sum = Sub(sum, scaled);
        } else
        {
            sum = Add(sum, scaled);
        }
    }

    // The alternating series remainder is bounded by the first omitted term.
    const ScalarEnclosure nextPower = Mul(term, tSquared);
    const double remainder = Upward(Upward(nextPower.hi) / (2.0 * kTaylorTerms + 3.0));
    const ScalarEnclosure result = Add(sum, {-remainder, remainder});

    if (!std::isfinite(result.hi))
    {
        return std::numeric_limits<double>::infinity();
    }

    // asin(x) = 2 * 2^kHalvings * atan(t); the factor is exact in binary64
    // for normal results, and Upward covers the subnormal boundary.
    const double scale = static_cast<double>(1ULL << (kHalvings + 1));
    return Upward(result.hi * scale);
}

} // namespace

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

    const double length = scale.sChordUpper == 0.0 ? 0.0 : AsinUpper(scale.sChordUpper);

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

// Outward bound on the rounding error of one dot product of length count,
// given the non-negative upward sum of products of exact operand magnitudes.
double DotRoundingUpper(std::size_t count, double absoluteProductSum) noexcept {
    if (count == 0)
    {
        return 0.0;
    }

    if (count > (std::numeric_limits<std::uint64_t>::max() - 1ULL) / 2ULL ||
        !std::isfinite(absoluteProductSum) || absoluteProductSum < 0.0)
    {
        return std::numeric_limits<double>::infinity();
    }

    const double gamma = internal::HessianBuildGammaUp(2ULL * count - 1ULL);
    const double rounding = internal::HessianBuildMulUp(gamma, absoluteProductSum);
    const double underflow =
        internal::HessianBuildMulUp(static_cast<double>(2ULL * count + 1ULL),
                                    std::nextafter(0.0, std::numeric_limits<double>::infinity()));
    return internal::HessianBuildAddUp(rounding, underflow);
}

// Upper bound on ||x v||_2 including the matrix-vector product rounding error.
double VectorProductNormUpper(const Eigen::MatrixXd& x, const Eigen::VectorXd& v) {
    if (x.cols() != v.size() || x.rows() < 0)
    {
        return std::numeric_limits<double>::infinity();
    }

    const Eigen::VectorXd product = x * v;
    double sumSquares = 0.0;

    for (Eigen::Index row = 0; row < x.rows(); ++row)
    {
        double absoluteProductSum = 0.0;

        for (Eigen::Index col = 0; col < x.cols(); ++col)
        {
            absoluteProductSum = internal::HessianBuildAddUp(
                absoluteProductSum,
                internal::HessianBuildMulUp(std::abs(x(row, col)), std::abs(v(col))));
        }

        const double error =
            DotRoundingUpper(static_cast<std::size_t>(x.cols()), absoluteProductSum);
        const double magnitude = internal::HessianBuildAddUp(F1Up(std::abs(product(row))), error);
        sumSquares = internal::HessianBuildAddUp(sumSquares,
                                                 internal::HessianBuildMulUp(magnitude, magnitude));
    }

    return internal::HessianBuildSqrtUp(sumSquares);
}

// Upper bound on ||gradPhi x^T||_F including the product rounding error.
double GradientProductNormUpper(const Eigen::Matrix<double, 3, Eigen::Dynamic>& gradPhi,
                                const Eigen::MatrixXd& x) {
    if (x.cols() != gradPhi.cols() || x.rows() < 0)
    {
        return std::numeric_limits<double>::infinity();
    }

    const Eigen::Matrix<double, 3, Eigen::Dynamic> product = gradPhi * x.transpose();
    double sumSquares = 0.0;

    for (Eigen::Index axis = 0; axis < 3; ++axis)
    {
        for (Eigen::Index row = 0; row < x.rows(); ++row)
        {
            double absoluteProductSum = 0.0;

            for (Eigen::Index col = 0; col < gradPhi.cols(); ++col)
            {
                absoluteProductSum = internal::HessianBuildAddUp(
                    absoluteProductSum,
                    internal::HessianBuildMulUp(std::abs(gradPhi(axis, col)),
                                                std::abs(x(row, col))));
            }

            const double error =
                DotRoundingUpper(static_cast<std::size_t>(gradPhi.cols()), absoluteProductSum);
            const double magnitude =
                internal::HessianBuildAddUp(F1Up(std::abs(product(axis, row))), error);
            sumSquares = internal::HessianBuildAddUp(
                sumSquares, internal::HessianBuildMulUp(magnitude, magnitude));
        }
    }

    return internal::HessianBuildSqrtUp(sumSquares);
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
    // here, with a_r = 4 u_r and b_r = 16 grad(rho_s) . g_r. Every step is
    // rounded outward so the recorded audit envelope is itself an upper
    // bound, not a point estimate.
    using internal::HessianBuildAddUp;
    using internal::HessianBuildMulUp;
    using internal::HessianBuildSqrtUp;
    const double aNorm = HessianBuildMulUp(HessianBuildMulUp(kFour, errorTerms.occupiedValueNorm),
                                           errorTerms.virtualValueNorm);
    const double gradientNormF =
        HessianBuildSqrtUp(std::max(0.0, errorTerms.orbitalDerivativeNormF2));
    const double bNorm = HessianBuildMulUp(HessianBuildMulUp(8.0, point.gradNorm), gradientNormF);
    const double rhoRhoTerm = HessianBuildMulUp(HessianBuildMulUp(errRhoRho, aNorm), aNorm);
    const double rhoSigmaTerm =
        HessianBuildMulUp(HessianBuildMulUp(HessianBuildMulUp(2.0, errRhoSigma), aNorm), bNorm);
    const double sigmaSigmaTerm = HessianBuildMulUp(HessianBuildMulUp(errSigmaSigma, bNorm), bNorm);
    const double derivativeError =
        HessianBuildAddUp(HessianBuildAddUp(rhoRhoTerm, rhoSigmaTerm), sigmaSigmaTerm);
    const double magRhoRho =
        HessianBuildMulUp(HessianBuildMulUp(bounds.fRhoRho.Magnitude(), aNorm), aNorm);
    const double magRhoSigma = HessianBuildMulUp(
        HessianBuildMulUp(HessianBuildMulUp(2.0, bounds.fRhoSigma.Magnitude()), aNorm), bNorm);
    const double magSigmaSigma =
        HessianBuildMulUp(HessianBuildMulUp(bounds.fSigmaSigma.Magnitude(), bNorm), bNorm);
    const double derivativeMagnitude =
        HessianBuildAddUp(HessianBuildAddUp(magRhoRho, magRhoSigma), magSigmaSigma);

    if (!FiniteAndNonNegative(derivativeError) || !FiniteAndNonNegative(derivativeMagnitude))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalBoxNonfinite,
                        "F1 XC interval: the derivative-to-Hessian envelope is non-finite"));
    }

    const double absWeight = std::abs(weight);
    sums.derivativeErrorUpper =
        HessianBuildAddUp(sums.derivativeErrorUpper, HessianBuildMulUp(absWeight, derivativeError));
    sums.derivativeMagnitudeUpper = HessianBuildAddUp(
        sums.derivativeMagnitudeUpper, HessianBuildMulUp(absWeight, derivativeMagnitude));

    // The restricted XC potential at the point is
    //   w [ f_r phi phi^T + 2 f_s ((grad rho . grad phi) phi^T + ...) ].
    const double phiNorm = HessianBuildSqrtUp(std::max(0.0, errorTerms.aoValueNorm2));
    const double potentialRho = HessianBuildMulUp(errRho, errorTerms.aoValueNorm2);
    const double potentialSigma = HessianBuildMulUp(
        HessianBuildMulUp(HessianBuildMulUp(HessianBuildMulUp(4.0, errSigma), point.gradNorm),
                          phiNorm),
        errorTerms.aoGradientNormF);
    const double potentialError = HessianBuildAddUp(potentialRho, potentialSigma);
    const double potentialMagRho =
        HessianBuildMulUp(bounds.vRho.Magnitude(), errorTerms.aoValueNorm2);
    const double potentialMagSigma = HessianBuildMulUp(
        HessianBuildMulUp(
            HessianBuildMulUp(HessianBuildMulUp(4.0, bounds.vSigma.Magnitude()), point.gradNorm),
            phiNorm),
        errorTerms.aoGradientNormF);
    const double potentialMagnitude = HessianBuildAddUp(potentialMagRho, potentialMagSigma);

    if (!FiniteAndNonNegative(potentialError) || !FiniteAndNonNegative(potentialMagnitude))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1XcIntervalBoxNonfinite,
                        "F1 XC interval: the potential evaluation envelope is non-finite"));
    }

    sums.potentialErrorAoUpper =
        HessianBuildAddUp(sums.potentialErrorAoUpper, HessianBuildMulUp(absWeight, potentialError));
    sums.potentialMagnitudeAoUpper = HessianBuildAddUp(
        sums.potentialMagnitudeAoUpper, HessianBuildMulUp(absWeight, potentialMagnitude));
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
                              // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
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

    // The orthonormal-basis norms include the matrix-product rounding error,
    // so every downstream S-metric radius is an upper bound on the exact
    // represented-input norm.
    const double psiNorm = VectorProductNormUpper(inverseSqrtOverlap, phi);
    const double gradPsiNorm = GradientProductNormUpper(gradPhi, inverseSqrtOverlap);
    const double psiNorm2 = internal::HessianBuildMulUp(psiNorm, psiNorm);

    if (!FiniteAndNonNegative(psiNorm) || !FiniteAndNonNegative(gradPsiNorm) ||
        !FiniteAndNonNegative(psiNorm2))
    {
        return out;
    }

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
    out.y2Rho = F1UpMul(L, out.y1Rho);
    out.y2Grad = F1UpMul(L, out.y1Grad);
    out.sourcePsiNormUpper = psiNorm;
    out.sourceGradPsiNormUpper = gradPsiNorm;
    return out;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
F1PointErrorTerms MakeF1PointErrorTerms(const Eigen::VectorXd& phi,
                                        const Eigen::Matrix<double, 3, Eigen::Dynamic>& gradPhi,
                                        const Eigen::MatrixXd& inverseSqrtOverlap,
                                        const Eigen::MatrixXd& fullBasisOrth,
                                        std::size_t occupied) {
    using internal::HessianBuildAddUp;
    using internal::HessianBuildMulUp;
    using internal::HessianBuildSqrtUp;
    F1PointErrorTerms out;
    const Eigen::Index n = phi.size();
    const Eigen::Index orbitals = fullBasisOrth.cols();

    if (gradPhi.cols() != n || inverseSqrtOverlap.rows() != n || inverseSqrtOverlap.cols() != n ||
        fullBasisOrth.rows() != n)
    {
        const double infinite = std::numeric_limits<double>::infinity();
        out.aoValueNorm2 = infinite;
        out.aoGradientNormF = infinite;
        out.occupiedValueNorm = infinite;
        out.virtualValueNorm = infinite;
        out.orbitalDerivativeNormF2 = infinite;
        return out;
    }

    // AO norms are outward sums over the represented point inputs.
    double aoValueSquaresUpper = 0.0;

    for (Eigen::Index index = 0; index < n; ++index)
    {
        const double magnitude = std::abs(phi(index));
        aoValueSquaresUpper =
            HessianBuildAddUp(aoValueSquaresUpper, HessianBuildMulUp(magnitude, magnitude));
    }

    out.aoValueNorm2 = aoValueSquaresUpper;
    double aoGradientSquaresUpper = 0.0;

    for (Eigen::Index axis = 0; axis < 3; ++axis)
    {
        for (Eigen::Index index = 0; index < n; ++index)
        {
            const double magnitude = std::abs(gradPhi(axis, index));
            aoGradientSquaresUpper =
                HessianBuildAddUp(aoGradientSquaresUpper, HessianBuildMulUp(magnitude, magnitude));
        }
    }

    out.aoGradientNormF = HessianBuildSqrtUp(aoGradientSquaresUpper);

    // Absolute contractions bound the exact orthonormal-basis orbital values
    // and gradients from above without relying on cancellation in either
    // matrix product.
    Eigen::VectorXd psiAbs(n);
    Eigen::Matrix<double, 3, Eigen::Dynamic> gradPsiAbs(3, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        double sum = 0.0;

        for (Eigen::Index col = 0; col < n; ++col)
        {
            sum = HessianBuildAddUp(
                sum, HessianBuildMulUp(std::abs(inverseSqrtOverlap(row, col)), std::abs(phi(col))));
        }

        psiAbs(row) = sum;

        for (Eigen::Index axis = 0; axis < 3; ++axis)
        {
            double gradientSum = 0.0;

            for (Eigen::Index col = 0; col < n; ++col)
            {
                gradientSum =
                    HessianBuildAddUp(gradientSum,
                                      HessianBuildMulUp(std::abs(gradPhi(axis, col)),
                                                        std::abs(inverseSqrtOverlap(row, col))));
            }

            gradPsiAbs(axis, row) = gradientSum;
        }
    }

    double occValue2 = 0.0;
    double virtValue2 = 0.0;
    double occGrad2 = 0.0;
    double virtGrad2 = 0.0;
    double occValueGradient = 0.0;
    double virtValueGradient = 0.0;

    for (Eigen::Index orbital = 0; orbital < orbitals; ++orbital)
    {
        double valueUpper = 0.0;
        std::array<double, 3> gradientUpper{0.0, 0.0, 0.0};

        for (Eigen::Index row = 0; row < n; ++row)
        {
            const double coefficient = std::abs(fullBasisOrth(row, orbital));
            valueUpper = HessianBuildAddUp(valueUpper, HessianBuildMulUp(coefficient, psiAbs(row)));

            for (Eigen::Index axis = 0; axis < 3; ++axis)
            {
                gradientUpper[static_cast<std::size_t>(axis)] =
                    HessianBuildAddUp(gradientUpper[static_cast<std::size_t>(axis)],
                                      HessianBuildMulUp(coefficient, gradPsiAbs(axis, row)));
            }
        }

        double gradientSquaredUpper = 0.0;

        for (const double component : gradientUpper)
        {
            gradientSquaredUpper =
                HessianBuildAddUp(gradientSquaredUpper, HessianBuildMulUp(component, component));
        }

        const double valueSquaredUpper = HessianBuildMulUp(valueUpper, valueUpper);

        if (static_cast<std::size_t>(orbital) < occupied)
        {
            occValue2 = HessianBuildAddUp(occValue2, valueSquaredUpper);
            occGrad2 = HessianBuildAddUp(occGrad2, gradientSquaredUpper);

            for (const double component : gradientUpper)
            {
                occValueGradient =
                    HessianBuildAddUp(occValueGradient, HessianBuildMulUp(valueUpper, component));
            }
        } else
        {
            virtValue2 = HessianBuildAddUp(virtValue2, valueSquaredUpper);
            virtGrad2 = HessianBuildAddUp(virtGrad2, gradientSquaredUpper);

            for (const double component : gradientUpper)
            {
                virtValueGradient =
                    HessianBuildAddUp(virtValueGradient, HessianBuildMulUp(valueUpper, component));
            }
        }
    }

    out.occupiedValueNorm = HessianBuildSqrtUp(occValue2);
    out.virtualValueNorm = HessianBuildSqrtUp(virtValue2);

    // Triangle upper bound on sum_{i,a} ||grad(phi_i phi_a)||^2 from the
    // occupied and virtual value/gradient upper bounds.
    double derivativeNorm2 = HessianBuildAddUp(HessianBuildMulUp(virtValue2, occGrad2),
                                               HessianBuildMulUp(occValue2, virtGrad2));
    derivativeNorm2 = HessianBuildAddUp(
        derivativeNorm2,
        HessianBuildMulUp(2.0, HessianBuildMulUp(occValueGradient, virtValueGradient)));
    out.orbitalDerivativeNormF2 = derivativeNorm2;
    return out;
}

bool F1RadiusEnvelopeCertified(const F1PointRadii& point, const F1GeodesicScale& scale) noexcept {
    if (!FiniteAndNonNegative(scale.sChordUpper) || !(scale.sChordUpper < 1.0) ||
        !FiniteAndNonNegative(scale.geodesicLengthUpper) || !FiniteAndNonNegative(point.a) ||
        !FiniteAndNonNegative(point.b) || !FiniteAndNonNegative(point.gradNorm) ||
        !FiniteAndNonNegative(point.sigma) || !FiniteAndNonNegative(point.y1Rho) ||
        !FiniteAndNonNegative(point.y1Grad) || !FiniteAndNonNegative(point.y2Rho) ||
        !FiniteAndNonNegative(point.y2Grad) || !FiniteAndNonNegative(point.sourcePsiNormUpper) ||
        !FiniteAndNonNegative(point.sourceGradPsiNormUpper))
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

    // Re-derive the S-metric radii from the stored source norms and the
    // geodesic length. A caller-crafted zero radius with a nonzero density
    // cannot pass the lower bounds below.
    using internal::HessianBuildMulUp;
    const double twoSqrtTwo = F1Up(2.0 * kSqrtTwo);
    const double fourSqrtTwo = F1Up(kFour * kSqrtTwo);
    const double psiNorm2 = HessianBuildMulUp(point.sourcePsiNormUpper, point.sourcePsiNormUpper);
    const double expectedA = HessianBuildMulUp(HessianBuildMulUp(twoSqrtTwo, length), psiNorm2);
    const double expectedB = HessianBuildMulUp(
        HessianBuildMulUp(fourSqrtTwo, length),
        HessianBuildMulUp(point.sourcePsiNormUpper, point.sourceGradPsiNormUpper));

    if (!FiniteAndNonNegative(expectedA) || !FiniteAndNonNegative(expectedB) ||
        !(point.a >= expectedA) || !(point.b >= expectedB))
    {
        return false;
    }

    // The first-order radii are the S-metric envelope a and b themselves, and
    // the second-order radii must cover L times the first-order radii for the
    // same projector perturbation.
    if (!(point.y1Rho >= point.a) || !(point.y1Grad >= point.b) ||
        !(point.y2Rho >= F1UpMul(length, point.y1Rho)) ||
        !(point.y2Grad >= F1UpMul(length, point.y1Grad)))
    {
        return false;
    }

    if (length > 0.0 && point.rho > 0.0 && !(point.a > 0.0))
    {
        return false;
    }

    if (length > 0.0 && point.sigma > 0.0 && !(point.b > 0.0))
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
    if (!std::isfinite(point.rho) || !std::isfinite(point.sigma) || !std::isfinite(weight) ||
        point.rho <= 0.0 || point.sigma < 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcPointNonfinite,
            "F1 XC interval: a grid point has non-finite values or non-positive density"));
    }

    if (!F1RadiusEnvelopeCertified(point, scale))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1XcCurvatureRadiusUnverified,
            "F1 XC interval: the S-metric projector-path radius envelope is non-finite, "
            "negative or inconsistent with the box radius"));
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
    sums.c3Numerator = internal::HessianBuildAddUp(
        sums.c3Numerator, internal::HessianBuildMulUp(absWeight, remainderAbsUpper));
    sums.c2Numerator = internal::HessianBuildAddUp(
        sums.c2Numerator, internal::HessianBuildMulUp(absWeight, remainder->c2));
    sums.pointEnergyEvaluationUpper = internal::HessianBuildAddUp(
        sums.pointEnergyEvaluationUpper, internal::HessianBuildMulUp(absWeight, pointError));
    sums.energyMagnitudeSum = internal::HessianBuildAddUp(
        sums.energyMagnitudeSum,
        internal::HessianBuildMulUp(absWeight, evaluationBounds->energyDensity.Magnitude()));
    sums.absoluteWeightSum = internal::HessianBuildAddUp(sums.absoluteWeightSum, F1Up(absWeight));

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
