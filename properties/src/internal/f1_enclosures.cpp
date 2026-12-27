#include "internal/f1_enclosures.hpp"

#include "internal/f1_xc_interval.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/properties/refusals.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties::internal {

namespace {

constexpr double kUnitRoundoff = 1.0 / 9007199254740992.0;
constexpr double kFrameResidualCeiling = 1e-6;

double NextDown(double value) noexcept {
    if (!std::isfinite(value))
    {
        return value;
    }

    return std::nextafter(value, -std::numeric_limits<double>::infinity());
}

double NextUp(double value) noexcept {
    if (!std::isfinite(value))
    {
        return value;
    }

    return std::nextafter(value, std::numeric_limits<double>::infinity());
}

F1Interval WholeInterval() noexcept {
    return {-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
}

bool FiniteNonnegative(double value) noexcept {
    return std::isfinite(value) && value >= 0.0;
}

double UpDivide(double numerator, double denominator) noexcept {
    if (!std::isfinite(numerator) || !std::isfinite(denominator) || !(denominator > 0.0))
    {
        return std::numeric_limits<double>::infinity();
    }

    if (numerator == 0.0)
    {
        return 0.0;
    }

    return F1Up(numerator / denominator);
}

double AbsDiffUpper(double left, double right) noexcept {
    if (left == right)
    {
        return 0.0;
    }

    if (!std::isfinite(left) || !std::isfinite(right))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double difference = left - right;

    if (!std::isfinite(difference))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double relativeGuard = 1.0 / (1.0 - 2.0 * kUnitRoundoff);
    return F1UpAdd(F1UpMul(std::abs(difference), relativeGuard),
                   std::nextafter(0.0, std::numeric_limits<double>::infinity()));
}

F1Interval EntryBox(double midpoint, double radius) noexcept {
    if (!std::isfinite(midpoint) || !std::isfinite(radius) || radius < 0.0)
    {
        return WholeInterval();
    }

    const double lower = NextDown(midpoint - radius);
    const double upper = NextUp(midpoint + radius);

    if (!std::isfinite(lower) || !std::isfinite(upper))
    {
        return WholeInterval();
    }

    return {lower, upper};
}

struct IntervalMatrix {
    Eigen::Index rows = 0;
    Eigen::Index cols = 0;
    std::vector<F1Interval> entries;

    IntervalMatrix() = default;

    IntervalMatrix(Eigen::Index rowCount, Eigen::Index colCount) :
        rows(rowCount), cols(colCount), entries(static_cast<std::size_t>(rowCount * colCount)) {}

    F1Interval& At(Eigen::Index row, Eigen::Index col) noexcept {
        return entries[static_cast<std::size_t>(row * cols + col)];
    }

    const F1Interval& At(Eigen::Index row, Eigen::Index col) const noexcept {
        return entries[static_cast<std::size_t>(row * cols + col)];
    }
};

IntervalMatrix PointMatrix(const Eigen::MatrixXd& matrix) {
    IntervalMatrix result(matrix.rows(), matrix.cols());

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        {
            result.At(row, col) = F1PointInterval(matrix(row, col));
        }
    }

    return result;
}

IntervalMatrix BoxMatrix(const Eigen::MatrixXd& midpoint, const Eigen::MatrixXd& radius) {
    IntervalMatrix result(midpoint.rows(), midpoint.cols());

    for (Eigen::Index row = 0; row < midpoint.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < midpoint.cols(); ++col)
        {
            result.At(row, col) = EntryBox(midpoint(row, col), radius(row, col));
        }
    }

    return result;
}

IntervalMatrix TransposeIntervals(const IntervalMatrix& matrix) {
    IntervalMatrix result(matrix.cols, matrix.rows);

    for (Eigen::Index row = 0; row < matrix.rows; ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols; ++col)
        {
            result.At(col, row) = matrix.At(row, col);
        }
    }

    return result;
}

IntervalMatrix MultiplyIntervals(const IntervalMatrix& left, const IntervalMatrix& right) {
    if (left.cols != right.rows || left.rows <= 0 || left.cols <= 0 || right.cols <= 0)
    {
        return {};
    }

    IntervalMatrix result(left.rows, right.cols);

    for (Eigen::Index row = 0; row < left.rows; ++row)
    {
        for (Eigen::Index col = 0; col < right.cols; ++col)
        {
            F1Interval sum = F1PointInterval(0.0);

            for (Eigen::Index inner = 0; inner < left.cols; ++inner)
            {
                const F1Interval product = F1IntervalMul(left.At(row, inner), right.At(inner, col));

                if (inner == 0)
                {
                    sum = product;
                } else
                {
                    sum = F1IntervalAdd(sum, product);
                }
            }

            result.At(row, col) = sum;
        }
    }

    return result;
}

F1Interval SubtractIdentityEntry(const F1Interval& entry, Eigen::Index row, Eigen::Index col) {
    return F1IntervalSub(entry, F1PointInterval(row == col ? 1.0 : 0.0));
}

double ResidualFrobeniusUpper(const IntervalMatrix& matrix) noexcept {
    double sumSquares = 0.0;

    for (Eigen::Index row = 0; row < matrix.rows; ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols; ++col)
        {
            const F1Interval residual = SubtractIdentityEntry(matrix.At(row, col), row, col);
            const double magnitude = F1IntervalAbsUpper(residual);

            if (!std::isfinite(magnitude))
            {
                return std::numeric_limits<double>::infinity();
            }

            sumSquares = F1UpAdd(sumSquares, F1UpMul(magnitude, magnitude));
        }
    }

    return F1UpSqrt(sumSquares);
}

double DifferenceFrobeniusUpper(const IntervalMatrix& left, const IntervalMatrix& right) noexcept {
    if (left.rows != right.rows || left.cols != right.cols)
    {
        return std::numeric_limits<double>::infinity();
    }

    double sumSquares = 0.0;

    for (Eigen::Index row = 0; row < left.rows; ++row)
    {
        for (Eigen::Index col = 0; col < left.cols; ++col)
        {
            const F1Interval difference = F1IntervalSub(left.At(row, col), right.At(row, col));
            const double magnitude = F1IntervalAbsUpper(difference);

            if (!std::isfinite(magnitude))
            {
                return std::numeric_limits<double>::infinity();
            }

            sumSquares = F1UpAdd(sumSquares, F1UpMul(magnitude, magnitude));
        }
    }

    return F1UpSqrt(sumSquares);
}

double MatrixFrobeniusUpper(const Eigen::MatrixXd& matrix) noexcept {
    double sumSquares = 0.0;

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        {
            const double magnitude = std::abs(matrix(row, col));

            if (!std::isfinite(magnitude))
            {
                return std::numeric_limits<double>::infinity();
            }

            sumSquares = F1UpAdd(sumSquares, F1UpMul(magnitude, magnitude));
        }
    }

    return F1UpSqrt(sumSquares);
}

bool MatrixFinite(const Eigen::MatrixXd& matrix) noexcept {
    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        {
            if (!std::isfinite(matrix(row, col)))
            {
                return false;
            }
        }
    }

    return true;
}

bool MatrixFiniteNonnegativeRadius(const Eigen::MatrixXd& radius) noexcept {
    for (Eigen::Index row = 0; row < radius.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < radius.cols(); ++col)
        {
            if (!FiniteNonnegative(radius(row, col)))
            {
                return false;
            }
        }
    }

    return true;
}

bool SquareFinite(const Eigen::MatrixXd& matrix) noexcept {
    return matrix.rows() > 0 && matrix.rows() == matrix.cols() && MatrixFinite(matrix);
}

double FactorInverseFrobeniusUpper(const Eigen::MatrixXd& factor) noexcept {
    const Eigen::Index n = factor.rows();
    std::vector<double> magnitudes(static_cast<std::size_t>(n * n), 0.0);

    for (Eigen::Index column = 0; column < n; ++column)
    {
        for (Eigen::Index row = 0; row < n; ++row)
        {
            double numerator = row == column ? 1.0 : 0.0;

            for (Eigen::Index inner = 0; inner < row; ++inner)
            {
                numerator =
                    F1UpAdd(numerator,
                            F1UpMul(std::abs(factor(row, inner)),
                                    magnitudes[static_cast<std::size_t>(inner * n + column)]));
            }

            const double diagonal = std::abs(factor(row, row));

            if (!(diagonal > 0.0) || !std::isfinite(diagonal))
            {
                return std::numeric_limits<double>::infinity();
            }

            const double value = UpDivide(numerator, diagonal);

            if (!std::isfinite(value))
            {
                return std::numeric_limits<double>::infinity();
            }

            magnitudes[static_cast<std::size_t>(row * n + column)] = value;
        }
    }

    double sumSquares = 0.0;

    for (const double value : magnitudes)
    {
        sumSquares = F1UpAdd(sumSquares, F1UpMul(value, value));
    }

    return F1UpSqrt(sumSquares);
}

Eigen::MatrixXd SymmetricPart(const Eigen::MatrixXd& matrix) {
    return 0.5 * (matrix + matrix.transpose());
}

bool EigenInverseSquareRootCandidate(const Eigen::MatrixXd& matrix, Eigen::MatrixXd& out) {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);

    if (solver.info() != Eigen::Success)
    {
        return false;
    }

    const Eigen::VectorXd& eigenvalues = solver.eigenvalues();

    if (!(eigenvalues.minCoeff() > 0.0) || !eigenvalues.allFinite())
    {
        return false;
    }

    const Eigen::VectorXd inverseRoots = eigenvalues.cwiseInverse().cwiseSqrt();
    out = solver.eigenvectors() * inverseRoots.asDiagonal() * solver.eigenvectors().transpose();
    return out.allFinite();
}

Eigen::MatrixXd RadiusFromIntervalBox(const Eigen::MatrixXd& midpoint, const IntervalMatrix& box) {
    Eigen::MatrixXd radius(midpoint.rows(), midpoint.cols());

    for (Eigen::Index row = 0; row < midpoint.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < midpoint.cols(); ++col)
        {
            const F1Interval& entry = box.At(row, col);

            if (!F1IntervalFinite(entry))
            {
                radius(row, col) = std::numeric_limits<double>::infinity();
                continue;
            }

            const double toLower = AbsDiffUpper(midpoint(row, col), entry.lo);
            const double toUpper = AbsDiffUpper(midpoint(row, col), entry.hi);
            radius(row, col) = std::max(toLower, toUpper);
        }
    }

    return radius;
}

Eigen::MatrixXd LowerTriangular(const Eigen::MatrixXd& matrix) {
    Eigen::MatrixXd lower = matrix;

    for (Eigen::Index row = 0; row < lower.rows(); ++row)
    {
        for (Eigen::Index col = row + 1; col < lower.cols(); ++col)
        {
            lower(row, col) = 0.0;
        }
    }

    return lower;
}

} // namespace

F1Interval F1PointInterval(double value) noexcept {
    return {value, value};
}

bool F1IntervalFinite(const F1Interval& interval) noexcept {
    return std::isfinite(interval.lo) && std::isfinite(interval.hi) && interval.lo <= interval.hi;
}

F1Interval F1IntervalAdd(const F1Interval& left, const F1Interval& right) noexcept {
    if (!F1IntervalFinite(left) || !F1IntervalFinite(right))
    {
        return WholeInterval();
    }

    const double lowerSum = left.lo + right.lo;
    const double upperSum = left.hi + right.hi;
    const double lower =
        lowerSum == 0.0 && left.lo >= 0.0 && right.lo >= 0.0 ? 0.0 : NextDown(lowerSum);
    const double upper =
        upperSum == 0.0 && left.hi <= 0.0 && right.hi <= 0.0 ? 0.0 : NextUp(upperSum);

    if (!std::isfinite(lower) || !std::isfinite(upper))
    {
        return WholeInterval();
    }

    return {lower, upper};
}

F1Interval F1IntervalSub(const F1Interval& left, const F1Interval& right) noexcept {
    if (!F1IntervalFinite(left) || !F1IntervalFinite(right))
    {
        return WholeInterval();
    }

    const double lower = NextDown(left.lo - right.hi);
    const double upper = NextUp(left.hi - right.lo);

    if (!std::isfinite(lower) || !std::isfinite(upper))
    {
        return WholeInterval();
    }

    return {lower, upper};
}

F1Interval F1IntervalMul(const F1Interval& left, const F1Interval& right) noexcept {
    if (!F1IntervalFinite(left) || !F1IntervalFinite(right))
    {
        return WholeInterval();
    }

    if ((left.lo == 0.0 && left.hi == 0.0) || (right.lo == 0.0 && right.hi == 0.0))
    {
        return {0.0, 0.0};
    }

    const std::array<double, 4> products{
        left.lo * right.lo, left.lo * right.hi, left.hi * right.lo, left.hi * right.hi};

    for (const double product : products)
    {
        if (!std::isfinite(product))
        {
            return WholeInterval();
        }
    }

    double minimumProduct = products[0];
    double maximumProduct = products[0];

    for (const double product : products)
    {
        minimumProduct = std::min(minimumProduct, product);
        maximumProduct = std::max(maximumProduct, product);
    }

    const double lower = NextDown(minimumProduct);
    const double upper = NextUp(maximumProduct);

    if (!std::isfinite(lower) || !std::isfinite(upper))
    {
        return WholeInterval();
    }

    return {lower, upper};
}

F1Interval F1IntervalSquare(const F1Interval& value) noexcept {
    if (!F1IntervalFinite(value))
    {
        return WholeInterval();
    }

    if (value.lo == 0.0 && value.hi == 0.0)
    {
        return {0.0, 0.0};
    }

    if (value.lo > 0.0 || value.hi < 0.0)
    {
        return F1IntervalMul(value, value);
    }

    const double magnitude = std::max(std::abs(value.lo), std::abs(value.hi));
    const double upper = NextUp(magnitude * magnitude);

    if (!std::isfinite(upper))
    {
        return {0.0, std::numeric_limits<double>::infinity()};
    }

    return {0.0, upper};
}

double F1IntervalAbsUpper(const F1Interval& value) noexcept {
    if (!F1IntervalFinite(value))
    {
        return std::numeric_limits<double>::infinity();
    }

    return std::max(std::abs(value.lo), std::abs(value.hi));
}

qcx::Result<VerifiedSpdCertificate> CertifyPositiveDefinite(const Eigen::MatrixXd& midpoint,
                                                            const Eigen::MatrixXd& entryRadius) {
    if (!SquareFinite(midpoint) || entryRadius.rows() != midpoint.rows() ||
        entryRadius.cols() != midpoint.cols() || !MatrixFiniteNonnegativeRadius(entryRadius))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1OverlapNotPositive,
            "F1 enclosure: the represented SPD midpoint or its entry radii are invalid"));
    }

    const Eigen::Index n = midpoint.rows();
    const Eigen::MatrixXd storedSym = SymmetricPart(midpoint);
    const Eigen::LLT<Eigen::MatrixXd> cholesky(storedSym);

    if (cholesky.info() != Eigen::Success)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1OverlapNotPositive,
            "F1 enclosure: the represented SPD midpoint failed the Cholesky candidate"));
    }

    const Eigen::MatrixXd factor = LowerTriangular(cholesky.matrixL());

    for (Eigen::Index row = 0; row < n; ++row)
    {
        if (!(factor(row, row) > 0.0) || !std::isfinite(factor(row, row)))
        {
            return std::unexpected(qcx::Refuse(
                refusal::kF1OverlapNotPositive,
                "F1 enclosure: the Cholesky candidate has a non-positive or non-finite pivot"));
        }

        for (Eigen::Index col = 0; col <= row; ++col)
        {
            if (!std::isfinite(factor(row, col)))
            {
                return std::unexpected(
                    qcx::Refuse(refusal::kF1OverlapNotPositive,
                                "F1 enclosure: the Cholesky candidate has non-finite entries"));
            }
        }
    }

    const double inverseFactorUpper = FactorInverseFrobeniusUpper(factor);

    if (!std::isfinite(inverseFactorUpper) || !(inverseFactorUpper > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1OverlapNotPositive,
            "F1 enclosure: the Cholesky candidate inverse norm is not finite and positive"));
    }

    IntervalMatrix symmetricExact(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            const F1Interval forward = EntryBox(midpoint(row, col), entryRadius(row, col));
            const F1Interval backward = EntryBox(midpoint(col, row), entryRadius(col, row));
            symmetricExact.At(row, col) =
                F1IntervalMul(F1PointInterval(0.5), F1IntervalAdd(forward, backward));
        }
    }

    const IntervalMatrix factorIntervals = PointMatrix(factor);
    const IntervalMatrix factorProduct =
        MultiplyIntervals(factorIntervals, TransposeIntervals(factorIntervals));
    const double residualUpper = DifferenceFrobeniusUpper(symmetricExact, factorProduct);

    if (!std::isfinite(residualUpper))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: the Cholesky residual bound is non-finite"));
    }

    const double inverseSquared = F1UpMul(inverseFactorUpper, inverseFactorUpper);

    if (!std::isfinite(inverseSquared) || !(inverseSquared > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1OverlapNotPositive,
            "F1 enclosure: the inverse Cholesky norm bound is not finite and positive"));
    }

    const double lower = NextDown(NextDown(1.0 / inverseSquared) - residualUpper);

    if (!std::isfinite(lower) || !(lower > 0.0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: the lambda_min(S) lower bound is not strictly positive"));
    }

    VerifiedSpdCertificate certificate;
    certificate.lambdaMinLower = lower;
    certificate.factorResidualFrobeniusUpper = residualUpper;
    certificate.factorInverseFrobeniusUpper = inverseFactorUpper;
    certificate.factor = factor;
    return certificate;
}

qcx::Result<InverseSqrtCertificate> CertifyInverseSquareRoot(const Eigen::MatrixXd& overlapMidpoint,
                                                             const Eigen::MatrixXd& overlapRadius,
                                                             const Eigen::MatrixXd& xHat) {
    if (!SquareFinite(xHat) || xHat.rows() != overlapMidpoint.rows())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the candidate inverse square root has an invalid shape or entries"));
    }

    auto overlap = CertifyPositiveDefinite(overlapMidpoint, overlapRadius);

    if (!overlap.has_value())
    {
        return std::unexpected(overlap.error());
    }

    const Eigen::MatrixXd symmetricX = SymmetricPart(xHat);

    if (!MatrixFinite(symmetricX))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the symmetrised inverse-square-root candidate is non-finite"));
    }

    auto xPositive = CertifyPositiveDefinite(
        symmetricX, Eigen::MatrixXd::Zero(symmetricX.rows(), symmetricX.cols()));

    if (!xPositive.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the symmetrised candidate inverse square root is not verified "
            "positive definite"));
    }

    double symmetrisationSquares = 0.0;

    for (Eigen::Index row = 0; row < xHat.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < xHat.cols(); ++col)
        {
            const double difference = AbsDiffUpper(xHat(row, col), symmetricX(row, col));
            symmetrisationSquares = F1UpAdd(symmetrisationSquares, F1UpMul(difference, difference));
        }
    }

    const double symmetrisationError = F1UpSqrt(symmetrisationSquares);

    if (!std::isfinite(symmetrisationError))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                        "F1 enclosure: the inverse-square-root half-step error is non-finite"));
    }

    const IntervalMatrix xIntervals = PointMatrix(symmetricX);
    const IntervalMatrix overlapIntervals = BoxMatrix(overlapMidpoint, overlapRadius);
    const IntervalMatrix xTimesOverlap = MultiplyIntervals(xIntervals, overlapIntervals);
    const IntervalMatrix residualMatrix = MultiplyIntervals(xTimesOverlap, xIntervals);
    const double residualUpper = ResidualFrobeniusUpper(residualMatrix);

    if (!std::isfinite(residualUpper))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                        "F1 enclosure: the inverse-square-root residual X S X - I is non-finite"));
    }

    const double normXUpper = MatrixFrobeniusUpper(symmetricX);
    const double normXSquared = F1UpMul(normXUpper, normXUpper);

    if (!std::isfinite(normXSquared) || !(normXSquared > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the inverse-square-root candidate norm is not finite and positive"));
    }

    const double spectralLowerFromX = NextDown(1.0 / normXSquared);
    const double spectralLower = std::min(overlap->lambdaMinLower, spectralLowerFromX);

    if (!std::isfinite(spectralLower) || !(spectralLower > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the spectral lower bound for the inverse-square-root Lipschitz "
            "formula is not strictly positive"));
    }

    const double inverseXUpper = UpDivide(1.0, xPositive->lambdaMinLower);

    if (!std::isfinite(inverseXUpper) || !(inverseXUpper > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the inverse of the candidate inverse square root has no finite norm "
            "bound"));
    }

    const double rootLower = NextDown(std::sqrt(spectralLower));
    const double spectralThreeHalvesLower = NextDown(spectralLower * rootLower);
    const double denominator = NextDown(2.0 * spectralThreeHalvesLower);

    if (!std::isfinite(denominator) || !(denominator > 0.0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                        "F1 enclosure: the inverse-square-root Lipschitz denominator is invalid"));
    }

    const double numerator = F1UpMul(F1UpMul(inverseXUpper, inverseXUpper), residualUpper);

    if (!std::isfinite(numerator))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the inverse-square-root residual propagation is non-finite"));
    }

    const double residualTerm = UpDivide(numerator, denominator);
    const double epsilonX = F1UpAdd(symmetrisationError, residualTerm);

    if (!std::isfinite(epsilonX))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                                           "F1 enclosure: epsilon_X is non-finite"));
    }

    InverseSqrtCertificate certificate;
    certificate.overlap = *overlap;
    certificate.inverseSquareRoot = symmetricX;
    certificate.residualFrobeniusUpper = residualUpper;
    certificate.inverseXNormUpper = inverseXUpper;
    certificate.epsilonXUpper = epsilonX;
    certificate.symmetrisationErrorUpper = symmetrisationError;
    return certificate;
}

qcx::Result<CertifiedOrbitalFrame> ReorthonormaliseFrame(const InverseSqrtCertificate& xCertificate,
                                                         const Eigen::MatrixXd& moVectorsOrth,
                                                         const Eigen::MatrixXd& overlapMidpoint,
                                                         const Eigen::MatrixXd& overlapRadius,
                                                         std::size_t occupied) {
    const Eigen::Index n = moVectorsOrth.rows();

    if (!SquareFinite(moVectorsOrth) || n < 2 || occupied == 0 ||
        static_cast<Eigen::Index>(occupied) >= n || xCertificate.inverseSquareRoot.rows() != n ||
        xCertificate.inverseSquareRoot.cols() != n || overlapMidpoint.rows() != n ||
        overlapMidpoint.cols() != n || overlapRadius.rows() != n || overlapRadius.cols() != n ||
        !MatrixFiniteNonnegativeRadius(overlapRadius) || !MatrixFinite(overlapMidpoint) ||
        !MatrixFinite(xCertificate.inverseSquareRoot))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the orbital-frame inputs have invalid shapes or entries"));
    }

    const IntervalMatrix uHatIntervals = PointMatrix(moVectorsOrth);
    const IntervalMatrix gramUIntervals =
        MultiplyIntervals(TransposeIntervals(uHatIntervals), uHatIntervals);
    const Eigen::MatrixXd gramUMidpoint = moVectorsOrth.transpose() * moVectorsOrth;
    const Eigen::MatrixXd gramURadius = RadiusFromIntervalBox(gramUMidpoint, gramUIntervals);

    if (!MatrixFinite(gramUMidpoint) || !MatrixFiniteNonnegativeRadius(gramURadius))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the Euclidean MO Gram matrix is not finite"));
    }

    Eigen::MatrixXd yHat;

    if (!EigenInverseSquareRootCandidate(gramUMidpoint, yHat))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the Euclidean MO Gram matrix has no positive-definite "
                        "inverse-square-root candidate"));
    }

    auto yCertificate = CertifyInverseSquareRoot(gramUMidpoint, gramURadius, yHat);

    if (!yCertificate.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1FrameNotOrthonormal,
            "F1 enclosure: the Euclidean MO Gram inverse square root is not verified: " +
                yCertificate.error().message));
    }

    const Eigen::MatrixXd uCorrected = moVectorsOrth * yCertificate->inverseSquareRoot;
    const Eigen::MatrixXd c0 = xCertificate.inverseSquareRoot * uCorrected;

    if (!MatrixFinite(uCorrected) || !MatrixFinite(c0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the Euclidean-orthonormal MO frame is non-finite"));
    }

    const IntervalMatrix c0Intervals = PointMatrix(c0);
    const IntervalMatrix overlapIntervals = BoxMatrix(overlapMidpoint, overlapRadius);
    const IntervalMatrix gramCIntervals = MultiplyIntervals(
        TransposeIntervals(c0Intervals), MultiplyIntervals(overlapIntervals, c0Intervals));
    const Eigen::MatrixXd gramCMidpoint = c0.transpose() * overlapMidpoint * c0;
    const Eigen::MatrixXd gramCRadius = RadiusFromIntervalBox(gramCMidpoint, gramCIntervals);

    if (!MatrixFinite(gramCMidpoint) || !MatrixFiniteNonnegativeRadius(gramCRadius))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                                           "F1 enclosure: the S-metric Gram matrix is not finite"));
    }

    Eigen::MatrixXd zHat;

    if (!EigenInverseSquareRootCandidate(gramCMidpoint, zHat))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the S-metric Gram matrix has no positive-definite "
                        "inverse-square-root candidate"));
    }

    auto zCertificate = CertifyInverseSquareRoot(gramCMidpoint, gramCRadius, zHat);

    if (!zCertificate.has_value())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the S-metric Gram inverse square root is not verified: " +
                            zCertificate.error().message));
    }

    const Eigen::MatrixXd cFrame = c0 * zCertificate->inverseSquareRoot;
    const Eigen::MatrixXd uFinal = uCorrected * zCertificate->inverseSquareRoot;

    if (!MatrixFinite(cFrame) || !MatrixFinite(uFinal))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the corrected S-metric frame is non-finite"));
    }

    const IntervalMatrix uFinalIntervals = PointMatrix(uFinal);
    const double orthonormalGramResidual = ResidualFrobeniusUpper(
        MultiplyIntervals(TransposeIntervals(uFinalIntervals), uFinalIntervals));

    if (!std::isfinite(orthonormalGramResidual) || orthonormalGramResidual > kFrameResidualCeiling)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1FrameNotOrthonormal,
            "F1 enclosure: the Euclidean frame orthonormality residual exceeds the ceiling"));
    }

    const IntervalMatrix cFrameIntervals = PointMatrix(cFrame);
    const double orthonormalityResidual = ResidualFrobeniusUpper(MultiplyIntervals(
        TransposeIntervals(cFrameIntervals), MultiplyIntervals(overlapIntervals, cFrameIntervals)));

    if (!std::isfinite(orthonormalityResidual) || orthonormalityResidual > kFrameResidualCeiling)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1FrameNotOrthonormal,
            "F1 enclosure: the S-metric frame orthonormality residual exceeds the ceiling"));
    }

    double correctionSquares = 0.0;

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            const double difference = AbsDiffUpper(cFrame(row, col), c0(row, col));

            if (!std::isfinite(difference))
            {
                return std::unexpected(
                    qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                                "F1 enclosure: the frame correction bound is non-finite"));
            }

            correctionSquares = F1UpAdd(correctionSquares, F1UpMul(difference, difference));
        }
    }

    const double frameCorrection = F1UpSqrt(correctionSquares);
    const Eigen::MatrixXd cOccupied = cFrame.leftCols(static_cast<Eigen::Index>(occupied));
    const IntervalMatrix cOccupiedIntervals = PointMatrix(cOccupied);
    const IntervalMatrix projector =
        MultiplyIntervals(cOccupiedIntervals, TransposeIntervals(cOccupiedIntervals));
    const IntervalMatrix projectorS = MultiplyIntervals(projector, overlapIntervals);
    const IntervalMatrix projectorPSP = MultiplyIntervals(projectorS, projector);
    const double projectorIdempotency = DifferenceFrobeniusUpper(projectorPSP, projector);
    const double projectorSymmetry =
        DifferenceFrobeniusUpper(projector, TransposeIntervals(projector));
    const double projectorResidual = std::max(projectorIdempotency, projectorSymmetry);

    if (!std::isfinite(frameCorrection) || !std::isfinite(projectorResidual))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the occupied projector residual is non-finite"));
    }

    CertifiedOrbitalFrame frame;
    frame.orthonormalBasis = uFinal;
    frame.coefficientsAo = cFrame;
    frame.occupiedProjectorAo = cOccupied * cOccupied.transpose();
    frame.frameCorrectionUpper = frameCorrection;
    frame.orthonormalGramResidualUpper = orthonormalGramResidual;
    frame.orthonormalityResidualUpper = orthonormalityResidual;
    frame.occupiedProjectorResidualUpper = projectorResidual;
    frame.occupied = occupied;
    return frame;
}

qcx::Result<double> CertifyOccupiedGapLower(const Eigen::VectorXd& orbitalEnergies,
                                            std::size_t occupied) {
    if (orbitalEnergies.size() < 2 || occupied == 0 ||
        occupied >= static_cast<std::size_t>(orbitalEnergies.size()) ||
        !orbitalEnergies.allFinite())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OccupiedGapUnresolved,
                        "F1 enclosure: the represented one-electron eigenvalues do not define an "
                        "occupied/virtual partition"));
    }

    const Eigen::Index occ = static_cast<Eigen::Index>(occupied);
    double highestOccupied = -std::numeric_limits<double>::infinity();
    double lowestVirtual = std::numeric_limits<double>::infinity();

    for (Eigen::Index index = 0; index < orbitalEnergies.size(); ++index)
    {
        if (index < occ)
        {
            highestOccupied = std::max(highestOccupied, orbitalEnergies(index));
        } else
        {
            lowestVirtual = std::min(lowestVirtual, orbitalEnergies(index));
        }
    }

    const F1Interval gap =
        F1IntervalSub(F1PointInterval(lowestVirtual), F1PointInterval(highestOccupied));

    if (!F1IntervalFinite(gap) || !(gap.lo > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1OccupiedGapUnresolved,
            "F1 enclosure: the occupied-virtual energy gap is not separated from zero"));
    }

    return gap.lo;
}

qcx::Result<AoPointEnclosure> EvaluateGradientsEnclosed(const qcx::grid::AoEvaluator& evaluator,
                                                        const std::array<double, 3>& pointBohr,
                                                        AoBoundDomain domain) {
    if (!std::isfinite(pointBohr[0]) || !std::isfinite(pointBohr[1]) ||
        !std::isfinite(pointBohr[2]))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1AoEnclosureUnavailable,
                                           "F1 enclosure: the AO evaluation point is non-finite"));
    }

    if (domain != AoBoundDomain::kRepresentedFp64Output)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1AoEnclosureUnavailable,
            "F1 enclosure: the exact-Gaussian AO interval evaluator is not implemented"));
    }

    const std::size_t count = evaluator.AOCount();
    std::vector<double> values(count, 0.0);
    std::vector<double> gradients(3 * count, 0.0);
    evaluator.EvaluateGradients(pointBohr, values, gradients);

    AoPointEnclosure enclosure;
    enclosure.values.resize(count);
    enclosure.gradients.resize(count);

    for (std::size_t mu = 0; mu < count; ++mu)
    {
        if (!std::isfinite(values[mu]))
        {
            return std::unexpected(
                qcx::Refuse(refusal::kF1AoEnclosureUnavailable,
                            "F1 enclosure: a represented AO value is non-finite"));
        }

        enclosure.values[mu] = F1PointInterval(values[mu]);

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const double gradient = gradients[3 * mu + axis];

            if (!std::isfinite(gradient))
            {
                return std::unexpected(
                    qcx::Refuse(refusal::kF1AoEnclosureUnavailable,
                                "F1 enclosure: a represented AO gradient is non-finite"));
            }

            enclosure.gradients[mu][axis] = F1PointInterval(gradient);
        }
    }

    return enclosure;
}

qcx::Result<DensitySigmaBox> ContractDensitySigmaBox(const CertifiedOrbitalFrame& frame,
                                                     std::size_t occupied,
                                                     const AoPointEnclosure& ao) {
    const Eigen::Index n = frame.coefficientsAo.rows();

    if (!SquareFinite(frame.coefficientsAo) || occupied == 0 ||
        occupied > static_cast<std::size_t>(n) || ao.values.size() != static_cast<std::size_t>(n) ||
        ao.gradients.size() != static_cast<std::size_t>(n))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1DensityBoxInvalid,
            "F1 enclosure: the density contraction received invalid frame or AO shapes"));
    }

    for (std::size_t mu = 0; mu < ao.values.size(); ++mu)
    {
        if (!F1IntervalFinite(ao.values[mu]))
        {
            return std::unexpected(qcx::Refuse(refusal::kF1DensityBoxInvalid,
                                               "F1 enclosure: an AO value interval is non-finite"));
        }

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            if (!F1IntervalFinite(ao.gradients[mu][axis]))
            {
                return std::unexpected(
                    qcx::Refuse(refusal::kF1DensityBoxInvalid,
                                "F1 enclosure: an AO gradient interval is non-finite"));
            }
        }
    }

    bool allZeroValues = true;

    for (const F1Interval& value : ao.values)
    {
        if (value.lo != 0.0 || value.hi != 0.0)
        {
            allZeroValues = false;
            break;
        }
    }

    DensitySigmaBox box;

    if (allZeroValues)
    {
        box.rho = F1PointInterval(0.0);
        box.gradRho = {F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};
        box.sigma = F1PointInterval(0.0);
        box.exactZeroAoVector = true;
        return box;
    }

    F1Interval rho = F1PointInterval(0.0);
    std::array<F1Interval, 3> gradRho{
        F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};
    const Eigen::Index occ = static_cast<Eigen::Index>(occupied);

    for (Eigen::Index orbital = 0; orbital < occ; ++orbital)
    {
        F1Interval valueProjection = F1PointInterval(0.0);
        std::array<F1Interval, 3> gradientProjection{
            F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};

        for (Eigen::Index mu = 0; mu < n; ++mu)
        {
            const F1Interval coefficient = F1PointInterval(frame.coefficientsAo(mu, orbital));
            valueProjection =
                F1IntervalAdd(valueProjection,
                              F1IntervalMul(coefficient, ao.values[static_cast<std::size_t>(mu)]));

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                gradientProjection[axis] = F1IntervalAdd(
                    gradientProjection[axis],
                    F1IntervalMul(coefficient, ao.gradients[static_cast<std::size_t>(mu)][axis]));
            }
        }

        rho = F1IntervalAdd(rho,
                            F1IntervalMul(F1PointInterval(2.0), F1IntervalSquare(valueProjection)));

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            gradRho[axis] = F1IntervalAdd(
                gradRho[axis],
                F1IntervalMul(F1PointInterval(4.0),
                              F1IntervalMul(valueProjection, gradientProjection[axis])));
        }
    }

    F1Interval sigma = F1PointInterval(0.0);

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        sigma = F1IntervalAdd(sigma, F1IntervalSquare(gradRho[axis]));
    }

    if (!F1IntervalFinite(rho) || !F1IntervalFinite(sigma) || sigma.lo < 0.0)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1DensityBoxInvalid,
                        "F1 enclosure: the density or sigma box is non-finite or sign-invalid"));
    }

    if (!(rho.lo > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1AoLowDensityUnresolved,
            "F1 enclosure: a nonzero AO vector yields a density box that touches zero"));
    }

    box.rho = rho;
    box.gradRho = gradRho;
    box.sigma = sigma;
    box.exactZeroAoVector = false;
    box.occupiedTerms = occupied;
    return box;
}

} // namespace qcx::properties::internal
