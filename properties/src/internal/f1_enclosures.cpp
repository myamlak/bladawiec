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
// A sanity bound on the interval frame residual width, not an accuracy claim:
// the entrywise X certificate radius can make the S-metric residual enclosure
// ~1e-5 on the water 6-31G fixture. The actual proof is that every residual
// component interval contains zero and that the bound is finite.
constexpr double kFrameResidualCeiling = 1e-2;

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

    if (radius == 0.0)
    {
        return {midpoint, midpoint};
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

double FrobeniusAbsUpper(const IntervalMatrix& matrix) noexcept {
    double sumSquares = 0.0;

    for (const F1Interval& entry : matrix.entries)
    {
        const double magnitude = F1IntervalAbsUpper(entry);

        if (!std::isfinite(magnitude))
        {
            return std::numeric_limits<double>::infinity();
        }

        sumSquares = F1UpAdd(sumSquares, F1UpMul(magnitude, magnitude));
    }

    return F1UpSqrt(sumSquares);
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

bool IsExactlySymmetric(const Eigen::MatrixXd& matrix) noexcept {
    if (!SquareFinite(matrix))
    {
        return false;
    }

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index col = row + 1; col < matrix.cols(); ++col)
        {
            if (matrix(row, col) != matrix(col, row))
            {
                return false;
            }
        }
    }

    return true;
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

F1Interval IntervalSqrt(const F1Interval& value) noexcept {
    if (!F1IntervalFinite(value) || value.lo < 0.0)
    {
        return WholeInterval();
    }

    if (value.lo == 0.0 && value.hi == 0.0)
    {
        return F1PointInterval(0.0);
    }

    const double lower = value.lo <= 0.0 ? 0.0 : std::max(0.0, NextDown(std::sqrt(value.lo)));
    const double upper = NextUp(std::sqrt(value.hi));

    if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper)
    {
        return WholeInterval();
    }

    return {lower, upper};
}

F1Interval IntervalDiv(const F1Interval& numerator, const F1Interval& denominator) noexcept {
    if (!F1IntervalFinite(numerator) || !F1IntervalFinite(denominator) ||
        (denominator.lo <= 0.0 && denominator.hi >= 0.0))
    {
        return WholeInterval();
    }

    const double lowerReciprocal = NextDown(1.0 / denominator.hi);
    const double upperReciprocal = NextUp(1.0 / denominator.lo);

    if (!std::isfinite(lowerReciprocal) || !std::isfinite(upperReciprocal))
    {
        return WholeInterval();
    }

    return F1IntervalMul(numerator, {lowerReciprocal, upperReciprocal});
}

bool IntervalMatrixFinite(const IntervalMatrix& matrix) noexcept {
    for (const F1Interval& entry : matrix.entries)
    {
        if (!F1IntervalFinite(entry))
        {
            return false;
        }
    }

    return true;
}

bool IntervalMatrixContainsZero(const IntervalMatrix& matrix) noexcept {
    for (const F1Interval& entry : matrix.entries)
    {
        if (!F1IntervalFinite(entry) || !(entry.lo <= 0.0 && entry.hi >= 0.0))
        {
            return false;
        }
    }

    return true;
}

bool IntervalCholesky(const IntervalMatrix& gram, IntervalMatrix& lower) {
    if (gram.rows != gram.cols || gram.rows <= 0 || !IntervalMatrixFinite(gram))
    {
        return false;
    }

    const Eigen::Index n = gram.rows;
    lower = IntervalMatrix(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            lower.At(row, col) = F1PointInterval(0.0);
        }
    }

    for (Eigen::Index row = 0; row < n; ++row)
    {
        F1Interval pivot = gram.At(row, row);

        for (Eigen::Index inner = 0; inner < row; ++inner)
        {
            pivot = F1IntervalSub(pivot, F1IntervalSquare(lower.At(row, inner)));
        }

        if (!F1IntervalFinite(pivot) || !(pivot.lo > 0.0))
        {
            return false;
        }

        lower.At(row, row) = IntervalSqrt(pivot);

        if (!F1IntervalFinite(lower.At(row, row)) || !(lower.At(row, row).lo > 0.0))
        {
            return false;
        }

        for (Eigen::Index target = row + 1; target < n; ++target)
        {
            F1Interval value = gram.At(target, row);

            for (Eigen::Index inner = 0; inner < row; ++inner)
            {
                value = F1IntervalSub(value,
                                      F1IntervalMul(lower.At(target, inner), lower.At(row, inner)));
            }

            lower.At(target, row) = IntervalDiv(value, lower.At(row, row));

            if (!F1IntervalFinite(lower.At(target, row)))
            {
                return false;
            }
        }
    }

    return true;
}

IntervalMatrix ForwardSolveRows(const IntervalMatrix& lower, const IntervalMatrix& rows) {
    if (lower.rows != lower.cols || rows.cols != lower.rows || rows.rows <= 0)
    {
        return {};
    }

    const Eigen::Index n = lower.rows;
    const Eigen::Index rowCount = rows.rows;
    IntervalMatrix solution(rowCount, n);

    for (Eigen::Index row = 0; row < rowCount; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            F1Interval value = rows.At(row, col);

            for (Eigen::Index inner = 0; inner < col; ++inner)
            {
                value = F1IntervalSub(value,
                                      F1IntervalMul(lower.At(col, inner), solution.At(row, inner)));
            }

            solution.At(row, col) = IntervalDiv(value, lower.At(col, col));
        }
    }

    return solution;
}

Eigen::MatrixXd IntervalMidpoints(const IntervalMatrix& matrix) {
    Eigen::MatrixXd result(matrix.rows, matrix.cols);

    for (Eigen::Index row = 0; row < matrix.rows; ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols; ++col)
        {
            const F1Interval& entry = matrix.At(row, col);
            result(row, col) = 0.5 * entry.lo + 0.5 * entry.hi;
        }
    }

    return result;
}

IntervalMatrix F1IntervalSubMatrix(const IntervalMatrix& left, const IntervalMatrix& right) {
    IntervalMatrix result(left.rows, left.cols);

    for (Eigen::Index row = 0; row < left.rows; ++row)
    {
        for (Eigen::Index col = 0; col < left.cols; ++col)
        {
            result.At(row, col) = F1IntervalSub(left.At(row, col), right.At(row, col));
        }
    }

    return result;
}

IntervalMatrix IdentityMatrix(Eigen::Index n) {
    IntervalMatrix result(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            result.At(row, col) = F1PointInterval(row == col ? 1.0 : 0.0);
        }
    }

    return result;
}

qcx::Result<VerifiedSpdCertificate> CertifySpdEnclosure(const IntervalMatrix& a,
                                                        const Eigen::MatrixXd& factorCandidate) {
    if (a.rows <= 0 || a.rows != a.cols || !IntervalMatrixFinite(a) ||
        factorCandidate.rows() != a.rows || factorCandidate.cols() != a.cols ||
        !factorCandidate.allFinite())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: invalid SPD interval matrix or Cholesky candidate"));
    }

    const IntervalMatrix lowerIntervals = PointMatrix(factorCandidate);
    const IntervalMatrix factorProduct =
        MultiplyIntervals(lowerIntervals, TransposeIntervals(lowerIntervals));
    const double factorResidual = DifferenceFrobeniusUpper(a, factorProduct);

    if (!std::isfinite(factorResidual))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: the Cholesky residual bound is not finite"));
    }

    const Eigen::MatrixXd inverseCandidate =
        factorCandidate.template triangularView<Eigen::Lower>().solve(
            Eigen::MatrixXd::Identity(a.rows, a.cols));

    if (!inverseCandidate.allFinite())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: the inverse Cholesky candidate is not finite"));
    }

    const IntervalMatrix inverseProduct =
        MultiplyIntervals(lowerIntervals, PointMatrix(inverseCandidate));
    const double inverseResidual = DifferenceFrobeniusUpper(IdentityMatrix(a.rows), inverseProduct);
    const double inverseCandidateNorm = MatrixFrobeniusUpper(inverseCandidate);

    if (!std::isfinite(inverseResidual) || !std::isfinite(inverseCandidateNorm) ||
        !(inverseResidual < 1.0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: the Neumann inverse-factor residual is not below one"));
    }

    const double denominatorLower = NextDown(1.0 - inverseResidual);

    if (!(denominatorLower > 0.0) || !std::isfinite(denominatorLower))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: the inverse-factor denominator is not positive"));
    }

    const double inverseLowerFactorUpper = UpDivide(inverseCandidateNorm, denominatorLower);
    const double inverseFactorSquared = F1UpMul(inverseLowerFactorUpper, inverseLowerFactorUpper);

    if (!std::isfinite(inverseFactorSquared) || !(inverseFactorSquared > 0.0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: the inverse-factor norm bound is not finite and positive"));
    }

    const double choleskyEigenvalueLower = NextDown(1.0 / inverseFactorSquared);
    const double lambdaLower = NextDown(choleskyEigenvalueLower - factorResidual);

    if (!std::isfinite(lambdaLower) || !(lambdaLower > 0.0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: the lambda_min(S) lower bound is not strictly positive"));
    }

    VerifiedSpdCertificate certificate;
    certificate.lambdaMinLower = lambdaLower;
    certificate.factorResidualFrobeniusUpper = factorResidual;
    certificate.factorInverseFrobeniusUpper = inverseLowerFactorUpper;
    certificate.factor = factorCandidate;
    return certificate;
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
    if (!IsExactlySymmetric(midpoint) || entryRadius.rows() != midpoint.rows() ||
        entryRadius.cols() != midpoint.cols() || !MatrixFiniteNonnegativeRadius(entryRadius))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1OverlapNotPositive,
            "F1 enclosure: the represented SPD midpoint or its entry radii are invalid"));
    }

    const Eigen::Index n = midpoint.rows();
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

    const Eigen::LLT<Eigen::MatrixXd> cholesky(midpoint);

    if (cholesky.info() != Eigen::Success)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: Eigen reported a failed Cholesky candidate"));
    }

    const Eigen::MatrixXd factor = LowerTriangular(cholesky.matrixL());

    if (!factor.allFinite())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1OverlapNotPositive,
                        "F1 enclosure: Eigen produced no finite Cholesky candidate"));
    }

    return CertifySpdEnclosure(symmetricExact, factor);
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<InverseSqrtCertificate> CertifyInverseSquareRoot(const Eigen::MatrixXd& overlapMidpoint,
                                                             const Eigen::MatrixXd& overlapRadius,
                                                             const Eigen::MatrixXd& xHat) {
    auto overlap = CertifyPositiveDefinite(overlapMidpoint, overlapRadius);

    if (!overlap.has_value())
    {
        return std::unexpected(overlap.error());
    }

    const Eigen::Index n = overlapMidpoint.rows();

    if (!SquareFinite(xHat) || xHat.rows() != n || !MatrixFinite(xHat))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the candidate inverse square root has an invalid shape or entries"));
    }

    IntervalMatrix mIntervals(n, n);
    Eigen::MatrixXd m0(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = row; col < n; ++col)
        {
            const F1Interval exactAverage = F1IntervalMul(
                F1PointInterval(0.5),
                F1IntervalAdd(F1PointInterval(xHat(row, col)), F1PointInterval(xHat(col, row))));
            mIntervals.At(row, col) = exactAverage;
            mIntervals.At(col, row) = exactAverage;
            const double candidate = 0.5 * xHat(row, col) + 0.5 * xHat(col, row);
            m0(row, col) = candidate;
            m0(col, row) = candidate;
        }
    }

    if (!m0.allFinite())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                        "F1 enclosure: the symmetrised inverse-square-root candidate overflowed"));
    }

    const Eigen::LLT<Eigen::MatrixXd> mLlt(m0);

    if (mLlt.info() != Eigen::Success)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the symmetrised inverse-square-root candidate failed factorisation"));
    }

    const Eigen::MatrixXd mLower = LowerTriangular(mLlt.matrixL());

    if (!mLower.allFinite())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the symmetrised inverse-square-root candidate produced no finite "
            "Cholesky candidate"));
    }

    auto mSpd = CertifySpdEnclosure(mIntervals, mLower);

    if (!mSpd.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the symmetrised inverse-square-root candidate is not verified "
            "positive definite"));
    }

    const IntervalMatrix sIntervals = BoxMatrix(overlapMidpoint, overlapRadius);
    const IntervalMatrix residualIntervals = F1IntervalSubMatrix(
        MultiplyIntervals(MultiplyIntervals(mIntervals, sIntervals), mIntervals),
        IdentityMatrix(n));
    const double residualUpper = FrobeniusAbsUpper(residualIntervals);
    const double overlapNormUpper = FrobeniusAbsUpper(sIntervals);
    const double delta = F1UpMul(overlapNormUpper, residualUpper);

    if (!std::isfinite(delta) || !(delta < 1.0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                        "F1 enclosure: the inverse-square-root residual delta is not below one"));
    }

    const IntervalMatrix asymmetryIntervals = F1IntervalSubMatrix(PointMatrix(xHat), mIntervals);
    const double asymmetryUpper = FrobeniusAbsUpper(asymmetryIntervals);
    const double inverseMUpper = UpDivide(1.0, mSpd->lambdaMinLower);
    const double inverseSquaredUpper = F1UpMul(inverseMUpper, inverseMUpper);
    const double differenceUpper = F1UpMul(inverseSquaredUpper, residualUpper);
    const double normMUpper = FrobeniusAbsUpper(mIntervals);
    const double normMSquaredUpper = F1UpMul(normMUpper, normMUpper);

    if (!std::isfinite(differenceUpper) || !std::isfinite(inverseMUpper) ||
        !std::isfinite(normMSquaredUpper) || !(normMSquaredUpper > 0.0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                        "F1 enclosure: a required inverse-square-root norm enclosure is not "
                        "finite"));
    }

    // M^{-2} - S = M^{-1}(M S M - I) M^{-1}, so
    // ||M^{-2} - S||_2 <= ||M^{-1}||_2^2 ||M S M - I||_F. The inverse-square-root
    // map is operator-Lipschitz on SPD matrices with spectrum >= m:
    // ||A^{-1/2} - S^{-1/2}||_2 <= ||A - S||_2 / (2 m^{3/2}).
    const double spectralLowerFromM = NextDown(1.0 / normMSquaredUpper);
    const double spectralLower = std::min(overlap->lambdaMinLower, spectralLowerFromM);

    if (!std::isfinite(spectralLower) || !(spectralLower > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the inverse-square-root Lipschitz spectral lower bound is not "
            "strictly positive"));
    }

    const double rootLower = NextDown(std::sqrt(spectralLower));
    const double threeHalvesLower = NextDown(spectralLower * rootLower);
    const double denominatorLower = NextDown(2.0 * threeHalvesLower);

    if (!std::isfinite(denominatorLower) || !(denominatorLower > 0.0))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                        "F1 enclosure: the inverse-square-root Lipschitz denominator is invalid"));
    }

    const double epsilon = F1UpAdd(asymmetryUpper, UpDivide(differenceUpper, denominatorLower));
    const double skewProduct = F1UpMul(inverseMUpper, asymmetryUpper);

    if (!std::isfinite(epsilon) || !(skewProduct < 1.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: a required inverse-square-root norm enclosure is not finite or the "
            "candidate is not certified nonsingular"));
    }

    const double inverseDenominatorLower = NextDown(1.0 - skewProduct);

    if (!(inverseDenominatorLower > 0.0) || !std::isfinite(inverseDenominatorLower))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1InverseSqrtUnverified,
            "F1 enclosure: the inverse-square-root nonsingularity denominator is invalid"));
    }

    const double inverseXUpper = UpDivide(inverseMUpper, inverseDenominatorLower);

    if (!std::isfinite(inverseXUpper))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1InverseSqrtUnverified,
                        "F1 enclosure: the inverse-square-root norm bound is non-finite"));
    }

    InverseSqrtCertificate certificate;
    certificate.overlap = *overlap;
    certificate.inverseSquareRoot = m0;
    certificate.residualFrobeniusUpper = residualUpper;
    certificate.inverseXNormUpper = inverseXUpper;
    certificate.epsilonXUpper = epsilon;
    certificate.symmetrisationErrorUpper = asymmetryUpper;
    return certificate;
}

qcx::Result<OrbitalSeedEnclosure> EncloseOrthonormalSeed(const InverseSqrtCertificate& xCertificate,
                                                         const Eigen::MatrixXd& overlap,
                                                         const Eigen::MatrixXd& coefficients) {
    const Eigen::Index n = overlap.rows();

    if (!SquareFinite(overlap) || !SquareFinite(coefficients) || n < 1 ||
        coefficients.rows() != n || xCertificate.inverseSquareRoot.rows() != n ||
        xCertificate.inverseSquareRoot.cols() != n || !MatrixFinite(overlap) ||
        !MatrixFinite(coefficients) || !MatrixFinite(xCertificate.inverseSquareRoot) ||
        !std::isfinite(xCertificate.epsilonXUpper) || xCertificate.epsilonXUpper < 0.0)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the orthonormal seed enclosure inputs are invalid"));
    }

    Eigen::MatrixXd xRadius(n, n);
    xRadius.setConstant(xCertificate.epsilonXUpper);
    const IntervalMatrix xIntervals = BoxMatrix(xCertificate.inverseSquareRoot, xRadius);
    const IntervalMatrix sqrtIntervals = MultiplyIntervals(PointMatrix(overlap), xIntervals);
    const IntervalMatrix seedIntervals =
        MultiplyIntervals(sqrtIntervals, PointMatrix(coefficients));

    if (!IntervalMatrixFinite(sqrtIntervals) || !IntervalMatrixFinite(seedIntervals))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the orthonormal seed interval is non-finite"));
    }

    OrbitalSeedEnclosure enclosure;
    enclosure.midpoint = IntervalMidpoints(seedIntervals);
    enclosure.radius.resize(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            const F1Interval& entry = seedIntervals.At(row, col);
            const double midpoint = 0.5 * entry.lo + 0.5 * entry.hi;
            enclosure.radius(row, col) =
                std::max(AbsDiffUpper(midpoint, entry.lo), AbsDiffUpper(midpoint, entry.hi));
        }
    }

    if (!MatrixFiniteNonnegativeRadius(enclosure.radius))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                                           "F1 enclosure: the orthonormal seed radius is invalid"));
    }

    return enclosure;
}

qcx::Result<CertifiedOrbitalFrame> ReorthonormaliseFrame(const InverseSqrtCertificate& xCertificate,
                                                         const Eigen::MatrixXd& moVectorsOrth,
                                                         const Eigen::MatrixXd& overlapMidpoint,
                                                         const Eigen::MatrixXd& overlapRadius,
                                                         std::size_t occupied,
                                                         const Eigen::MatrixXd* moVectorsRadius) {
    const Eigen::Index n = moVectorsOrth.rows();

    if (!SquareFinite(moVectorsOrth) || n < 2 || occupied == 0 ||
        static_cast<Eigen::Index>(occupied) >= n || xCertificate.inverseSquareRoot.rows() != n ||
        xCertificate.inverseSquareRoot.cols() != n || overlapMidpoint.rows() != n ||
        overlapMidpoint.cols() != n || overlapRadius.rows() != n || overlapRadius.cols() != n ||
        !MatrixFiniteNonnegativeRadius(overlapRadius) || !MatrixFinite(overlapMidpoint) ||
        !MatrixFinite(xCertificate.inverseSquareRoot) ||
        (moVectorsRadius != nullptr &&
         (moVectorsRadius->rows() != n || moVectorsRadius->cols() != n ||
          !MatrixFiniteNonnegativeRadius(*moVectorsRadius))))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the orbital-frame inputs have invalid shapes or entries"));
    }

    // Full S-metric Cholesky-QR: C = X Uhat, G = C^T S C = L L^T, Q = C L^{-T}.
    // The upper-triangular L^{-T} preserves the occupied subspace (first
    // occupied columns of Q depend only on the first occupied columns of C).
    Eigen::MatrixXd xRadius(n, n);
    xRadius.setConstant(xCertificate.epsilonXUpper);

    if (!MatrixFiniteNonnegativeRadius(xRadius))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the overlap inverse-square-root error radius is invalid"));
    }

    const IntervalMatrix xIntervals = BoxMatrix(xCertificate.inverseSquareRoot, xRadius);
    Eigen::MatrixXd zeroSeedRadius(n, n);
    zeroSeedRadius.setZero();
    const IntervalMatrix seedIntervals =
        BoxMatrix(moVectorsOrth, moVectorsRadius != nullptr ? *moVectorsRadius : zeroSeedRadius);
    const IntervalMatrix cIntervals = MultiplyIntervals(xIntervals, seedIntervals);

    if (!IntervalMatrixFinite(cIntervals))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the transformed frame interval is non-finite"));
    }

    const IntervalMatrix overlapIntervals = BoxMatrix(overlapMidpoint, overlapRadius);
    const IntervalMatrix gramIntervals = MultiplyIntervals(
        TransposeIntervals(cIntervals), MultiplyIntervals(overlapIntervals, cIntervals));

    if (!IntervalMatrixFinite(gramIntervals))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                                           "F1 enclosure: the S-metric Gram matrix is not finite"));
    }

    IntervalMatrix lower;

    if (!IntervalCholesky(gramIntervals, lower))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the interval Gram Cholesky pivot is not strictly positive"));
    }

    const IntervalMatrix qIntervals = ForwardSolveRows(lower, cIntervals);
    const IntervalMatrix uIntervals = ForwardSolveRows(lower, seedIntervals);

    if (!IntervalMatrixFinite(qIntervals) || !IntervalMatrixFinite(uIntervals))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                                           "F1 enclosure: the Cholesky-QR frame is non-finite"));
    }

    const IntervalMatrix metricIntervals = MultiplyIntervals(
        TransposeIntervals(qIntervals), MultiplyIntervals(overlapIntervals, qIntervals));
    IntervalMatrix metricResidual(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            metricResidual.At(row, col) =
                SubtractIdentityEntry(metricIntervals.At(row, col), row, col);
        }
    }

    if (!IntervalMatrixContainsZero(metricResidual))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the S-metric Gram residual does not enclose zero"));
    }

    const double orthonormalityResidual = FrobeniusAbsUpper(metricResidual);

    if (!std::isfinite(orthonormalityResidual) || orthonormalityResidual > kFrameResidualCeiling)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1FrameNotOrthonormal,
            "F1 enclosure: the S-metric frame orthonormality residual exceeds the ceiling"));
    }

    const IntervalMatrix uGram = MultiplyIntervals(TransposeIntervals(uIntervals), uIntervals);
    IntervalMatrix uResidual(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            uResidual.At(row, col) = SubtractIdentityEntry(uGram.At(row, col), row, col);
        }
    }

    const double orthonormalGramResidual = FrobeniusAbsUpper(uResidual);

    if (!std::isfinite(orthonormalGramResidual) || orthonormalGramResidual > kFrameResidualCeiling)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1FrameNotOrthonormal,
            "F1 enclosure: the Euclidean frame orthonormality residual exceeds the ceiling"));
    }

    const double frameCorrection = DifferenceFrobeniusUpper(qIntervals, cIntervals);

    if (!std::isfinite(frameCorrection))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the frame correction bound is non-finite"));
    }

    IntervalMatrix occupiedFrame(n, static_cast<Eigen::Index>(occupied));

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < static_cast<Eigen::Index>(occupied); ++col)
        {
            occupiedFrame.At(row, col) = qIntervals.At(row, col);
        }
    }

    const IntervalMatrix projector =
        MultiplyIntervals(occupiedFrame, TransposeIntervals(occupiedFrame));
    const IntervalMatrix projectorS = MultiplyIntervals(projector, overlapIntervals);
    const IntervalMatrix projectorPSP = MultiplyIntervals(projectorS, projector);
    const IntervalMatrix projectorSymmetry =
        F1IntervalSubMatrix(projector, TransposeIntervals(projector));
    const IntervalMatrix projectorIdempotency = F1IntervalSubMatrix(projectorPSP, projector);

    if (!IntervalMatrixContainsZero(projectorSymmetry) ||
        !IntervalMatrixContainsZero(projectorIdempotency))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the occupied projector residual does not enclose zero"));
    }

    const double projectorResidual =
        std::max(FrobeniusAbsUpper(projectorSymmetry), FrobeniusAbsUpper(projectorIdempotency));

    if (!std::isfinite(projectorResidual))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1FrameNotOrthonormal,
                        "F1 enclosure: the occupied projector residual is non-finite"));
    }

    CertifiedOrbitalFrame frame;
    frame.orthonormalBasis = IntervalMidpoints(uIntervals);
    frame.coefficientsAo = IntervalMidpoints(qIntervals);
    frame.occupiedProjectorAo = IntervalMidpoints(projector);

    frame.coefficientsEntryRadius.resize(n, n);
    frame.orthonormalBasisEntryRadius.resize(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            const F1Interval& entry = qIntervals.At(row, col);
            const double midpoint = 0.5 * entry.lo + 0.5 * entry.hi;
            frame.coefficientsEntryRadius(row, col) =
                std::max(AbsDiffUpper(midpoint, entry.lo), AbsDiffUpper(midpoint, entry.hi));
            const F1Interval& orthonormalEntry = uIntervals.At(row, col);
            const double orthonormalMidpoint =
                0.5 * orthonormalEntry.lo + 0.5 * orthonormalEntry.hi;
            frame.orthonormalBasisEntryRadius(row, col) =
                std::max(AbsDiffUpper(orthonormalMidpoint, orthonormalEntry.lo),
                         AbsDiffUpper(orthonormalMidpoint, orthonormalEntry.hi));
        }
    }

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

    for (Eigen::Index index = 1; index < orbitalEnergies.size(); ++index)
    {
        if (orbitalEnergies(index) < orbitalEnergies(index - 1))
        {
            return std::unexpected(qcx::Refuse(
                refusal::kF1OccupiedGapUnresolved,
                "F1 enclosure: represented one-electron eigenvalues are not in nondecreasing "
                "order"));
        }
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

namespace {

bool ValidateDensityInputs(const CertifiedOrbitalFrame& frame,
                           const AoPointEnclosure& ao,
                           const Eigen::MatrixXd* coefficientEntryRadius) {
    const Eigen::Index n = frame.coefficientsAo.rows();

    if (!SquareFinite(frame.coefficientsAo) || ao.values.size() != static_cast<std::size_t>(n) ||
        ao.gradients.size() != static_cast<std::size_t>(n))
    {
        return false;
    }

    for (const F1Interval& value : ao.values)
    {
        if (!F1IntervalFinite(value))
        {
            return false;
        }
    }

    for (const auto& gradient : ao.gradients)
    {
        for (const F1Interval& axis : gradient)
        {
            if (!F1IntervalFinite(axis))
            {
                return false;
            }
        }
    }

    if (coefficientEntryRadius != nullptr)
    {
        if (coefficientEntryRadius->rows() != n || coefficientEntryRadius->cols() != n ||
            !MatrixFiniteNonnegativeRadius(*coefficientEntryRadius))
        {
            return false;
        }
    }

    return true;
}

bool AllAoValuesExactlyZero(const AoPointEnclosure& ao) noexcept {
    for (const F1Interval& value : ao.values)
    {
        if (value.lo != 0.0 || value.hi != 0.0)
        {
            return false;
        }
    }

    return true;
}

F1Interval CoefficientInterval(const Eigen::MatrixXd& coefficients,
                               const Eigen::MatrixXd* radius,
                               Eigen::Index row,
                               Eigen::Index col) {
    if (radius != nullptr)
    {
        return EntryBox(coefficients(row, col), (*radius)(row, col));
    }

    return F1PointInterval(coefficients(row, col));
}

qcx::Result<SpinDensityBox> ContractOneSpinImpl(const AoPointEnclosure& ao,
                                                const CertifiedOrbitalFrame& frame,
                                                std::size_t occupied,
                                                const Eigen::MatrixXd* coefficientEntryRadius) {
    if (!ValidateDensityInputs(frame, ao, coefficientEntryRadius) ||
        occupied > static_cast<std::size_t>(frame.coefficientsAo.rows()))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1DensityBoxInvalid,
            "F1 enclosure: the density contraction received invalid frame or AO shapes"));
    }

    const Eigen::Index n = frame.coefficientsAo.rows();

    if (occupied == 0)
    {
        SpinDensityBox zero;
        zero.rho = F1PointInterval(0.0);
        zero.gradient = {F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};
        zero.exactZeroAoVector = true;
        return zero;
    }

    if (AllAoValuesExactlyZero(ao))
    {
        SpinDensityBox zero;
        zero.rho = F1PointInterval(0.0);
        zero.gradient = {F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};
        zero.exactZeroAoVector = true;
        return zero;
    }

    const Eigen::Index occ = static_cast<Eigen::Index>(occupied);
    std::vector<F1Interval> projections(static_cast<std::size_t>(occupied));
    std::vector<std::array<F1Interval, 3>> gradientProjections(static_cast<std::size_t>(occupied));

    for (Eigen::Index orbital = 0; orbital < occ; ++orbital)
    {
        F1Interval projection = F1PointInterval(0.0);
        std::array<F1Interval, 3> gradientProjection{
            F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};

        for (Eigen::Index mu = 0; mu < n; ++mu)
        {
            const F1Interval coefficient =
                CoefficientInterval(frame.coefficientsAo, coefficientEntryRadius, mu, orbital);
            projection = F1IntervalAdd(
                projection, F1IntervalMul(coefficient, ao.values[static_cast<std::size_t>(mu)]));

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                gradientProjection[axis] = F1IntervalAdd(
                    gradientProjection[axis],
                    F1IntervalMul(coefficient, ao.gradients[static_cast<std::size_t>(mu)][axis]));
            }
        }

        projections[static_cast<std::size_t>(orbital)] = projection;
        gradientProjections[static_cast<std::size_t>(orbital)] = gradientProjection;
    }

    bool projectionExactlyZero = true;

    for (const F1Interval& projection : projections)
    {
        if (projection.lo != 0.0 || projection.hi != 0.0)
        {
            projectionExactlyZero = false;
            break;
        }
    }

    if (projectionExactlyZero)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1DensityBoxInvalid,
            "F1 enclosure: a nonzero AO vector has an exactly zero occupied projection"));
    }

    SpinDensityBox box;
    box.rho = F1PointInterval(0.0);
    box.gradient = {F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};

    for (Eigen::Index orbital = 0; orbital < occ; ++orbital)
    {
        const F1Interval& projection = projections[static_cast<std::size_t>(orbital)];
        box.rho = F1IntervalAdd(box.rho, F1IntervalSquare(projection));

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            box.gradient[axis] = F1IntervalAdd(
                box.gradient[axis],
                F1IntervalMul(
                    F1PointInterval(2.0),
                    F1IntervalMul(projection,
                                  gradientProjections[static_cast<std::size_t>(orbital)][axis])));
        }
    }

    if (!F1IntervalFinite(box.rho))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1DensityBoxInvalid,
                                           "F1 enclosure: the one-spin density box is not finite"));
    }

    for (const F1Interval& gradient : box.gradient)
    {
        if (!F1IntervalFinite(gradient))
        {
            return std::unexpected(
                qcx::Refuse(refusal::kF1DensityBoxInvalid,
                            "F1 enclosure: a one-spin density gradient interval is not finite"));
        }
    }

    return box;
}

} // namespace

qcx::Result<SpinDensityBox> ContractOneSpin(const AoPointEnclosure& ao,
                                            const CertifiedOrbitalFrame& frame,
                                            std::size_t occupied) {
    return ContractOneSpinImpl(ao, frame, occupied, nullptr);
}

qcx::Result<SpinDensityBox> ContractOneSpin(const AoPointEnclosure& ao,
                                            const CertifiedOrbitalFrame& frame,
                                            std::size_t occupied,
                                            const Eigen::MatrixXd& coefficientEntryRadius) {
    return ContractOneSpinImpl(ao, frame, occupied, &coefficientEntryRadius);
}

qcx::Result<ClosedShellDensityBox> CombineTwoSpinChannels(const SpinDensityBox& alpha,
                                                          const SpinDensityBox& beta) {
    if (!F1IntervalFinite(alpha.rho) || !F1IntervalFinite(beta.rho))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1DensityBoxInvalid,
                        "F1 enclosure: a spin-channel density interval is not finite"));
    }

    ClosedShellDensityBox box;

    if (alpha.exactZeroAoVector && beta.exactZeroAoVector)
    {
        box.rho = F1PointInterval(0.0);
        box.gradient = {F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};
        box.sigma = F1PointInterval(0.0);
        box.exactZeroAoVector = true;
        return box;
    }

    box.rho = F1IntervalAdd(alpha.rho, beta.rho);

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        if (!F1IntervalFinite(alpha.gradient[axis]) || !F1IntervalFinite(beta.gradient[axis]))
        {
            return std::unexpected(
                qcx::Refuse(refusal::kF1DensityBoxInvalid,
                            "F1 enclosure: a spin-channel gradient interval is not finite"));
        }

        box.gradient[axis] = F1IntervalAdd(alpha.gradient[axis], beta.gradient[axis]);
    }

    box.sigma = F1PointInterval(0.0);

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        box.sigma = F1IntervalAdd(box.sigma, F1IntervalSquare(box.gradient[axis]));
    }

    if (!F1IntervalFinite(box.sigma) || box.sigma.lo < 0.0)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1DensityBoxInvalid,
                        "F1 enclosure: the combined sigma box is not finite or sign-invalid"));
    }

    if (!(box.rho.lo > 0.0))
    {
        return std::unexpected(qcx::Refuse(refusal::kF1AoLowDensityUnresolved,
                                           "F1 enclosure: the combined density box touches zero"));
    }

    box.exactZeroAoVector = false;
    return box;
}

qcx::Result<ClosedShellDensityBox> ContractClosedShellImpl(
    const AoPointEnclosure& ao,
    const CertifiedOrbitalFrame& frame,
    std::size_t occupied,
    const Eigen::MatrixXd* coefficientEntryRadius) {
    auto oneSpin = ContractOneSpinImpl(ao, frame, occupied, coefficientEntryRadius);

    if (!oneSpin.has_value())
    {
        return std::unexpected(oneSpin.error());
    }

    ClosedShellDensityBox box;

    if (oneSpin->exactZeroAoVector)
    {
        box.rho = F1PointInterval(0.0);
        box.gradient = {F1PointInterval(0.0), F1PointInterval(0.0), F1PointInterval(0.0)};
        box.sigma = F1PointInterval(0.0);
        box.exactZeroAoVector = true;
        return box;
    }

    box.rho = F1IntervalMul(F1PointInterval(2.0), oneSpin->rho);

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        box.gradient[axis] = F1IntervalMul(F1PointInterval(2.0), oneSpin->gradient[axis]);
    }

    box.sigma = F1PointInterval(0.0);

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        box.sigma = F1IntervalAdd(box.sigma, F1IntervalSquare(box.gradient[axis]));
    }

    if (!F1IntervalFinite(box.rho) || !F1IntervalFinite(box.sigma) || box.sigma.lo < 0.0)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kF1DensityBoxInvalid,
                        "F1 enclosure: the density or sigma box is non-finite or sign-invalid"));
    }

    if (!(box.rho.lo > 0.0))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kF1AoLowDensityUnresolved,
            "F1 enclosure: a nonzero AO vector yields a density box that touches zero"));
    }

    return box;
}

qcx::Result<ClosedShellDensityBox> ContractClosedShell(const AoPointEnclosure& ao,
                                                       const CertifiedOrbitalFrame& frame,
                                                       std::size_t occupied) {
    return ContractClosedShellImpl(ao, frame, occupied, nullptr);
}

qcx::Result<ClosedShellDensityBox> ContractClosedShell(
    const AoPointEnclosure& ao,
    const CertifiedOrbitalFrame& frame,
    std::size_t occupied,
    const Eigen::MatrixXd& coefficientEntryRadius) {
    return ContractClosedShellImpl(ao, frame, occupied, &coefficientEntryRadius);
}

qcx::Result<DensitySigmaBox> ContractDensitySigmaBox(const CertifiedOrbitalFrame& frame,
                                                     std::size_t occupied,
                                                     const AoPointEnclosure& ao) {
    auto closed = ContractClosedShell(ao, frame, occupied);

    if (!closed.has_value())
    {
        return std::unexpected(closed.error());
    }

    DensitySigmaBox box;
    box.rho = closed->rho;
    box.gradRho = closed->gradient;
    box.sigma = closed->sigma;
    box.exactZeroAoVector = closed->exactZeroAoVector;
    box.occupiedTerms = occupied;
    return box;
}

qcx::Result<DensitySigmaBox> ContractDensitySigmaBox(
    const CertifiedOrbitalFrame& frame,
    std::size_t occupied,
    const AoPointEnclosure& ao,
    const Eigen::MatrixXd& coefficientEntryRadius) {
    auto closed = ContractClosedShell(ao, frame, occupied, coefficientEntryRadius);

    if (!closed.has_value())
    {
        return std::unexpected(closed.error());
    }

    DensitySigmaBox box;
    box.rho = closed->rho;
    box.gradRho = closed->gradient;
    box.sigma = closed->sigma;
    box.exactZeroAoVector = closed->exactZeroAoVector;
    box.occupiedTerms = occupied;
    return box;
}

double DensityProjectorDifferenceUpper(const CertifiedOrbitalFrame& frame,
                                       const Eigen::MatrixXd& density) {
    if (!SquareFinite(frame.coefficientsAo) || !SquareFinite(density) ||
        density.rows() != frame.coefficientsAo.rows() || frame.occupied == 0 ||
        frame.occupied > static_cast<std::size_t>(frame.coefficientsAo.rows()))
    {
        return std::numeric_limits<double>::infinity();
    }

    const Eigen::Index n = frame.coefficientsAo.rows();
    const Eigen::Index occ = static_cast<Eigen::Index>(frame.occupied);
    const bool hasRadius =
        frame.coefficientsEntryRadius.rows() == n && frame.coefficientsEntryRadius.cols() == n;

    if (hasRadius && !MatrixFiniteNonnegativeRadius(frame.coefficientsEntryRadius))
    {
        return std::numeric_limits<double>::infinity();
    }

    IntervalMatrix occupiedFrame(n, occ);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < occ; ++col)
        {
            occupiedFrame.At(row, col) = hasRadius
                                             ? EntryBox(frame.coefficientsAo(row, col),
                                                        frame.coefficientsEntryRadius(row, col))
                                             : F1PointInterval(frame.coefficientsAo(row, col));
        }
    }

    const IntervalMatrix projector =
        MultiplyIntervals(occupiedFrame, TransposeIntervals(occupiedFrame));
    IntervalMatrix twiceProjector(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index col = 0; col < n; ++col)
        {
            twiceProjector.At(row, col) =
                F1IntervalMul(F1PointInterval(2.0), projector.At(row, col));
        }
    }

    const IntervalMatrix difference = F1IntervalSubMatrix(PointMatrix(density), twiceProjector);
    return FrobeniusAbsUpper(difference);
}

} // namespace qcx::properties::internal
