#include "internal/f1_hessian_build_error.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

namespace qcx::properties::internal {

namespace {

constexpr double kUnitRoundoff = 1.0 / 9007199254740992.0;
constexpr std::uint64_t kMaxFiniteGammaIndex = 9007199254740991ULL;

double NextUp(double value) noexcept {
    if (std::isnan(value) || value == std::numeric_limits<double>::infinity())
    {
        return value;
    }

    if (value == 0.0)
    {
        return std::nextafter(0.0, std::numeric_limits<double>::infinity());
    }

    return std::nextafter(value, std::numeric_limits<double>::infinity());
}

double NextDown(double value) noexcept {
    if (std::isnan(value) || value == -std::numeric_limits<double>::infinity())
    {
        return value;
    }

    if (value == 0.0)
    {
        return std::nextafter(0.0, -std::numeric_limits<double>::infinity());
    }

    return std::nextafter(value, -std::numeric_limits<double>::infinity());
}

bool FiniteNonnegative(double value) noexcept {
    return std::isfinite(value) && value >= 0.0;
}

double SmallestSubnormal() noexcept {
    return std::nextafter(0.0, std::numeric_limits<double>::infinity());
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

double EntryMagnitude(const Eigen::MatrixXd& matrix, Eigen::Index row, Eigen::Index col) noexcept {
    return std::abs(matrix(row, col));
}

} // namespace

double HessianBuildAddUp(double a, double b) noexcept {
    if (!FiniteNonnegative(a) || !FiniteNonnegative(b))
    {
        return std::numeric_limits<double>::infinity();
    }

    if (a == 0.0)
    {
        return b;
    }

    if (b == 0.0)
    {
        return a;
    }

    const double sum = a + b;

    if (!std::isfinite(sum))
    {
        return std::numeric_limits<double>::infinity();
    }

    return NextUp(sum);
}

double HessianBuildSubDown(double a, double b) noexcept {
    if (!FiniteNonnegative(a) || !FiniteNonnegative(b))
    {
        return -std::numeric_limits<double>::infinity();
    }

    if (a == b)
    {
        return 0.0;
    }

    if (b == 0.0)
    {
        return a;
    }

    return NextDown(a - b);
}

double HessianBuildMulUp(double a, double b) noexcept {
    if (!FiniteNonnegative(a) || !FiniteNonnegative(b))
    {
        return std::numeric_limits<double>::infinity();
    }

    if (a == 0.0 || b == 0.0)
    {
        return 0.0;
    }

    const double product = a * b;

    if (!std::isfinite(product))
    {
        return std::numeric_limits<double>::infinity();
    }

    return NextUp(product);
}

double HessianBuildDivUp(double a, double b) noexcept {
    if (!FiniteNonnegative(a) || !FiniteNonnegative(b) || !(b > 0.0))
    {
        return std::numeric_limits<double>::infinity();
    }

    if (a == 0.0)
    {
        return 0.0;
    }

    const double quotient = a / b;

    if (!std::isfinite(quotient))
    {
        return std::numeric_limits<double>::infinity();
    }

    return NextUp(quotient);
}

double HessianBuildSqrtUp(double a) noexcept {
    if (!FiniteNonnegative(a))
    {
        return std::numeric_limits<double>::infinity();
    }

    if (a == 0.0)
    {
        return 0.0;
    }

    const double root = std::sqrt(a);

    if (!std::isfinite(root))
    {
        return std::numeric_limits<double>::infinity();
    }

    return NextUp(root);
}

double HessianBuildGammaUp(std::uint64_t k) noexcept {
    if (k == 0)
    {
        return 0.0;
    }

    if (k > kMaxFiniteGammaIndex)
    {
        return std::numeric_limits<double>::infinity();
    }

    const double ku = static_cast<double>(k) * kUnitRoundoff;

    if (!FiniteNonnegative(ku))
    {
        return std::numeric_limits<double>::infinity();
    }

    const double denominator = HessianBuildSubDown(1.0, ku);

    if (!(denominator > 0.0) || !std::isfinite(denominator))
    {
        return std::numeric_limits<double>::infinity();
    }

    return HessianBuildDivUp(ku, denominator);
}

MatrixError ZeroError(Eigen::Index rows, Eigen::Index cols) {
    if (rows < 0 || cols < 0)
    {
        return MatrixError{};
    }

    MatrixError error;
    error.component = Eigen::MatrixXd::Zero(rows, cols);
    error.valid = true;
    return error;
}

bool MatrixErrorValid(const MatrixError& error) noexcept {
    if (!error.valid || error.component.rows() < 0 || error.component.cols() < 0)
    {
        return false;
    }

    for (Eigen::Index row = 0; row < error.component.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < error.component.cols(); ++col)
        {
            if (!FiniteNonnegative(error.component(row, col)))
            {
                return false;
            }
        }
    }

    return true;
}

MatrixError AddError(const MatrixError& left, const MatrixError& right) {
    if (!MatrixErrorValid(left) || !MatrixErrorValid(right) ||
        left.component.rows() != right.component.rows() ||
        left.component.cols() != right.component.cols())
    {
        return MatrixError{};
    }

    MatrixError result;
    result.component.resizeLike(left.component);

    for (Eigen::Index row = 0; row < left.component.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < left.component.cols(); ++col)
        {
            const double entry =
                HessianBuildAddUp(left.component(row, col), right.component(row, col));

            if (!FiniteNonnegative(entry))
            {
                return MatrixError{};
            }

            result.component(row, col) = entry;
        }
    }

    result.valid = true;
    return result;
}

double FrobeniusUpper(const MatrixError& error) noexcept {
    if (!MatrixErrorValid(error))
    {
        return std::numeric_limits<double>::infinity();
    }

    double sumSquares = 0.0;

    for (Eigen::Index row = 0; row < error.component.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < error.component.cols(); ++col)
        {
            const double magnitude = error.component(row, col);

            if (magnitude == 0.0)
            {
                continue;
            }

            sumSquares = HessianBuildAddUp(sumSquares, HessianBuildMulUp(magnitude, magnitude));

            if (!std::isfinite(sumSquares))
            {
                return std::numeric_limits<double>::infinity();
            }
        }
    }

    return HessianBuildSqrtUp(sumSquares);
}

double SpectralUpperFromFrobenius(const MatrixError& error) noexcept {
    return FrobeniusUpper(error);
}

MatrixError ProductError(const Eigen::MatrixXd& a,
                         const MatrixError& errorA,
                         const Eigen::MatrixXd& b,
                         const MatrixError& errorB,
                         std::uint64_t inner) {
    if (a.cols() != b.rows() || inner != static_cast<std::uint64_t>(a.cols()) || !MatrixFinite(a) ||
        !MatrixFinite(b) || !MatrixErrorValid(errorA) || !MatrixErrorValid(errorB) ||
        errorA.component.rows() != a.rows() || errorA.component.cols() != a.cols() ||
        errorB.component.rows() != b.rows() || errorB.component.cols() != b.cols())
    {
        return MatrixError{};
    }

    if (inner == 0)
    {
        return ZeroError(a.rows(), b.cols());
    }

    if (inner > (std::numeric_limits<std::uint64_t>::max() - 1ULL) / 2ULL)
    {
        return MatrixError{};
    }

    MatrixError result = ZeroError(a.rows(), b.cols());

    if (!result.valid)
    {
        return MatrixError{};
    }

    const double gamma = HessianBuildGammaUp(2ULL * inner - 1ULL);
    const double underflowAllowance =
        HessianBuildMulUp(static_cast<double>(2ULL * inner + 1ULL), SmallestSubnormal());

    for (Eigen::Index row = 0; row < a.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < b.cols(); ++col)
        {
            double idealAbsoluteSum = 0.0;
            double operandA = 0.0;
            double operandB = 0.0;
            double operandBoth = 0.0;

            for (Eigen::Index index = 0; index < a.cols(); ++index)
            {
                const double aMagnitude = EntryMagnitude(a, row, index);
                const double bMagnitude = EntryMagnitude(b, index, col);
                idealAbsoluteSum =
                    HessianBuildAddUp(idealAbsoluteSum, HessianBuildMulUp(aMagnitude, bMagnitude));
                operandA = HessianBuildAddUp(
                    operandA, HessianBuildMulUp(errorA.component(row, index), bMagnitude));
                operandB = HessianBuildAddUp(
                    operandB, HessianBuildMulUp(aMagnitude, errorB.component(index, col)));
                operandBoth = HessianBuildAddUp(
                    operandBoth,
                    HessianBuildMulUp(errorA.component(row, index), errorB.component(index, col)));
            }

            const double productRounding = HessianBuildMulUp(gamma, idealAbsoluteSum);
            double total = HessianBuildAddUp(productRounding, underflowAllowance);
            total = HessianBuildAddUp(total, operandA);
            total = HessianBuildAddUp(total, operandB);
            total = HessianBuildAddUp(total, operandBoth);

            if (!FiniteNonnegative(total))
            {
                return MatrixError{};
            }

            result.component(row, col) = total;
        }
    }

    return result;
}

VectorError ProductErrorVector(const Eigen::MatrixXd& a,
                               const MatrixError& errorA,
                               const Eigen::VectorXd& x,
                               const Eigen::VectorXd& errorX,
                               std::uint64_t inner) {
    if (a.cols() != x.size() || inner != static_cast<std::uint64_t>(a.cols()) || !MatrixFinite(a) ||
        !x.allFinite() || !MatrixErrorValid(errorA) || errorA.component.rows() != a.rows() ||
        errorA.component.cols() != a.cols() || errorX.size() != x.size())
    {
        return VectorError{};
    }

    for (Eigen::Index index = 0; index < x.size(); ++index)
    {
        if (!FiniteNonnegative(errorX(index)))
        {
            return VectorError{};
        }
    }

    if (inner == 0)
    {
        VectorError zero;
        zero.component = Eigen::VectorXd::Zero(a.rows());
        zero.valid = true;
        return zero;
    }

    if (inner > (std::numeric_limits<std::uint64_t>::max() - 1ULL) / 2ULL)
    {
        return VectorError{};
    }

    VectorError result;
    result.component = Eigen::VectorXd::Zero(a.rows());
    result.valid = true;
    const double gamma = HessianBuildGammaUp(2ULL * inner - 1ULL);
    const double underflowAllowance =
        HessianBuildMulUp(static_cast<double>(2ULL * inner + 1ULL), SmallestSubnormal());

    for (Eigen::Index row = 0; row < a.rows(); ++row)
    {
        double idealAbsoluteSum = 0.0;
        double operandA = 0.0;
        double operandX = 0.0;
        double operandBoth = 0.0;

        for (Eigen::Index col = 0; col < a.cols(); ++col)
        {
            const double aMagnitude = EntryMagnitude(a, row, col);
            const double xMagnitude = std::abs(x(col));
            idealAbsoluteSum =
                HessianBuildAddUp(idealAbsoluteSum, HessianBuildMulUp(aMagnitude, xMagnitude));
            operandA = HessianBuildAddUp(operandA,
                                         HessianBuildMulUp(errorA.component(row, col), xMagnitude));
            operandX = HessianBuildAddUp(operandX, HessianBuildMulUp(aMagnitude, errorX(col)));
            operandBoth = HessianBuildAddUp(
                operandBoth, HessianBuildMulUp(errorA.component(row, col), errorX(col)));
        }

        const double productRounding = HessianBuildMulUp(gamma, idealAbsoluteSum);
        double total = HessianBuildAddUp(productRounding, underflowAllowance);
        total = HessianBuildAddUp(total, operandA);
        total = HessianBuildAddUp(total, operandX);
        total = HessianBuildAddUp(total, operandBoth);

        if (!FiniteNonnegative(total))
        {
            return VectorError{};
        }

        result.component(row) = total;
    }

    return result;
}

double SumSpectralUpper(const std::initializer_list<double>& termUpperBounds) noexcept {
    double total = 0.0;

    for (const double bound : termUpperBounds)
    {
        if (!FiniteNonnegative(bound))
        {
            return std::numeric_limits<double>::infinity();
        }

        total = HessianBuildAddUp(total, bound);

        if (!std::isfinite(total))
        {
            return std::numeric_limits<double>::infinity();
        }
    }

    return total;
}

namespace {

bool TermCertified(const TermBound& term) noexcept {
    return term.certified && FiniteNonnegative(term.upper);
}

} // namespace

EnvelopeResult AssembleHessianBuildEnvelope(const HessianBuildTerms& terms) {
    EnvelopeResult result;
    HessianBuildEnvelope& envelope = result.envelope;

    const auto assign = [&](const char* name, const TermBound& term, double& field) {
        field = term.upper;

        if (result.ok || result.missingTerm.empty())
        {
            if (!TermCertified(term))
            {
                result.ok = false;
                result.missingTerm = name;
                return false;
            }
        }

        return TermCertified(term);
    };

    result.ok = true;
    assign("hfEriTransformUpper", terms.hfEriTransform, envelope.hfEriTransformUpper);
    assign("hfFockContractionUpper", terms.hfFockContraction, envelope.hfFockContractionUpper);
    assign("hfMoBlockUpper", terms.hfMoBlock, envelope.hfMoBlockUpper);
    assign("hfHessianActionUpper", terms.hfHessianAction, envelope.hfHessianActionUpper);
    assign("xcDerivativeIntervalUpper",
           terms.xcDerivativeInterval,
           envelope.xcDerivativeIntervalUpper);
    assign("xcPotentialBlockUpper", terms.xcPotentialBlock, envelope.xcPotentialBlockUpper);
    assign("xcKernelActionUpper", terms.xcKernelAction, envelope.xcKernelActionUpper);
    assign("xcGridAccumulationUpper", terms.xcGridAccumulation, envelope.xcGridAccumulationUpper);
    assign("aoEvaluationUpper", terms.aoEvaluation, envelope.aoEvaluationUpper);
    assign("overlapTransformUpper", terms.overlapTransform, envelope.overlapTransformUpper);
    assign("hfOrbitalGradientErrorUpper",
           terms.hfOrbitalGradient,
           envelope.hfOrbitalGradientErrorUpper);
    assign("xcOrbitalGradientErrorUpper",
           terms.xcOrbitalGradient,
           envelope.xcOrbitalGradientErrorUpper);

    envelope.rotationDimension = terms.rotationDimension;
    envelope.gridPoints = terms.gridPoints;
    envelope.unitActions = terms.unitActions;
    envelope.totalUpper = SumSpectralUpper({envelope.hfEriTransformUpper,
                                            envelope.hfFockContractionUpper,
                                            envelope.hfMoBlockUpper,
                                            envelope.hfHessianActionUpper,
                                            envelope.xcDerivativeIntervalUpper,
                                            envelope.xcPotentialBlockUpper,
                                            envelope.xcKernelActionUpper,
                                            envelope.xcGridAccumulationUpper,
                                            envelope.aoEvaluationUpper,
                                            envelope.overlapTransformUpper});
    envelope.allTermsCertified = result.ok && std::isfinite(envelope.totalUpper) &&
                                 std::isfinite(envelope.hfOrbitalGradientErrorUpper) &&
                                 std::isfinite(envelope.xcOrbitalGradientErrorUpper);

    if (!std::isfinite(envelope.totalUpper) && result.ok)
    {
        result.ok = false;
        result.missingTerm = "totalUpper";
    }

    return result;
}

bool ApplyHessianBuildWeyl(double muLowerForRepresentedMatrix,
                           const HessianBuildEnvelope& envelope,
                           double& muLower,
                           std::string& refusal) noexcept {
    muLower = 0.0;
    refusal.clear();

    if (!std::isfinite(muLowerForRepresentedMatrix) || !(muLowerForRepresentedMatrix > 0.0))
    {
        refusal = "the represented curvature lower bound is not finite and positive";
        return false;
    }

    if (!envelope.allTermsCertified)
    {
        refusal = "the Hessian build envelope is not certified for every term";
        return false;
    }

    const std::array<double, 12> fields{envelope.hfEriTransformUpper,
                                        envelope.hfFockContractionUpper,
                                        envelope.hfMoBlockUpper,
                                        envelope.hfHessianActionUpper,
                                        envelope.xcDerivativeIntervalUpper,
                                        envelope.xcPotentialBlockUpper,
                                        envelope.xcKernelActionUpper,
                                        envelope.xcGridAccumulationUpper,
                                        envelope.aoEvaluationUpper,
                                        envelope.overlapTransformUpper,
                                        envelope.hfOrbitalGradientErrorUpper,
                                        envelope.xcOrbitalGradientErrorUpper};

    for (const double field : fields)
    {
        if (!FiniteNonnegative(field))
        {
            refusal = "a Hessian build envelope field is non-finite or negative";
            return false;
        }
    }

    const double recomputed = SumSpectralUpper({envelope.hfEriTransformUpper,
                                                envelope.hfFockContractionUpper,
                                                envelope.hfMoBlockUpper,
                                                envelope.hfHessianActionUpper,
                                                envelope.xcDerivativeIntervalUpper,
                                                envelope.xcPotentialBlockUpper,
                                                envelope.xcKernelActionUpper,
                                                envelope.xcGridAccumulationUpper,
                                                envelope.aoEvaluationUpper,
                                                envelope.overlapTransformUpper});

    if (!std::isfinite(recomputed) || !FiniteNonnegative(envelope.totalUpper) ||
        !(envelope.totalUpper >= recomputed))
    {
        refusal = "the envelope total does not cover the outward sum of its Hessian terms";
        return false;
    }

    const double lower = HessianBuildSubDown(muLowerForRepresentedMatrix, envelope.totalUpper);

    if (!std::isfinite(lower))
    {
        refusal = "the Weyl subtraction is not finite";
        return false;
    }

    muLower = lower;
    return true;
}

} // namespace qcx::properties::internal
