#pragma once

/// \file
/// Outward, operation-counted forward-error propagation for the assembled
/// occupied-virtual orbital Hessian used by the F1 certificate. The module
/// follows the Q-791 design with the audit fixes: gradual-underflow
/// allowances, fail-closed invalid shapes/non-finite entries, a validated
/// envelope sum, and an exact GammaUp boundary.

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

namespace qcx::properties::internal {

/// Upward-rounded addition of finite non-negative quantities. Invalid input
/// returns +infinity (fail closed).
[[nodiscard]] double HessianBuildAddUp(double a, double b) noexcept;

/// Lower-rounded subtraction of finite non-negative quantities. Invalid input
/// returns -infinity (fail closed).
[[nodiscard]] double HessianBuildSubDown(double a, double b) noexcept;

/// Upward-rounded multiplication of finite non-negative quantities. Invalid
/// input returns +infinity (fail closed).
[[nodiscard]] double HessianBuildMulUp(double a, double b) noexcept;

/// Upward-rounded division of finite non-negative quantities with a strictly
/// positive finite denominator. Invalid input returns +infinity.
[[nodiscard]] double HessianBuildDivUp(double a, double b) noexcept;

/// Upward-rounded square root of a finite non-negative quantity.
[[nodiscard]] double HessianBuildSqrtUp(double a) noexcept;

/// Outward gamma_k = k u / (1 - k u), with u the binary64 unit roundoff and
/// k the rounded-operation count. Saturates to +infinity for k >= 2^53.
[[nodiscard]] double HessianBuildGammaUp(std::uint64_t k) noexcept;

/// A componentwise non-negative absolute error matrix. `valid` is false for
/// malformed, mismatched or non-finite error objects.
/// Public aggregate: internal helper.
struct MatrixError {
    Eigen::MatrixXd component;
    bool valid = false;
};

/// Zero error for a non-negative shape; negative dimensions are invalid.
[[nodiscard]] MatrixError ZeroError(Eigen::Index rows, Eigen::Index cols);

/// Whether the error object is valid: matching finite non-negative entries.
[[nodiscard]] bool MatrixErrorValid(const MatrixError& error) noexcept;

/// Componentwise sum of independent error contributions; shape mismatch
/// returns an invalid error, never a zero error.
[[nodiscard]] MatrixError AddError(const MatrixError& left, const MatrixError& right);

/// Upward Frobenius norm of the error matrix; invalid or non-finite input
/// returns +infinity.
[[nodiscard]] double FrobeniusUpper(const MatrixError& error) noexcept;

/// Spectral norm upper bound from the Frobenius bound.
[[nodiscard]] double SpectralUpperFromFrobenius(const MatrixError& error) noexcept;

/// Operation-counted matrix-product error for C = A * B, including a
/// gradual-underflow absolute allowance, operand errors and rounding.
[[nodiscard]] MatrixError ProductError(const Eigen::MatrixXd& a,
                                       const MatrixError& errorA,
                                       const Eigen::MatrixXd& b,
                                       const MatrixError& errorB,
                                       std::uint64_t inner);

/// A componentwise non-negative vector error with validity status.
/// Public aggregate: internal helper.
struct VectorError {
    Eigen::VectorXd component;
    bool valid = false;
};

/// Operation-counted matrix-vector-product error for y = A * x.
[[nodiscard]] VectorError ProductErrorVector(const Eigen::MatrixXd& a,
                                             const MatrixError& errorA,
                                             const Eigen::VectorXd& x,
                                             const Eigen::VectorXd& errorX,
                                             std::uint64_t inner);

/// Outward Frobenius bound on a sum of independent term bounds; invalid
/// terms return +infinity.
[[nodiscard]] double SumSpectralUpper(
    const std::initializer_list<double>& termUpperBounds) noexcept;

/// The full assembled-Hessian construction envelope.
/// Public aggregate: internal helper.
struct HessianBuildEnvelope {
    double hfEriTransformUpper = 0.0;
    double hfFockContractionUpper = 0.0;
    double hfMoBlockUpper = 0.0;
    double hfHessianActionUpper = 0.0;

    double xcDerivativeIntervalUpper = 0.0;
    double xcPotentialBlockUpper = 0.0;
    double xcKernelActionUpper = 0.0;
    double xcGridAccumulationUpper = 0.0;

    double aoEvaluationUpper = 0.0;
    double overlapTransformUpper = 0.0;

    double totalUpper = 0.0;

    double hfOrbitalGradientErrorUpper = 0.0;
    double xcOrbitalGradientErrorUpper = 0.0;

    std::size_t rotationDimension = 0;
    std::size_t gridPoints = 0;
    std::size_t unitActions = 0;

    bool allTermsCertified = false;
};

/// One scalar contribution to the Hessian envelope, with provenance.
/// Public aggregate: internal helper.
struct TermBound {
    double upper = 0.0;
    bool certified = false;
    std::string missingReason;
};

/// All terms needed to assemble the envelope. An uncertified term must name
/// the missing bound; it is never silently replaced by zero.
/// Public aggregate: internal helper.
struct HessianBuildTerms {
    TermBound hfEriTransform;
    TermBound hfFockContraction;
    TermBound hfMoBlock;
    TermBound hfHessianAction;

    TermBound xcDerivativeInterval;
    TermBound xcPotentialBlock;
    TermBound xcKernelAction;
    TermBound xcGridAccumulation;

    TermBound aoEvaluation;
    TermBound overlapTransform;

    TermBound hfOrbitalGradient;
    TermBound xcOrbitalGradient;

    std::size_t rotationDimension = 0;
    std::size_t gridPoints = 0;
    std::size_t unitActions = 0;
};

/// Result of envelope assembly.
/// Public aggregate: internal helper.
struct EnvelopeResult {
    bool ok = false;
    std::string missingTerm;
    HessianBuildEnvelope envelope;
};

/// Assembles the Hessian Weyl sum. Missing or uncertified terms produce
/// ok=false with the first missing field name; orbital-gradient terms are
/// recorded but excluded from totalUpper.
[[nodiscard]] EnvelopeResult AssembleHessianBuildEnvelope(const HessianBuildTerms& terms);

/// Applies the Weyl subtraction after validating that the envelope is
/// certified and that totalUpper covers the outward sum of its Hessian terms.
[[nodiscard]] bool ApplyHessianBuildWeyl(double muLowerForRepresentedMatrix,
                                         const HessianBuildEnvelope& envelope,
                                         double& muLower,
                                         std::string& refusal) noexcept;

} // namespace qcx::properties::internal
