#pragma once

/// \file
/// Properties-internal verified input enclosures for the F1 certificate:
/// outward-rounded intervals, verified overlap positive definiteness and
/// inverse square root, certified S-metric orbital frame/projector, AO point
/// wrappers and closed-shell density/sigma boxes.

#include "qcx/error.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <vector>

namespace qcx::grid {
class AoEvaluator;
}

namespace qcx::properties::internal {

/// A closed real interval with outward-rounded endpoints.
/// Public aggregate: internal helper.
struct F1Interval {
    double lo = 0.0; ///< Lower endpoint.
    double hi = 0.0; ///< Upper endpoint.
};

/// Exact point interval [value, value].
/// \param value The represented point value.
/// \returns The degenerate interval.
[[nodiscard]] F1Interval F1PointInterval(double value) noexcept;

/// Whether both endpoints are finite and ordered.
/// \param interval The interval.
/// \returns True for a finite interval with lo <= hi.
[[nodiscard]] bool F1IntervalFinite(const F1Interval& interval) noexcept;

/// Outward interval sum.
/// \param left First interval.
/// \param right Second interval.
/// \returns An enclosure of the sum.
[[nodiscard]] F1Interval F1IntervalAdd(const F1Interval& left, const F1Interval& right) noexcept;

/// Outward interval difference.
/// \param left Minuend.
/// \param right Subtrahend.
/// \returns An enclosure of the difference.
[[nodiscard]] F1Interval F1IntervalSub(const F1Interval& left, const F1Interval& right) noexcept;

/// Outward interval product.
/// \param left First interval.
/// \param right Second interval.
/// \returns An enclosure of the product.
[[nodiscard]] F1Interval F1IntervalMul(const F1Interval& left, const F1Interval& right) noexcept;

/// Outward interval square, preserving a non-negative lower endpoint when
/// the input interval spans zero.
/// \param value The interval.
/// \returns An enclosure of value^2.
[[nodiscard]] F1Interval F1IntervalSquare(const F1Interval& value) noexcept;

/// Upper bound on the absolute value over an interval.
/// \param value The interval.
/// \returns max(|lo|, |hi|), or +infinity for non-finite input.
[[nodiscard]] double F1IntervalAbsUpper(const F1Interval& value) noexcept;

/// The verified SPD certificate of a represented matrix with entrywise radii.
/// Public aggregate: internal helper.
struct VerifiedSpdCertificate {
    double lambdaMinLower = 0.0; ///< Certified lower bound on lambda_min.
    double factorResidualFrobeniusUpper = 0.0; ///< ||S - L L^T||_F upper bound.
    double factorInverseFrobeniusUpper = 0.0; ///< ||L^{-1}||_F upper bound.
    Eigen::MatrixXd factor; ///< Lower-triangular Cholesky candidate.
};

/// Verifies positive definiteness of a represented symmetric matrix with
/// entrywise absolute radii using a Cholesky residual and an outward inverse
/// factor bound: lambda_min >= 1 / ||L^{-1}||_F^2 - ||S - L L^T||_F.
/// \param midpoint Represented matrix midpoint.
/// \param entryRadius Non-negative entrywise absolute radii.
/// \returns The certificate, or a named refusal properties.f1-overlap-not-positive.
[[nodiscard]] qcx::Result<VerifiedSpdCertificate> CertifyPositiveDefinite(
    const Eigen::MatrixXd& midpoint, const Eigen::MatrixXd& entryRadius);

/// The verified inverse-square-root certificate of a represented overlap.
/// Public aggregate: internal helper.
struct InverseSqrtCertificate {
    VerifiedSpdCertificate overlap; ///< Verified SPD state of the overlap.
    Eigen::MatrixXd inverseSquareRoot; ///< Symmetrised candidate X.
    double residualFrobeniusUpper = 0.0; ///< ||X S X - I||_F upper bound.
    double inverseXNormUpper = 0.0; ///< ||X^{-1}||_2 upper bound.
    double epsilonXUpper = 0.0; ///< ||X - S^{-1/2}||_2 upper bound.
    double symmetrisationErrorUpper = 0.0; ///< ||Xhat - X||_F upper bound.
};

/// Verifies the principal inverse square root of the represented overlap
/// (with entrywise radii) against a candidate transform.
/// \param overlapMidpoint Represented overlap midpoint.
/// \param overlapRadius Non-negative entrywise absolute overlap radii.
/// \param xHat Candidate transform from the represented eigensolve.
/// \returns The certificate, or a named refusal.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] qcx::Result<InverseSqrtCertificate> CertifyInverseSquareRoot(
    const Eigen::MatrixXd& overlapMidpoint,
    const Eigen::MatrixXd& overlapRadius,
    const Eigen::MatrixXd& xHat);

/// The certified full S-metric orbital frame and occupied projector.
/// Public aggregate: internal helper.
struct CertifiedOrbitalFrame {
    Eigen::MatrixXd orthonormalBasis; ///< Final Euclidean-orthonormal MO frame in X coordinates.
    Eigen::MatrixXd coefficientsAo; ///< Final S-orthonormal AO frame C_c = X U_final.
    Eigen::MatrixXd occupiedProjectorAo; ///< Occupied AO projector C_occ C_occ^T.
    double frameCorrectionUpper = 0.0; ///< ||C_c - C0||_F upper bound.
    double orthonormalGramResidualUpper = 0.0; ///< ||U_final^T U_final - I||_F upper bound.
    double orthonormalityResidualUpper = 0.0; ///< ||C_c^T S C_c - I||_F upper bound.
    double occupiedProjectorResidualUpper =
        0.0; ///< Projector symmetry/idempotency residual upper bound.
    double densityProjectorDifferenceUpper = 0.0; ///< ||D_ref - 2 Q_occ Q_occ^T||_F upper bound.
    Eigen::MatrixXd coefficientsEntryRadius; ///< Entrywise radius box of the AO frame coefficients.
    Eigen::MatrixXd
        orthonormalBasisEntryRadius; ///< Entrywise radius box of the orthonormal MO frame.
    std::size_t occupied = 0; ///< Occupied spatial orbitals.
};

/// An entrywise enclosure of the represented Euclidean orthonormal seed
/// U = S^{1/2} C from the certified overlap inverse square root.
struct OrbitalSeedEnclosure {
    Eigen::MatrixXd midpoint; ///< Entrywise box midpoint.
    Eigen::MatrixXd radius; ///< Non-negative entrywise box radius.
};

/// Encloses the represented seed U = S^{1/2} C as S * X * C using the certified
/// X = S^{-1/2} box, so seed product rounding and inverse-root uncertainty
/// enter the frame Cholesky-QR.
/// \param xCertificate Verified overlap inverse square root.
/// \param overlap Represented overlap matrix S.
/// \param coefficients Represented S-orthonormal AO coefficient matrix C.
/// \returns The seed enclosure, or properties.f1-frame-not-orthonormal.
[[nodiscard]] qcx::Result<OrbitalSeedEnclosure> EncloseOrthonormalSeed(
    const InverseSqrtCertificate& xCertificate,
    const Eigen::MatrixXd& overlap,
    const Eigen::MatrixXd& coefficients);

/// Reorthonormalises a complete MO frame in the Euclidean metric and then in
/// the S metric through a verified polar/Lowdin correction.
/// \param xCertificate Verified overlap inverse square root.
/// \param moVectorsOrth Represented complete MO vectors in X coordinates.
/// \param overlapMidpoint Represented overlap midpoint.
/// \param overlapRadius Non-negative entrywise absolute overlap radii.
/// \param occupied Number of occupied spatial orbitals.
/// \param moVectorsRadius Optional non-negative entrywise seed radius box.
/// \returns The certified frame, or a named refusal.
[[nodiscard]] qcx::Result<CertifiedOrbitalFrame> ReorthonormaliseFrame(
    const InverseSqrtCertificate& xCertificate,
    const Eigen::MatrixXd& moVectorsOrth,
    const Eigen::MatrixXd& overlapMidpoint,
    const Eigen::MatrixXd& overlapRadius,
    std::size_t occupied,
    const Eigen::MatrixXd* moVectorsRadius = nullptr);

/// Upper bound on the difference between a represented SCF density and the
/// twisted-occupation density of the certified frame.
/// \param frame Certified orbital frame.
/// \param density Represented density matrix.
/// \returns The Frobenius upper bound, or +infinity for invalid inputs.
[[nodiscard]] double DensityProjectorDifferenceUpper(const CertifiedOrbitalFrame& frame,
                                                     const Eigen::MatrixXd& density);

/// Lower bound on the occupied-virtual energy gap from represented orbital
/// energies.
/// \param orbitalEnergies Represented orbital energies.
/// \param occupied Number of occupied spatial orbitals.
/// \returns The gap lower bound, or properties.f1-occupied-gap-unresolved.
[[nodiscard]] qcx::Result<double> CertifyOccupiedGapLower(const Eigen::VectorXd& orbitalEnergies,
                                                          std::size_t occupied);

/// Whether AO interval evaluation wraps represented outputs or encloses the
/// exact Gaussian evaluator.
enum class AoBoundDomain {
    kRepresentedFp64Output = 0, ///< Exact point intervals around represented evaluator outputs.
    kExactGaussian = 1, ///< Interval evaluation of the mathematical Gaussian.
};

/// Per-point AO value and gradient enclosure.
/// Public aggregate: internal helper.
struct AoPointEnclosure {
    std::vector<F1Interval> values; ///< AO values, in evaluator order.
    std::vector<std::array<F1Interval, 3>> gradients; ///< Spatial AO gradients, mu-major.
    std::size_t primitiveTerms = 0; ///< Primitive evaluations accounted for.
    std::size_t transcendentalCalls = 0; ///< Transcendental calls accounted for.
};

/// Evaluates AO values and gradients with enclosures. The represented-output
/// domain wraps the existing evaluator bit-for-bit as point intervals; the
/// exact-Gaussian domain is not yet provided and refuses by name.
/// \param evaluator The AO evaluator.
/// \param pointBohr Evaluation point in Bohr.
/// \param domain The reference domain.
/// \returns The point enclosure, or properties.f1-ao-enclosure-unavailable.
[[nodiscard]] qcx::Result<AoPointEnclosure> EvaluateGradientsEnclosed(
    const qcx::grid::AoEvaluator& evaluator,
    const std::array<double, 3>& pointBohr,
    AoBoundDomain domain);

/// One spin channel's spatial density and gradient box at one grid point.
/// Public aggregate: internal helper.
struct SpinDensityBox {
    F1Interval rho; ///< One-spin density interval.
    std::array<F1Interval, 3> gradient; ///< One-spin density gradient intervals.
    bool exactZeroAoVector = false; ///< True when the entire AO value vector is exactly zero.
};

/// A two-spin / closed-shell density, gradient and sigma box.
/// Public aggregate: internal helper.
struct ClosedShellDensityBox {
    F1Interval rho; ///< Spin-summed density interval.
    std::array<F1Interval, 3> gradient; ///< Spin-summed density gradient intervals.
    F1Interval sigma; ///< |grad rho|^2 interval.
    bool exactZeroAoVector = false; ///< True when the entire AO value vector is exactly zero.
};

/// A closed-shell spatial density, gradient and sigma box at one grid point.
/// Public aggregate: internal helper.
struct DensitySigmaBox {
    F1Interval rho; ///< Spin-summed density interval.
    std::array<F1Interval, 3> gradRho; ///< Spin-summed density gradient intervals.
    F1Interval sigma; ///< |grad rho|^2 interval.
    bool exactZeroAoVector = false; ///< True when the whole represented AO value vector is zero.
    std::size_t occupiedTerms = 0; ///< Occupied projector terms contracted.
};

/// Contracts the certified occupied frame with an AO point enclosure using
/// the non-negative MO-projection square form.
/// \param frame Certified orbital frame.
/// \param occupied Number of occupied spatial orbitals.
/// \param ao The AO point enclosure.
/// \returns The density/sigma box, or a named refusal.
/// Contracts one spin channel's occupied orbitals with the AO point box.
/// \param ao The AO point enclosure.
/// \param frame Certified orbital frame whose coefficients are the occupied orbitals.
/// \param occupied Number of occupied orbitals in this spin channel.
/// \returns The one-spin density box, or a named refusal.
[[nodiscard]] qcx::Result<SpinDensityBox> ContractOneSpin(const AoPointEnclosure& ao,
                                                          const CertifiedOrbitalFrame& frame,
                                                          std::size_t occupied);

/// Contracts one spin channel with an entrywise coefficient radius box.
/// \param ao The AO point enclosure.
/// \param frame Certified orbital frame.
/// \param occupied Number of occupied orbitals in this spin channel.
/// \param coefficientEntryRadius Non-negative entrywise AO-frame radii.
/// \returns The one-spin density box, or a named refusal.
[[nodiscard]] qcx::Result<SpinDensityBox> ContractOneSpin(
    const AoPointEnclosure& ao,
    const CertifiedOrbitalFrame& frame,
    std::size_t occupied,
    const Eigen::MatrixXd& coefficientEntryRadius);

/// Adds two spin-channel boxes and forms total sigma from the summed gradient.
/// \param alpha First spin channel.
/// \param beta Second spin channel.
/// \returns The spin-summed box, or a named refusal.
[[nodiscard]] qcx::Result<ClosedShellDensityBox> CombineTwoSpinChannels(const SpinDensityBox& alpha,
                                                                        const SpinDensityBox& beta);

/// Contracts the closed-shell occupied frame into a spin-summed density and sigma box.
/// \param ao The AO point enclosure.
/// \param frame Certified orbital frame.
/// \param occupied Number of occupied spatial orbitals.
/// \returns The closed-shell box, or a named refusal.
[[nodiscard]] qcx::Result<ClosedShellDensityBox> ContractClosedShell(
    const AoPointEnclosure& ao, const CertifiedOrbitalFrame& frame, std::size_t occupied);

/// Closed-shell contraction with an entrywise AO-frame coefficient radius box.
/// \param ao The AO point enclosure.
/// \param frame Certified orbital frame.
/// \param occupied Number of occupied spatial orbitals.
/// \param coefficientEntryRadius Non-negative entrywise AO-frame radii.
/// \returns The closed-shell box, or a named refusal.
[[nodiscard]] qcx::Result<ClosedShellDensityBox> ContractClosedShell(
    const AoPointEnclosure& ao,
    const CertifiedOrbitalFrame& frame,
    std::size_t occupied,
    const Eigen::MatrixXd& coefficientEntryRadius);

[[nodiscard]] qcx::Result<DensitySigmaBox> ContractDensitySigmaBox(
    const CertifiedOrbitalFrame& frame, std::size_t occupied, const AoPointEnclosure& ao);

/// Closed-shell density/sigma contraction with entrywise AO-frame radii.
/// \param frame Certified orbital frame.
/// \param occupied Number of occupied spatial orbitals.
/// \param ao The AO point enclosure.
/// \param coefficientEntryRadius Non-negative entrywise AO-frame radii.
/// \returns The density/sigma box, or a named refusal.
[[nodiscard]] qcx::Result<DensitySigmaBox> ContractDensitySigmaBox(
    const CertifiedOrbitalFrame& frame,
    std::size_t occupied,
    const AoPointEnclosure& ao,
    const Eigen::MatrixXd& coefficientEntryRadius);

/// Outward certified relaxation-radius root for the certificate helper.
/// \param mu Certified curvature lower bound.
/// \param gradientNorm Outward orbital-gradient norm upper bound.
/// \param gamma Curvature-norm upper bound.
/// \returns The radius upper endpoint, or properties.f1-relaxation-bound-unavailable.
[[nodiscard]] qcx::Result<double> F1CertifiedRelaxationRadius(double mu,
                                                              double gradientNorm,
                                                              double gamma);

/// Outward relaxation-energy upper bound for the certificate helper.
/// \param hessian The symmetric occupancy-rotation Hessian.
/// \param gradient The orbital-gradient vector.
/// \param gradientNorm Outward gradient norm upper bound.
/// \param mu Certified curvature lower bound.
/// \param gamma Curvature-norm upper bound.
/// \param radius Certified radius upper endpoint.
/// \returns The min(B, B2) upper bound, or properties.f1-relaxation-bound-unavailable.
[[nodiscard]] qcx::Result<double> F1CertifiedRelaxationEnergyUpper(const Eigen::MatrixXd& hessian,
                                                                   const Eigen::VectorXd& gradient,
                                                                   double gradientNorm,
                                                                   double mu,
                                                                   double gamma,
                                                                   double radius);

} // namespace qcx::properties::internal
