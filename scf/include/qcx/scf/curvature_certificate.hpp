#pragma once

/// \file
/// The SCF curvature certificate seam: the lowest-mode solve and the shifted
/// Bunch-Kaufman inertia factorisation that certify a lower bound on the
/// smallest eigenvalue of a real symmetric dense matrix.
///
/// The input is a symmetric dense orbital Hessian; the certificate does not
/// depend on a molecule, basis, grid or properties. The returned
/// `muLowerForRepresentedMatrix` covers only the represented fp64 symmetric
/// part 0.5 (H + H^T) of the input: a caller that assembled the Hessian
/// through floating-point contractions subtracts its own matrix-construction
/// Weyl error before using the value as a physical curvature lower bound.
/// The symmetrisation rounding (`symmetrisationErrorUpper`), the asymmetry
/// the symmetrisation removes (`asymmetryUpper`) and the rounding of the
/// shifted matrix (`shiftRoundingUpper`) are recorded on the certificate and
/// the first and last are already subtracted from the represented lower
/// bound.

#include "qcx/error.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>

namespace qcx::scf {

/// How the curvature certificate was obtained.
/// \ingroup qcx-scf
enum class CurvatureCertificateKind : std::uint8_t {
    /// Certified inertia lower bound from the shifted Bunch-Kaufman factorisation.
    kCertifiedInertia = 0,
    /// Conditional lowest-mode estimate; not a certified lower bound.
    kConditionalDavidson = 1,
};

/// The curvature certificate settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-scf
struct CurvatureCertificateOptions {
    /// Largest matrix dimension admitted; a larger matrix is refused with
    /// kInvalidArgument rather than formed densely.
    std::size_t dimensionCeiling = 20000;
    /// The slack m of the one-shot shift
    /// tau = theta - ||r|| - m max(1, |theta|).
    double margin = 1e-6;
    /// The lowest-mode solve's residual tolerance.
    double lowestModeTolerance = 1e-7;
    /// The lowest-mode solve's iteration cap.
    std::size_t lowestModeMaxIterations = 300;
    /// Off by default; enable only once the conditional Davidson path and its
    /// residual assumptions have tests.
    bool allowConditionalDavidson = false;
};

/// A curvature certificate for one represented symmetric matrix.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-scf
struct CurvatureCertificate {
    CurvatureCertificateKind kind =
        CurvatureCertificateKind::kCertifiedInertia; ///< Certified or conditional.
    double lowestModeValue = 0.0; ///< theta, the lowest-mode Ritz value.
    double lowestModeResidual =
        0.0; ///< Outward upper bound on ||H y - theta y||_2 for the unit vector y.
    double shiftedPivot =
        0.0; ///< Downward-rounded tau = theta - ||r|| - m max(1, |theta|); zero when conditional.
    double factorisationResidualUpper =
        0.0; ///< Outward ||E|| bound of the final factorisation; zero when conditional.
    double shiftRoundingUpper = 0.0; ///< Outward upper bound on ||fl(0.5 (H + H^T) - tau I) - (0.5
                                     ///< (H + H^T) - tau I)||_2; zero when conditional.
    double symmetrisationErrorUpper =
        0.0; ///< Outward upper bound on ||fl(0.5 (H + H^T)) - 0.5 (H + H^T)||_2.
    double asymmetryUpper = 0.0; ///< Outward upper bound on ||0.5 (H - H^T)||_2, the asymmetry the
                                 ///< symmetrisation removes.
    std::size_t lowestModeProducts = 0; ///< Matrix-vector products spent in the lowest-mode solve.
    std::size_t negativePivots = 0; ///< Negative eigenvalues of D (zero when certified).
    std::size_t attempts =
        0; ///< Factorisations taken: 1, or 2 after the retry; zero when conditional.
    /// Lower bound on the smallest eigenvalue of the represented fp64
    /// symmetric part 0.5 (H + H^T): in the certified mode
    /// shiftedPivot - factorisationResidualUpper - shiftRoundingUpper -
    /// symmetrisationErrorUpper. The caller subtracts its own
    /// matrix-construction Weyl error before treating this as a physical
    /// curvature lower bound, and subtracts asymmetryUpper when a bound for
    /// the unsymmetrised input is wanted.
    double muLowerForRepresentedMatrix = 0.0;
};

/// Certifies the bottom eigenvalue of a finite, symmetric, dense matrix.
///
/// In the certified mode, runs the lowest-mode solve from a deterministic
/// start vector, forms the symmetrised matrix with its symmetrisation and
/// asymmetry error bounds, encloses the lowest-mode residual and the shift
/// arithmetic outward, shifts the matrix to H - tau I with a
/// downward-rounded tau = theta - ||r|| - m max(1, |theta|), factorises it by
/// Bunch-Kaufman with verified exact 2x2 determinant and trace sign tests,
/// and reads the exact inertia of the block-diagonal factor. Zero negative
/// pivots certify muLowerForRepresentedMatrix = tau - ||E|| - shift rounding
/// - symmetrisation rounding, every non-negative reduction outward. A
/// negative count retries once from a fresh start vector; a second negative
/// count, or a non-finite factorisation, refuses by name
/// (`scf.curvature-certificate-unavailable`).
/// When allowConditionalDavidson is set, returns the conditional lowest-mode
/// estimate instead (kind kConditionalDavidson), which is not a certified
/// lower bound.
/// \param symmetricHessian The real symmetric matrix.
/// \param options The margin, lowest-mode tolerance, iteration cap and
/// conditional-route switch.
/// \returns The certificate, or an Error: kInvalidArgument for a non-square,
/// empty or non-finite matrix, a non-symmetric matrix, an invalid option, or a
/// dimension above the ceiling; the named refusal
/// `scf.curvature-certificate-unavailable` when both factorisations count a
/// negative pivot or the factorisation is not finite.
/// \ingroup qcx-scf
qcx::Result<CurvatureCertificate> CertifyCurvature(const Eigen::MatrixXd& symmetricHessian,
                                                   const CurvatureCertificateOptions& options = {});

} // namespace qcx::scf
