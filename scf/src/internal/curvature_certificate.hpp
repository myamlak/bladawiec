#pragma once

/// \file
/// The one-shot curvature certificate seam: the lowest-mode Lanczos solve,
/// the shifted Bunch-Kaufman inertia factorisation and the resulting lower
/// bound on the smallest eigenvalue of the orbital Hessian, exposed for the
/// relaxation-bound certificate and its unit tests.

#include "qcx/scf/relaxation_bound.hpp"

#include <Eigen/Core>
#include <cstddef>

namespace qcx::scf::internal {

/// The curvature certificate's answer: the lowest-mode estimate, the shift
/// and factorisation numbers, and the curvature lower bound.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct CurvatureCertificate {
    RelaxationBoundStatus status = RelaxationBoundStatus::kCertified; ///< Certified or conditional.
    double lowestModeValue = 0.0; ///< theta, the lowest-mode Ritz value.
    double lowestModeResidual = 0.0; ///< ||H y - theta y||_2.
    double curvatureMargin = 0.0; ///< m = curvatureMargin * max(1, |theta|).
    double shiftedPivot = 0.0; ///< tau = theta - ||r|| - m.
    std::size_t lowestModeProducts = 0; ///< Hessian-vector products spent.
    double factorisationResidual = 0.0; ///< ||E|| bound of the final factorisation.
    std::size_t negativePivots = 0; ///< Negative eigenvalues of D (0 when certified).
    std::size_t certificateAttempts = 1; ///< Factorisations taken: 1, or 2 after the retry.
    double mu = 0.0; ///< The curvature lower bound used.
};

/// Certifies a lower bound on the smallest eigenvalue of a real symmetric
/// dense matrix.
///
/// Runs the lowest-mode Lanczos solve from a deterministic start vector; in
/// the certified mode shifts the matrix to H - tau I with
/// tau = theta - ||r|| - m max(1, |theta|), factorises it by Bunch-Kaufman,
/// and reads the exact inertia of the block-diagonal factor. Zero negative
/// pivots certify mu = tau - ||E|| with ||E|| the factorisation residual bound.
/// A negative count retries once from a fresh start vector and a second
/// negative count refuses by name (`scf.curvature-certificate-unavailable`).
/// In the uncertified control mode mu is the Ritz value theta itself and the
/// status is conditional; no factorisation is taken.
/// \param hessian The real symmetric matrix.
/// \param options The margin, lowest-mode tolerance, iteration cap and
/// control mode.
/// \returns The certificate, or the named refusal (the matrix's symmetric
/// part is factorised).
qcx::Result<CurvatureCertificate> CertifyCurvature(const Eigen::MatrixXd& hessian,
                                                   const RelaxationBoundOptions& options);

} // namespace qcx::scf::internal
