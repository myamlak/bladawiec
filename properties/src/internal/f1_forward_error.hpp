#pragma once

/// \file
/// Outward componentwise forward-error recurrence for the dense F1 matrix
/// products. The recurrence is
///   E_C <= E_A |B| + |A| E_B + E_A E_B
///          + gamma_(2k-1) (|A| + E_A)(|B| + E_B)
/// for a dense product C = A B whose dot products have length k.

#include <Eigen/Core>

namespace qcx::properties::internal {

/// Outward upper bound on the componentwise forward error of A * B, with EA
/// and EB elementwise absolute error radii and each dot of length A.cols().
/// \param a Left represented factor.
/// \param ea Elementwise absolute error radius of a.
/// \param b Right represented factor.
/// \param eb Elementwise absolute error radius of b.
/// \returns The elementwise upward-rounded error matrix, or an empty matrix
/// when the shapes are inconsistent or the dot length is zero.
[[nodiscard]] Eigen::MatrixXd F1ProductErrorUpper(const Eigen::MatrixXd& a,
                                                  const Eigen::MatrixXd& ea,
                                                  const Eigen::MatrixXd& b,
                                                  const Eigen::MatrixXd& eb);

/// The Frobenius norm of an error matrix rounded upward.
/// \param errorMatrix The elementwise error radius matrix.
/// \returns An upper bound on its Frobenius norm.
[[nodiscard]] double F1ErrorFrobeniusUpper(const Eigen::MatrixXd& errorMatrix);

} // namespace qcx::properties::internal
