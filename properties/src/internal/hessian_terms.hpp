#pragma once

/// The closed-shell Hessian's fixed-density terms.
///
/// The nuclear-repulsion second derivative is built here so its own unit test
/// can compare it with the finite difference of the analytic nuclear gradient
/// without going through a full Hessian assembly.

#include <Eigen/Core>

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties::internal {

/// The nuclear-repulsion contribution to the Cartesian Hessian.
///
/// With r = R_A - R_B and R = |r|, each pair contributes
/// K_AB = Z_A Z_B (3 r r^T - R^2 I) / R^5 to the diagonal atom blocks and
/// -K_AB to the off-diagonal blocks, the exact second derivative of
/// sum_{A<B} Z_A Z_B / R_AB.
/// \param molecule The molecule whose nuclear charges and coordinates are read.
/// \returns The 3N x 3N Hessian, Hartree/Bohr^2, atom-major.
Eigen::MatrixXd NuclearRepulsionHessian(const qcx::molecule::Molecule& molecule);

} // namespace qcx::properties::internal
