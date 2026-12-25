#pragma once

// Internal test probe for the batched sn-K pair-potential derivative kernel.
// Not part of the public integrals API; declared here so the sn-K kernel tests
// can compare the batched derivatives with the pointwise MD derivative blocks.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/snk_exchange.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <vector>

namespace qcx::integrals::internal {

struct SnkKernelDerivativeProbe {
    std::size_t nFuncsA = 0; ///< Functions in the bra shell.
    std::size_t nFuncsB = 0; ///< Functions in the ket shell.
    std::size_t pointCount = 0; ///< Points evaluated.
    /// Positive pair-potential block, function-major: [f * pointCount + g].
    std::vector<double> value;
    /// Bra-centre derivatives, axis-major: [(axis * functionCount + f) * pointCount + g].
    std::vector<double> braDerivative;
    /// Ket-centre derivatives, same layout as braDerivative.
    std::vector<double> ketDerivative;
    /// Point-source derivatives, same layout as braDerivative.
    std::vector<double> pointDerivative;
};

/// Evaluates one canonical shell pair's batched potential and derivative
/// blocks at \p points.
/// \param molecule Molecule providing the shell centres.
/// \param basisSet Basis set carrying the shells.
/// \param shellI Bra shell index in the flattened shell order.
/// \param shellJ Ket shell index (canonical pair needs shellI <= shellJ).
/// \param points Evaluation points (Bohr); at most 128.
/// \returns The probe blocks, or an Error for an invalid shell pair, an
/// unsupported angular class, or too many points.
qcx::Result<SnkKernelDerivativeProbe> ProbeSnkKernelDerivatives(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t shellI,
    std::size_t shellJ,
    const std::vector<std::array<double, 3>>& points);

struct SnkCoreGradientProbe {
    Eigen::MatrixXd rawT; ///< Raw X^T W G for the single density.
    Eigen::VectorXd atomPotentialGradient; ///< 3N direct potential basis-centre gradient.
    std::vector<double> pointPotentialGradient; ///< 3 * keptPoints source-point gradient.
    std::vector<double> weightAdjoint; ///< keptPoints direct weight adjoint.
};

/// Runs the shared sn-K core on one density with gradient adjoints and
/// returns the direct (pre-fit-response) outputs.
/// \param molecule Molecule providing centres.
/// \param basisSet Basis set.
/// \param grid Quadrature point set.
/// \param options Overlap fit and screens; screen-off for the direct values.
/// \param density Symmetric AO density (n x n).
/// \returns The core gradient outputs, or an Error from the core.
qcx::Result<SnkCoreGradientProbe> ProbeSnkCoreGradientAdjoints(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::integrals::SnkGrid& grid,
    const qcx::integrals::SnkOptions& options,
    const Eigen::MatrixXd& density);

} // namespace qcx::integrals::internal
