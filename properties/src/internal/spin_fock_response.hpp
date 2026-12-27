#pragma once

/// The spin-resolved density-direction-to-Fock-response helper of the
/// unrestricted Hessian.
///
/// SpinFockResponse owns every factor that turns a pair of spin-density
/// directions (D_alpha, D_beta) into the linearised spin Fock responses
///     G_sigma = J[D_alpha + D_beta] - c_HF K[D_sigma] + V_xc,sigma,
/// including the unrestricted XC kernel convention (the kernel action reads
/// the two spin-density trials and contributes its spin-resolved potentials
/// directly). No unrestricted Hessian assembly path writes a J/K/XC factor of
/// its own.

#include "qcx/error.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/response/paired_response.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::grid {
class XcKernelMany;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties::internal {

class SpinFockResponse {
public:
    /// Creates the helper over the operator's own direct J/K builder.
    /// \param molecule The molecule the builder serves.
    /// \param basisSet The basis set.
    /// \param numBasis The number of basis functions.
    /// \param exchange The full exact-exchange split; a nonzero long-range
    ///        part is refused by `properties.hessian-spin-range-separated-unserved`
    ///        until the attenuated kernel is threaded through the response.
    /// \param kernel The XC kernel action, or null for Hartree-Fock.
    /// \param buildOptions The J/K builder options (screening and accuracy).
    /// \returns The helper, or the builder's refusal.
    static qcx::Result<SpinFockResponse> Create(
        const qcx::molecule::Molecule& molecule,
        const qcx::basisset::BasisSet& basisSet,
        std::size_t numBasis,
        const qcx::response::ExactExchangeSplit& exchange,
        const qcx::grid::XcKernelMany* kernel,
        const qcx::integrals::FockBuildOptions& buildOptions);

    /// Applies the response to a batch of spin-density direction pairs.
    /// \param basis The number of basis functions.
    /// \param alphaDirections The alpha spin-density directions, n x n each.
    /// \param betaDirections The beta spin-density directions, matching size.
    /// \returns The alpha and beta spin Fock responses, one matrix per
    ///      direction (in that order in the pair), or the two-electron
    ///      builder's or kernel action's refusal.
    qcx::Result<std::pair<std::vector<Eigen::MatrixXd>, std::vector<Eigen::MatrixXd>>> Apply(
        std::size_t basis,
        const std::vector<Eigen::MatrixXd>& alphaDirections,
        const std::vector<Eigen::MatrixXd>& betaDirections) const;

private:
    double _exchangeFraction = 1.0;
    const qcx::grid::XcKernelMany* _kernel = nullptr;
    std::unique_ptr<qcx::integrals::DirectJkFockBuilder> _builder;
};

} // namespace qcx::properties::internal
