#pragma once

/// The density-direction-to-Fock-response helper of the closed-shell Hessian.
///
/// FockResponse owns every factor that turns a spin-summed AO density
/// direction D into its linearised Fock response J(D) - 1/2 c_HF K(D) +
/// kern(D), including the restricted XC kernel convention (the kernel action
/// reads the spin-density trial D/2 and contributes 1/2 of its singlet
/// potential). No Hessian assembly path writes a J/K/XC factor of its own.

#include "qcx/error.hpp"
#include "qcx/integrals/fock_build.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <vector>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::grid {
class XcKernelMany;
}

namespace qcx::integrals {
class RiJkFockBuilder;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties::internal {

class FockResponse {
public:
    /// Creates the helper over the operator's own direct J/K builder.
    /// \param molecule The molecule the builder serves.
    /// \param basisSet The basis set.
    /// \param numBasis The number of basis functions.
    /// \param exchangeFraction The exact-exchange fraction c_HF.
    /// \param kernel The XC kernel action, or null for Hartree-Fock.
    /// \param buildOptions The J/K builder options (screening and accuracy).
    /// \param fittedBuilder The fitted RI-J-link builder the reference and the
    /// response share, or null for the direct two-electron response. Set, the
    /// Coulomb term is the builder's batched RI-J Coulomb action and the exact
    /// exchange (when nonzero) its nested direct exchange; the direct builder
    /// is not created.
    /// \returns The helper, or the builder's refusal.
    static qcx::Result<FockResponse> Create(
        const qcx::molecule::Molecule& molecule,
        const qcx::basisset::BasisSet& basisSet,
        std::size_t numBasis,
        double exchangeFraction,
        const qcx::grid::XcKernelMany* kernel,
        const qcx::integrals::FockBuildOptions& buildOptions,
        const qcx::integrals::RiJkFockBuilder* fittedBuilder = nullptr);

    /// Applies the response to a batch of spin-summed density directions.
    /// \param basis The number of basis functions.
    /// \param directions The spin-summed AO density directions, n x n each.
    /// \returns The Fock responses, one matrix per direction, or the
    ///      two-electron builder's or kernel action's refusal.
    qcx::Result<std::vector<Eigen::MatrixXd>> Apply(
        std::size_t basis, const std::vector<Eigen::MatrixXd>& directions) const;

private:
    double _exchangeFraction = 1.0;
    const qcx::grid::XcKernelMany* _kernel = nullptr;
    const qcx::integrals::RiJkFockBuilder* _fittedBuilder = nullptr;
    std::unique_ptr<qcx::integrals::DirectJkFockBuilder> _builder;
};

} // namespace qcx::properties::internal
