#pragma once

/// The closed-shell Hessian's fixed-density terms.
///
/// The nuclear-repulsion second derivative is built here so its own unit test
/// can compare it with the finite difference of the analytic nuclear gradient
/// without going through a full Hessian assembly.

#include "qcx/error.hpp"
#include "qcx/properties/hessian.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::scf {
struct ScfGradientReference;
}

namespace qcx::properties::internal {

/// Test-only dependency-injection seam for the RI-J Hessian: supplies an
/// exact-product-space builder and the two fixed-density derivative walks.
/// Null on every production path.
struct HessianRiProviderForTesting {
    const qcx::integrals::RiJkFockBuilder* builder = nullptr;
    std::function<qcx::Result<qcx::integrals::RiCoulombDerivative>(
        const qcx::molecule::Molecule&,
        const qcx::basisset::BasisSet&,
        const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>&,
        const qcx::integrals::RiCoulombDerivativeOptions&)>
        coulombDerivative;
    std::function<qcx::Result<qcx::integrals::RiCoulombFockDerivative>(
        const qcx::molecule::Molecule&,
        const qcx::basisset::BasisSet&,
        const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>&,
        std::span<const double>,
        std::size_t,
        std::size_t,
        const qcx::integrals::RiCoulombFockDerivativeOptions&)>
        fockDerivative;
};

/// The nuclear-repulsion contribution to the Cartesian Hessian.
///
/// With r = R_A - R_B and R = |r|, each pair contributes
/// K_AB = Z_A Z_B (3 r r^T - R^2 I) / R^5 to the diagonal atom blocks and
/// -K_AB to the off-diagonal blocks, the exact second derivative of
/// sum_{A<B} Z_A Z_B / R_AB.
/// \param molecule The molecule whose nuclear charges and coordinates are read.
/// \returns The 3N x 3N Hessian, Hartree/Bohr^2, atom-major.
Eigen::MatrixXd NuclearRepulsionHessian(const qcx::molecule::Molecule& molecule);

/// The response-operator pairing control: which two-electron action the
/// response terms use, independent of the fixed-density/reference route. The
/// match pairing is the production Hessian; the two mixed pairings are test
/// controls proving a fitted ground state and a direct response (or the
/// reverse) fail the finite-difference gate.
/// \ingroup qcx-properties
enum class HessianResponseRoute : std::uint8_t {
    kMatch = 0, ///< The response uses the same two-electron family as the reference.
    kDirectExact = 1, ///< The response uses the direct exact two-electron action.
    kFittedRiJ = 2, ///< The response uses the RI-J-link fitted action.
};

/// Assembles the Cartesian-path Hessian with an explicit response-route
/// pairing (the mixed-builder controls' entry). The fitted response route
/// needs `options.ri` with its auxiliary basis even when the reference route
/// is kExact, because the response action is then RI-J while the reference is
/// exact.
/// \param molecule The molecule.
/// \param basisSet The basis set.
/// \param reference The converged closed-shell reference.
/// \param options The Hessian options.
/// \param responseRoute The response pairing; kMatch is ComputeTotalHessian.
/// \returns The Hessian, or the same errors as ComputeTotalHessian.
qcx::Result<TotalHessian> ComputeTotalHessianWithResponseRoute(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalHessianOptions& options,
    HessianResponseRoute responseRoute);

/// Test-only exact-product-space entry: the same Cartesian RI-J Hessian
/// assembly with its fitted builder and fixed-density RI derivative walks
/// supplied by the test provider.
qcx::Result<TotalHessian> ComputeTotalHessianWithRiProviderForTesting(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalHessianOptions& options,
    const HessianRiProviderForTesting& provider);

/// Diagnostic entry point for the coupled-perturbed density-derivative gate:
/// runs the Cartesian path and hands back the AO density derivatives D^(x),
/// one matrix per Cartesian coordinate, beside the Hessian.
///
/// The symmetry-adapted option is forced off so every Cartesian coordinate
/// has its own column; the Hessian itself is the Cartesian-path Hessian.
/// \param molecule The molecule.
/// \param basisSet The basis set.
/// \param reference The converged closed-shell reference.
/// \param options The Hessian options; symmetryAdapted is ignored.
/// \param densityDerivatives Output, size 3N, overwritten with D^(x).
/// \returns The Hessian, or the same errors as ComputeTotalHessian.
qcx::Result<TotalHessian> ComputeHessianWithDensityDerivatives(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalHessianOptions& options,
    std::vector<Eigen::MatrixXd>& densityDerivatives);

} // namespace qcx::properties::internal
