#pragma once

/// The spin-resolved reference state shared by the unrestricted Hessian,
/// polarizability and stability entries.
///
/// Rebuilds the two spin Focks from the reference densities, evaluates the
/// exchange-correlation potential on the run's grid (when a functional is
/// given), applies the stationarity gate, and forms the paired-response
/// reference with the full Fock blocks of each spin.

#include "qcx/error.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/response_route.hpp"
#include "qcx/refusal.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string_view>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::grid {
class XcGridEngine;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties::internal {

/// The settings the spin-reference builder reads.
struct SpinReferenceBuildOptions {
    integrals::EriDenseOptions eri; ///< Reference Fock builder's accuracy and screen.
    std::optional<TotalGradientXcOptions> xc; ///< Present for UKS, empty for UHF.
    double stationarityTolerance = 1e-7; ///< Gate on each spin's max|2 F_ai|.
    std::string_view entry = "spin response"; ///< Name the refusal messages use.
    const qcx::RefusalInfo* restrictedRefusal =
        nullptr; ///< Refusal for a restricted open-shell reference.
    const qcx::RefusalInfo* stationarityRefusal =
        nullptr; ///< Refusal for a non-stationary reference.
    /// Whether the reference serves a spin-flip calculation. That one reads
    /// the physical spin Focks and nothing of the orbital response, so three
    /// references the other entries refuse are valid: a restricted open shell,
    /// one without beta electrons, and one without alpha virtual orbitals.
    bool spinFlip = false;
    /// The builder of the two Focks; null builds them with the direct one.
    const response::ResponseBuilder* builder = nullptr;
};

/// The built spin reference: the two Focks, their MO blocks in a paired
/// response reference, and the grid engine a Kohn-Sham kernel reads.
struct SpinReferenceData {
    double exchangeFraction = 1.0; ///< Full-range c_HF of the functional, 1 on Hartree-Fock.
    response::ExactExchangeSplit exchange{1.0, 0.0, 0.0}; ///< Full exact-exchange split.
    std::shared_ptr<grid::XcGridEngine> engine; ///< Null on Hartree-Fock.
    std::array<Eigen::MatrixXd, 2> focks; ///< AO spin Focks at the reference densities.
    response::ResponseReference response; ///< Alpha/beta blocks, densities and exchange.
    double stationarityResidual = 0.0; ///< SpinStationarityResidual at the rebuilt Focks.
};

/// Checks the spin reference's shapes, counts and spin against the molecule.
/// An empty beta block is refused by name unless \p spinFlip is set.
qcx::Result<void> ValidateSpinReference(const qcx::molecule::Molecule& molecule,
                                        const qcx::scf::SpinGradientReference& reference,
                                        bool spinFlip = false);

/// Builds the spin Focks and the paired-response reference.
///
/// Refuses a restricted open-shell reference by name (the entry's
/// restricted-refusal row), a non-stationary reference (the entry's
/// stationarity row), an all-alpha unrestricted reference with an empty beta
/// block (`properties.empty-beta-block`), and every validation or grid/builder
/// error of the underlying entries.
qcx::Result<SpinReferenceData> BuildSpinReferenceData(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const SpinReferenceBuildOptions& options);

/// Makes the response builder a route asks for.
/// \param eri The entry's accuracy, screens and batch cap.
/// \returns The builder, or the error of its creation.
qcx::Result<std::shared_ptr<const response::ResponseBuilder>> MakeRouteBuilder(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const integrals::EriDenseOptions& eri,
    const ResponseRouteOptions& route);

/// The solver's storage settings with the reference's identity in the key, so
/// that a checkpoint is never continued on another geometry, density or
/// builder.
response::ExcitationStorage KeyedStorage(const response::ExcitationStorage& storage,
                                         const response::ResponseReferenceIdentity& identity,
                                         const response::ResponseBuilder& builder);

/// Collects what a solve cost.
ResponseRouteRecord RecordRoute(const response::ResponseBuilder& builder,
                                const response::ExcitationResult& solved);

/// Builds the unrestricted XC kernel action for a spin reference, when a
/// functional is integrated; returns nullptr's empty optional on Hartree-Fock.
qcx::Result<std::optional<qcx::grid::XcKernelMany>> BuildSpinKernel(
    const qcx::scf::SpinGradientReference& reference,
    const SpinReferenceData& data,
    const std::optional<TotalGradientXcOptions>& xc);

} // namespace qcx::properties::internal
