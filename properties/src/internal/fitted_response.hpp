#pragma once

/// The shared fitted-response context of the closed-shell gradient, reference
/// and Hessian: one owner for the fitted builder settings, the auxiliary basis
/// and the metric factorisation the reference Fock, the density-response action
/// and the Hessian assembly all read.
///
/// The context builds the RI-J-link builder once (`RiJkFockBuilder`: RI-J
/// Coulomb over the auxiliary basis and the direct exact-exchange half) and
/// keeps its settings beside it. A consumer asks the context for the reference
/// Fock, the batched RI-J Coulomb action and the nested direct-exchange action
/// through the same builder, so the differentiated energy, the reference Fock
/// and the response operator cannot disagree about the metric floor, the
/// auxiliary basis or the exchange fraction.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/response/paired_response.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <optional>

namespace qcx::scf {
struct ScfGradientReference;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties::internal {

/// The fitted context's settings, read once at Create.
struct FittedResponseSettings {
    /// The fitted route; kRiJLink is the served one.
    TwoElectronGradientRoute route = TwoElectronGradientRoute::kRiJLink;
    /// The auxiliary basis the SCF fitted with; not owned.
    const qcx::basisset::BasisSet* auxBasis = nullptr;
    /// The relative floor of the auxiliary metric's eigen-inverse.
    double metricFloorEpsilon = 1e-10;
    /// The screening preset the builder and derivative walks read.
    qcx::integrals::AccuracyPreset accuracy = qcx::integrals::AccuracyPreset::kNormal;
    /// The per-class batch cap of the builder and derivative walks.
    std::size_t maxBatchBytes = 512 * 1024 * 1024;
};

/// The shared fitted builder context.
class FittedResponseContext {
public:
    /// Creates the context: builds the core Hamiltonian (T + V plus an optional
    /// one-body term matrix) and the RI-J-link builder once.
    /// \param molecule The reference molecule.
    /// \param basisSet The orbital basis.
    /// \param numBasis The basis-function count the reference states.
    /// \param settings The auxiliary basis, metric floor, accuracy and batch
    /// settings the SCF used.
    /// \param oneBody Optional one-body term matrix added to the core
    /// Hamiltonian; null for none.
    /// \returns The context, or the integral builders' refusal; a fitted
    /// route other than kRiJLink is refused by name.
    static qcx::Result<FittedResponseContext> Create(const qcx::molecule::Molecule& molecule,
                                                     const qcx::basisset::BasisSet& basisSet,
                                                     std::size_t numBasis,
                                                     const FittedResponseSettings& settings,
                                                     const Eigen::MatrixXd* oneBody = nullptr);

    /// Test-only construction over an already-built fitted builder (the
    /// exact-product-space provider seam). The settings and core Hamiltonian
    /// are assembled exactly as Create does; no auxiliary basis is read.
    static qcx::Result<FittedResponseContext> CreateWithBuilderForTesting(
        const qcx::molecule::Molecule& molecule,
        const qcx::basisset::BasisSet& basisSet,
        std::size_t numBasis,
        const FittedResponseSettings& settings,
        std::shared_ptr<const qcx::integrals::RiJkFockBuilder> builder,
        const Eigen::MatrixXd* oneBody = nullptr);

    /// The builder every fitted consumer shares.
    /// \returns The builder pointer; valid for the context's lifetime.
    [[nodiscard]] const qcx::integrals::RiJkFockBuilder* Builder() const noexcept {
        return _builder.get();
    }

    /// The reference Fock rebuilt by this context's own builder:
    /// F = H + 2 J_RI(D/2) - c_HF K(D/2) (+ V_xc on the Kohn-Sham route).
    /// \param spinSummedDensity The spin-summed AO density D.
    /// \param potential The restricted Kohn-Sham potential, or null for the
    /// Hartree-Fock route.
    /// \param exchangeFraction c_HF read on the Kohn-Sham route; ignored on the
    /// Hartree-Fock route (the fused builder's c_HF = 1).
    /// \returns The Fock matrix, or the builder's refusal.
    [[nodiscard]] qcx::Result<Eigen::MatrixXd> ReferenceFock(
        const Eigen::MatrixXd& spinSummedDensity,
        const Eigen::MatrixXd* potential = nullptr,
        double exchangeFraction = 1.0) const;

    /// The settings this context carries.
    [[nodiscard]] const FittedResponseSettings& Settings() const noexcept {
        return _settings;
    }

private:
    FittedResponseSettings _settings;
    Eigen::MatrixXd _core;
    std::shared_ptr<const qcx::integrals::RiJkFockBuilder> _builder;
};

/// Validates a closed-shell SCF reference against the molecule's shape and
/// electron count (the gradient and Hessian gates' shared checks).
/// \param molecule The reference molecule.
/// \param reference The reference to validate.
/// \returns Nothing, or the shape or closed-shell error.
qcx::Result<void> ValidateClosedShellReference(const qcx::molecule::Molecule& molecule,
                                               const qcx::scf::ScfGradientReference& reference);

/// Builds a paired-response reference from an already-validated reference and
/// its rebuilt Fock matrix: the MO blocks, the stationarity gate and the
/// identity digest.
/// \param molecule The reference molecule.
/// \param reference The converged closed-shell reference.
/// \param fock The rebuilt AO Fock for the reference density.
/// \param exchangeFraction The exact-exchange fraction the Fock carries.
/// \param stationarityTolerance The gate on max|2 F_ai|.
/// \returns The paired reference, or the stationarity refusal by name.
qcx::Result<qcx::response::ResponseReference> BuildPairedReferenceFromFock(
    const qcx::molecule::Molecule& molecule,
    const qcx::scf::ScfGradientReference& reference,
    const Eigen::MatrixXd& fock,
    double exchangeFraction,
    double stationarityTolerance);

} // namespace qcx::properties::internal
